"""
RepoChat - GitLab Code Chat with RAG (ENHANCED PIPELINE)

Main Chainlit application for chatting with your GitLab repositories.
Uses the Enhanced RAG Pipeline with:
- AST-based chunking (symbol-boundary aware)
- Knowledge graph construction
- Framework-aware symbol extraction
- Multi-stage retrieval (vector → graph → cross-encoder)
- Context enrichment
"""

import asyncio
import sys
import re
import logging
from typing import Optional, Dict

# Configure logging to show INFO level messages
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# Print pipeline information on startup
print("\n" + "="*80)
print("🚀 REPOCHAT PIPELINE CONFIGURATION")
print("="*80)
print("   ✅ CURRENT PIPELINE: ENHANCED + MULTI-MODEL ROUTING")
print("   - Chunking: AST-based (tree-sitter, symbol-boundary aware)")
print("   - Retrieval: Multi-stage (vector → graph → cross-encoder rerank)")
print("   - Context Enrichment: YES (parent class, imports, callers/callees)")
print("   - Knowledge Graph: YES (code relationships)")
print("   - Framework Detection: YES (FastAPI, Django, Laravel, etc.)")
print("   - Model Routing:")
print(f"       ⚡ Chat/Explain: gpt-4o (fast, streaming)")
print(f"       🧠 Code/Debug:   o4-mini (reasoning, non-streaming)")
print("="*80 + "\n")

# Fix for Python 3.14 + anyio compatibility
if sys.version_info >= (3, 14):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass

import chainlit as cl
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
import os

from src.gitlab_client import GitLabClient, fetch_gitlab_repo, IndexingStats, list_all_projects, get_project_metadata, RepoFile
from src.vector_store import get_vector_store, init_database, VectorStore
from src.enhanced_rag import EnhancedRAGPipeline, IndexingResult, RetrievalOutput
from src.repo_map import build_repo_map, format_repo_map, RepoMap
from src.code_analyzer import get_code_analyzer
from src.query_intent import TaskType, classify_task_complexity
from src.rag_chain import (
    get_model_for_task, 
    build_messages_for_model, 
    get_model_indicator,
    ROUTING_MODEL,
    CODEGEN_MODEL,
    DEBUG_MODEL
)

load_dotenv()

# Model configuration
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")


# Regex to detect /index command
INDEX_COMMAND_PATTERN = re.compile(r"^/index\s+(.+)$", re.IGNORECASE)

# System prompt template
SYSTEM_PROMPT_TEMPLATE = """You are an expert coding assistant helping a developer understand their codebase.

CONTEXT:
The following code snippets were extracted from the repository. Use them to answer the user's question.

{context}

INSTRUCTIONS:
1. Answer the user's question based STRICTLY on the provided code context above.
2. When referencing code, ALWAYS include the file name and line number in this format: [File: path/to/file.py (Lines 10-25)]
3. If the code uses specific libraries, frameworks, or patterns, mention them.
4. Keep answers concise, technical, and well-structured.
5. Use code blocks with appropriate syntax highlighting when showing code examples.
6. If the answer is NOT present in the provided code snippets, respond with:
   "The provided code snippets do not contain information about this. Try rephrasing your question or indexing additional files."

IMPORTANT: Do NOT make up information. Only use what's in the context above."""


def get_enhanced_pipeline() -> EnhancedRAGPipeline:
    """Get or create the enhanced RAG pipeline."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable required.")
    
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=api_key)
    vector_store = get_vector_store()
    
    return EnhancedRAGPipeline(
        embeddings=embeddings,
        vector_store=vector_store,
        use_cross_encoder=True,
        max_context_tokens=8000
    )


def get_chat_model() -> ChatOpenAI:
    """Get the default chat model (for non-routed operations)."""
    api_key = os.getenv("OPENAI_API_KEY")
    return ChatOpenAI(
        model=ROUTING_MODEL,
        api_key=api_key,
        temperature=0.1,
        streaming=True
    )


@cl.on_chat_start
async def on_chat_start():
    """Initialize the chat session."""
    # Initialize database on first run
    try:
        init_database()
    except Exception as e:
        await cl.Message(
            content=f"⚠️ Database initialization warning: {str(e)}\n\nMake sure PostgreSQL is running with pgvector extension."
        ).send()
    
    # Initialize session state with enhanced pipeline
    cl.user_session.set("current_repo", None)
    cl.user_session.set("current_repo_map", None)
    cl.user_session.set("open_files", set())
    cl.user_session.set("enhanced_pipeline", get_enhanced_pipeline())
    cl.user_session.set("chat_model", get_chat_model())
    cl.user_session.set("vector_store", get_vector_store())
    
    # Check for existing indexed repos
    vector_store: VectorStore = cl.user_session.get("vector_store")
    repos = vector_store.list_repos()
    
    if repos:
        repo_list = "\n".join([f"  • `{r['repo_url']}` ({r['total_chunks']} chunks)" for r in repos[:5]])
        await cl.Message(
            content=f"📚 **Previously indexed repositories:**\n{repo_list}\n\nYou can ask questions about these repos, or:\n• Use `/projects` to browse all available projects\n• Use `/index <gitlab-url>` to index a new repository"
        ).send()
    else:
        await cl.Message(
            content="👋 Welcome to **RepoChat** (Enhanced Pipeline)!\n\nUse `/projects` to browse your GitLab projects and see which ones to index.\n\nOr use `/index <gitlab-url>` to index a specific repository."
        ).send()


@cl.step(name="Fetching Repository", type="tool")
async def fetch_repo_step(repo_url: str):
    """Step to fetch repository files from GitLab."""
    status_msg = cl.Message(content="")
    await status_msg.send()
    
    async def progress_callback(msg: str):
        status_msg.content = f"📥 {msg}"
        await status_msg.update()
    
    repo_files, stats = await fetch_gitlab_repo(repo_url, progress_callback=progress_callback)
    
    return repo_files, stats


@cl.step(name="Enhanced Indexing", type="tool")
async def enhanced_index_step(repo_url: str, repo_files: list[RepoFile], project_description: str = ""):
    """Step to index repository with enhanced pipeline."""
    pipeline: EnhancedRAGPipeline = cl.user_session.get("enhanced_pipeline")
    
    status_msg = cl.Message(content="")
    await status_msg.send()
    
    async def progress_callback(msg: str):
        status_msg.content = f"🔬 {msg}"
        await status_msg.update()
    
    # Convert RepoFile list to dict for enhanced pipeline
    repo_files_dict = {f.path: f.content for f in repo_files}
    
    print("\n" + "="*80)
    print("🔬 ENHANCED INDEXING START")
    print("="*80)
    print(f"   Repository: {repo_url}")
    print(f"   Files: {len(repo_files_dict)}")
    print("="*80)
    
    result = await pipeline.index_repository(
        repo_url=repo_url,
        repo_files=repo_files_dict,
        progress_callback=progress_callback
    )
    
    print("\n" + "="*80)
    print("✅ ENHANCED INDEXING COMPLETE")
    print("="*80)
    print(f"   Total chunks: {result.total_chunks}")
    print(f"   Knowledge graph nodes: {result.total_nodes}")
    print(f"   Knowledge graph edges: {result.total_edges}")
    print(f"   Frameworks detected: {result.frameworks_detected}")
    print(f"   Framework symbols: {result.framework_symbols}")
    print(f"   Languages: {result.languages}")
    print("="*80 + "\n")
    
    return result


@cl.step(name="Building Repo Map", type="tool")
async def build_repo_map_step(repo_files):
    """Step to build AST-based repository map for code navigation."""
    status_msg = cl.Message(content="")
    await status_msg.send()
    
    status_msg.content = "🗺️ Parsing code structure with AST..."
    await status_msg.update()
    
    try:
        repo_map = build_repo_map(repo_files)
        
        status_msg.content = f"🗺️ Built repo map: {repo_map.total_files} files, {repo_map.total_symbols} symbols"
        await status_msg.update()
        
        return repo_map
    except Exception as e:
        status_msg.content = f"⚠️ Repo map build warning: {str(e)} (continuing without map)"
        await status_msg.update()
        return None


async def handle_index_command(repo_url: str):
    """Handle the /index command to index a GitLab repository with enhanced pipeline."""
    await cl.Message(
        content=f"🔍 Starting **enhanced** indexing for repository: `{repo_url}`\n\n"
                f"This uses AST-based chunking, knowledge graph construction, and framework detection..."
    ).send()
    
    try:
        vector_store: VectorStore = cl.user_session.get("vector_store")
        
        # Fetch project metadata first
        project_name = repo_url.split("/")[-1]
        project_description = ""
        try:
            metadata = get_project_metadata(repo_url)
            project_name = metadata.get("name", project_name)
            project_description = metadata.get("description", "")
        except Exception as e:
            pass
        
        # Step 1: Fetch repository
        repo_files, stats = await fetch_repo_step(repo_url)
        
        if not repo_files:
            await cl.Message(
                content="❌ No indexable files found in the repository. Check the URL and your GitLab PAT permissions."
            ).send()
            return
        
        await cl.Message(
            content=f"✅ Fetched **{stats.files_indexed}** files ({stats.total_bytes / 1024:.1f} KB)\n"
                    f"   Skipped: {stats.files_skipped} files (ignored: {stats.skipped_reasons.get('ignored_pattern', 0)}, "
                    f"too large: {stats.skipped_reasons.get('too_large', 0)})"
        ).send()
        
        # Step 2: Build AST-based repo map for code navigation
        repo_map = await build_repo_map_step(repo_files)
        
        if repo_map and repo_map.total_symbols > 0:
            await cl.Message(
                content=f"✅ Built **repo map**: {repo_map.total_files} files, {repo_map.total_symbols} symbols, {len(repo_map.languages)} languages"
            ).send()
            
            # Store repo map in database
            try:
                map_json = repo_map.to_json()
                map_text = format_repo_map(repo_map, max_tokens=6000)
                vector_store.store_repo_map(
                    repo_url=repo_url,
                    map_json=map_json,
                    map_text=map_text,
                    total_files=repo_map.total_files,
                    total_symbols=repo_map.total_symbols,
                    languages=list(repo_map.languages)
                )
            except Exception as e:
                await cl.Message(content=f"⚠️ Could not store repo map: {e}").send()
        
        # Step 3: Enhanced indexing (AST chunking + knowledge graph + framework detection)
        result = await enhanced_index_step(repo_url, repo_files, project_description)
        
        # Set current repo for queries
        cl.user_session.set("current_repo", repo_url)
        cl.user_session.set("current_repo_map", repo_map)
        cl.user_session.set("open_files", set())
        
        # Build feature list based on what was created
        features = []
        features.append(f"• Files processed: {stats.files_indexed}")
        features.append(f"• AST chunks created: {result.total_chunks}")
        features.append(f"• Knowledge graph: {result.total_nodes} nodes, {result.total_edges} edges")
        if result.frameworks_detected:
            features.append(f"• Frameworks: {', '.join(result.frameworks_detected)}")
            features.append(f"• Framework symbols: {result.framework_symbols}")
        if repo_map:
            features.append(f"• Repo map: {repo_map.total_symbols} symbols")
        features.append(f"• Languages: {', '.join(result.languages)}")
        features.append(f"• Repository: `{repo_url}`")
        
        await cl.Message(
            content=f"🎉 **Repository indexed successfully with Enhanced Pipeline!**\n\n" +
                    "\n".join(features) +
                    f"\n\n**Enhanced Features:**\n"
                    f"  ✅ AST-aware code chunking\n"
                    f"  ✅ Knowledge graph for code relationships\n"
                    f"  ✅ Context enrichment (imports, callers, callees)\n"
                    f"\nYou can now ask questions like:\n"
                    f"  • \"What does this project do?\"\n"
                    f"  • \"What functions call the login handler?\"\n"
                    f"  • \"Show me all API routes\"\n"
                    f"  • \"Explain the architecture\""
        ).send()
        
    except ValueError as e:
        await cl.Message(content=f"❌ **Error:** {str(e)}").send()
    except Exception as e:
        await cl.Message(
            content=f"❌ **Unexpected error:** {str(e)}\n\nPlease check your configuration and try again."
        ).send()
        raise


@cl.step(name="Enhanced Retrieval", type="retrieval")
async def retrieve_step(query: str, repo_url: str):
    """Step to retrieve relevant code chunks using enhanced multi-stage retrieval."""
    pipeline: EnhancedRAGPipeline = cl.user_session.get("enhanced_pipeline")
    
    print("\n" + "="*80)
    print("🔎 ENHANCED RETRIEVAL START")
    print("="*80)
    print(f"   Query: {query}")
    print(f"   Repository: {repo_url}")
    print("="*80)
    
    # Perform enhanced retrieval
    output: RetrievalOutput = pipeline.retrieve(
        query=query,
        repo_url=repo_url,
        top_k=10,
        enrich_context=True
    )
    
    print("\n" + "="*80)
    print("✅ ENHANCED RETRIEVAL COMPLETE")
    print("="*80)
    print(f"   Results: {len(output.results)} enriched chunks")
    print(f"   Total tokens: {output.total_tokens}")
    print(f"   Retrieval stages:")
    for stage, count in output.retrieval_stages.items():
        print(f"      - {stage}: {count}")
    
    print("\n   ENRICHED CHUNKS:")
    for i, enriched in enumerate(output.results, 1):
        chunk = enriched.original_chunk
        print(f"   {i}. [{enriched.relevance_score:.4f}] {chunk.file_path}")
        print(f"      Lines: {chunk.start_line}-{chunk.end_line}")
        if chunk.symbol_name:
            print(f"      Symbol: {chunk.symbol_type}:{chunk.symbol_name}")
        
        # Show enrichments
        enrichment_types = list(enriched.enrichments.keys())
        if enrichment_types:
            print(f"      Enrichments: {[e.value for e in enrichment_types]}")
        
        # Preview content
        preview = chunk.content[:100].replace('\n', ' ').strip()
        print(f"      Preview: {preview}...")
    
    print("="*80 + "\n")
    
    return output


def format_enriched_chunks_for_context(output: RetrievalOutput) -> str:
    """Format enriched chunks for LLM context."""
    if not output.results:
        return "No relevant code snippets found."
    
    formatted_parts = []
    for i, enriched in enumerate(output.results, 1):
        chunk = enriched.original_chunk
        
        # Get the full enriched context
        full_context = enriched.get_full_context()
        
        similarity_pct = enriched.relevance_score * 100 if enriched.relevance_score else 0
        
        header = f"--- Snippet {i} [File: {chunk.file_path} (Lines {chunk.start_line}-{chunk.end_line})]"
        if chunk.symbol_name:
            header += f" [{chunk.symbol_type}: {chunk.symbol_name}]"
        header += f" [Relevance: {similarity_pct:.0f}%] ---"
        
        formatted_parts.append(
            f"{header}\n"
            f"```{chunk.language or 'text'}\n"
            f"{full_context}\n"
            f"```"
        )
    
    return "\n\n".join(formatted_parts)


@cl.on_message
async def on_message(message: cl.Message):
    """Handle incoming user messages."""
    user_input = message.content.strip()
    
    # Check for /index command
    index_match = INDEX_COMMAND_PATTERN.match(user_input)
    if index_match:
        repo_url = index_match.group(1).strip()
        await handle_index_command(repo_url)
        return
    
    # Check for /repos command to list indexed repos
    if user_input.lower() == "/repos":
        vector_store: VectorStore = cl.user_session.get("vector_store")
        repos = vector_store.list_repos()
        
        if repos:
            repo_list = "\n".join([
                f"  • `{r['repo_url']}` ({r['total_chunks']} chunks, indexed: {r['indexed_at']})"
                for r in repos
            ])
            await cl.Message(content=f"📚 **Indexed repositories:**\n{repo_list}").send()
        else:
            await cl.Message(content="No repositories indexed yet. Use `/index <gitlab-url>` to index one.").send()
        return
    
    # Check for /use command to switch repos
    use_match = re.match(r"^/use\s+(.+)$", user_input, re.IGNORECASE)
    if use_match:
        repo_url = use_match.group(1).strip()
        cl.user_session.set("current_repo", repo_url)
        await cl.Message(content=f"✅ Now using repository: `{repo_url}`").send()
        return
    
    # Check for /projects command to list available GitLab projects
    if user_input.lower() == "/projects":
        await cl.Message(content="🔍 Fetching your GitLab projects...").send()
        
        try:
            projects = list_all_projects(limit=50)
            vector_store: VectorStore = cl.user_session.get("vector_store")
            indexed_repos = {repo["repo_url"]: repo for repo in vector_store.list_repos()}
            
            if not projects:
                await cl.Message(content="No projects found. Make sure your GitLab PAT has the correct permissions.").send()
                return
            
            project_lines = []
            for project in projects[:30]:
                web_url = project["web_url"]
                name = project["name"]
                path = project["path"]
                desc = project["description"][:60] + "..." if len(project["description"]) > 60 else project["description"]
                
                is_indexed = web_url in indexed_repos
                status_icon = "✅" if is_indexed else "⚪"
                
                if is_indexed:
                    chunks = indexed_repos[web_url]["total_chunks"]
                    project_lines.append(f"{status_icon} **{name}** (`{path}`)\n   📦 {chunks} chunks | [Index]({web_url})\n   *{desc}*")
                else:
                    project_lines.append(f"{status_icon} **{name}** (`{path}`)\n   `/index {web_url}`\n   *{desc}*")
            
            projects_text = "\n\n".join(project_lines)
            
            response = f"""**📚 Your GitLab Projects**

{projects_text}

**Legend:**
✅ = Already indexed
⚪ = Not indexed yet

**To index a project:** Copy the `/index` command shown above or use `/index <url>`
"""
            await cl.Message(content=response).send()
            
        except Exception as e:
            await cl.Message(content=f"❌ Error fetching projects: {str(e)}").send()
        return
    
    # Check for /help command
    if user_input.lower() == "/help":
        help_text = f"""**Available Commands:**

• `/projects` - Browse all your GitLab projects and see which are indexed
• `/index <gitlab-url>` - Index a GitLab repository (uses Enhanced Pipeline)
• `/repos` - List all indexed repositories
• `/use <repo-url>` - Switch to a specific repository for questions
• `/help` - Show this help message

**🔀 Intelligent Model Routing:**
Your questions are automatically routed to the best model:
• ⚡ **{ROUTING_MODEL}** - Quick explanations, summaries, "what is X?" (streaming)
• 🧠 **{CODEGEN_MODEL}** - Code generation, debugging, refactoring (deep reasoning)

**Enhanced Pipeline Features:**
• AST-based code chunking (preserves function/class boundaries)
• Knowledge graph for code relationships
• Multi-stage retrieval (vector → graph expansion → reranking)
• Context enrichment (imports, parent classes, callers/callees)

**Asking Questions:**
Just type your question about the code! For example:
• "How is authentication implemented?" → ⚡ Quick answer
• "Write a function to validate emails" → 🧠 Deep reasoning
• "Refactor this circular dependency" → 🧠 Deep reasoning
"""
        await cl.Message(content=help_text).send()
        return
    
    # Handle regular questions with Enhanced RAG + Model Routing
    current_repo = cl.user_session.get("current_repo")
    
    if not current_repo:
        vector_store: VectorStore = cl.user_session.get("vector_store")
        repos = vector_store.list_repos()
        
        if repos:
            current_repo = repos[0]["repo_url"]
            cl.user_session.set("current_repo", current_repo)
            await cl.Message(content=f"ℹ️ Using most recent repository: `{current_repo}`").send()
        else:
            await cl.Message(
                content="❌ No repositories indexed yet. Use `/index <gitlab-url>` to index a repository first."
            ).send()
            return
    
    # Enhanced retrieval
    try:
        retrieval_output = await retrieve_step(user_input, current_repo)
    except Exception as e:
        print(f"Retrieval error: {e}")
        await cl.Message(content=f"⚠️ Retrieval error: {str(e)}. The repository may need to be re-indexed.").send()
        return
    
    if not retrieval_output.results:
        vector_store: VectorStore = cl.user_session.get("vector_store")
        repo_stats = vector_store.get_repo_stats(current_repo)
        
        if repo_stats and repo_stats.get("total_chunks", 0) > 0:
            await cl.Message(
                content=f"I couldn't find relevant code for your question in this repository ({repo_stats['total_chunks']} chunks indexed).\n\n💡 Try:\n• Rephrasing your question\n• Using different keywords\n• Asking about specific files or functions"
            ).send()
        else:
            await cl.Message(
                content=f"❌ This repository appears to be empty or not fully indexed.\n\nTry re-indexing: `/index {current_repo}`"
            ).send()
        return
    
    # Track open files
    open_files = cl.user_session.get("open_files") or set()
    for enriched in retrieval_output.results:
        open_files.add(enriched.original_chunk.file_path)
    cl.user_session.set("open_files", open_files)
    
    # ==========================================================================
    # MODEL ROUTING: Classify query complexity and select appropriate model
    # ==========================================================================
    task_type = await classify_task_complexity(user_input, use_llm=True)
    model, model_name, is_reasoning_model = get_model_for_task(task_type)
    model_indicator = get_model_indicator(task_type, model_name)
    
    print(f"\n🔀 MODEL ROUTING: {task_type.value} → {model_name}")
    
    # Build sources content with enrichment info
    sources_lines = []
    sources_lines.append(f"**🔬 Enhanced Retrieval Stats:**")
    sources_lines.append(f"  • Results: {len(retrieval_output.results)} enriched chunks")
    sources_lines.append(f"  • Total tokens: {retrieval_output.total_tokens}")
    sources_lines.append(f"  • Stages: {retrieval_output.retrieval_stages}")
    sources_lines.append(f"  • **Model**: {model_indicator}")
    sources_lines.append("")
    sources_lines.append("**📚 Retrieved Chunks:**")
    
    for enriched in retrieval_output.results:
        chunk = enriched.original_chunk
        score = enriched.relevance_score * 100 if enriched.relevance_score else 0
        line = f"• **{chunk.file_path}** (Lines {chunk.start_line}-{chunk.end_line}) - {score:.0f}% match"
        if chunk.symbol_name:
            line += f" [{chunk.symbol_type}: {chunk.symbol_name}]"
        enrichment_types = [e.value for e in enriched.enrichments.keys()]
        if enrichment_types:
            line += f"\n  Enriched with: {', '.join(enrichment_types)}"
        sources_lines.append(line)
    
    sources_content = "\n".join(sources_lines)
    
    # ==========================================================================
    # GENERATE RESPONSE: Different flow for reasoning models vs gpt-4o
    # ==========================================================================
    context = format_enriched_chunks_for_context(retrieval_output)
    messages = build_messages_for_model(user_input, context, is_reasoning_model)
    
    if is_reasoning_model:
        # Reasoning models (o3, o4-mini): Non-streaming response
        # Show thinking indicator while waiting
        thinking_msg = cl.Message(content=f"{model_indicator}...\n\n*Reasoning through your code question...*")
        await thinking_msg.send()
        
        try:
            # Invoke (no streaming for reasoning models)
            response = await model.ainvoke(messages)
            answer = response.content
            
            # Remove thinking message and show answer
            await thinking_msg.remove()
            
            response_msg = cl.Message(content=answer)
            await response_msg.send()
            
        except Exception as e:
            await thinking_msg.remove()
            error_msg = f"❌ Error from {model_name}: {str(e)}"
            print(f"Reasoning model error: {e}")
            
            # Fallback to gpt-4o on error
            print("Falling back to gpt-4o...")
            fallback_model = ChatOpenAI(
                model=ROUTING_MODEL,
                api_key=os.getenv("OPENAI_API_KEY"),
                temperature=0.1,
                streaming=True
            )
            fallback_messages = build_messages_for_model(user_input, context, is_reasoning_model=False)
            
            response_msg = cl.Message(content=f"*Fallback to {ROUTING_MODEL}*\n\n")
            await response_msg.send()
            
            async for token_chunk in fallback_model.astream(fallback_messages):
                if token_chunk.content:
                    await response_msg.stream_token(token_chunk.content)
            
            await response_msg.update()
    else:
        # gpt-4o: Streaming response
        response_msg = cl.Message(content="")
        await response_msg.send()
        
        async for token_chunk in model.astream(messages):
            if token_chunk.content:
                await response_msg.stream_token(token_chunk.content)
        
        await response_msg.update()
    
    # Add sources as elements
    elements = [
        cl.Text(
            name="📚 Sources & Enrichment",
            content=sources_content,
            display="side"
        )
    ]
    response_msg.elements = elements
    await response_msg.update()



if __name__ == "__main__":
    print("Run with: chainlit run app.py -w")
