"""
RAG chain implementation using LangChain.

Handles embeddings generation and LLM-based answer generation
with strict citation requirements.

Supports two-stage hybrid RAG:
1. Stage 1 (Planning): LLM analyzes repo map to identify relevant files
2. Stage 2 (Retrieval): Scoped vector search within selected files

Multi-model routing:
- gpt-4o: Fast chat/explanations (CHAT)
- o1-mini: Code generation with reasoning (CODE_GEN)
- o1: Complex debugging/architecture (DEBUG)
"""

import os
import json
import re
from typing import AsyncIterator, Optional, List, Tuple

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

from .vector_store import get_vector_store
from .chunker import CodeChunk
from .repo_map import RepoMap, format_repo_map
from .query_intent import TaskType

load_dotenv()

# Model configuration
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# Multi-model routing configuration
ROUTING_MODEL = os.getenv("ROUTING_MODEL", "gpt-4o")      # Fast chat/explanations
CODEGEN_MODEL = os.getenv("CODEGEN_MODEL", "o4-mini")    # Code generation with reasoning (newer, same price as o1-mini)
DEBUG_MODEL = os.getenv("DEBUG_MODEL", "o3")              # Complex debugging/architecture (7.5x cheaper than o1)

# Legacy fallback
CHAT_MODEL = os.getenv("CHAT_MODEL", ROUTING_MODEL)


# System prompt template enforcing strict citation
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


# Stage 1: Planning prompt for repo map navigation
PLANNING_PROMPT_TEMPLATE = """You are an expert code navigator. Your task is to identify which files are most relevant to answer the user's question.

# REPOSITORY STRUCTURE (Code Map)
This shows the repository's file structure with function and class signatures:

{repo_map}

# USER QUESTION
{query}

# INSTRUCTIONS
1. Analyze the repository structure above.
2. Identify the files that are MOST LIKELY to contain the answer to the user's question.
3. Consider:
   - File names that match query terms
   - Functions/classes whose names or signatures are relevant
   - Import relationships (if file A imports file B, and A is relevant, B might be too)
4. Return a JSON array of file paths, ordered by relevance (most relevant first).
5. Include 3-7 files maximum. Only include more if the question clearly spans many components.

# RESPONSE FORMAT
Respond with ONLY a JSON array of file paths. No explanation, no markdown.

Example:
["src/auth/login.py", "src/models/user.py", "src/utils/tokens.py"]

Your response:"""


# =============================================================================
# PROMPT TEMPLATES FOR DIFFERENT MODEL TIERS
# =============================================================================

# GPT-4o prompt: Standard system + user format (supports system role)
SYSTEM_PROMPT_GPT4O = """You are an expert coding assistant helping a developer understand their codebase.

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


# o1/o1-mini prompt: Direct, no CoT prompting (merged user message - o1 does NOT support system role)
# Key differences for o1:
# - No "think step by step" or chain-of-thought instructions (o1 does this automatically)
# - Direct, concise instructions
# - Merged into a single user message (o1 doesn't support system role)
O1_PROMPT_TEMPLATE = """You are a coding expert. Answer using ONLY the code context below.

CODE CONTEXT:
{context}

USER QUESTION:
{query}

REQUIREMENTS:
- Cite files and line numbers: [File: path/to/file.py (Lines X-Y)]
- If the answer isn't in the context, say so explicitly
- Use code blocks with syntax highlighting"""


def get_model_for_task(task_type: TaskType) -> Tuple[ChatOpenAI, str, bool]:
    """
    Get the appropriate model instance for a task type.
    
    Reasoning models (o1, o3, o4-mini, o1-mini) have specific requirements:
    - No streaming support
    - No temperature parameter (always uses internal reasoning)
    - No system role (must merge into user message)
    
    Args:
        task_type: The classified task complexity
        
    Returns:
        Tuple of (model instance, model name, is_reasoning_model)
    """
    api_key = os.getenv("OPENAI_API_KEY")
    
    # Check if model is a reasoning model (o-series)
    def is_reasoning_model(model_name: str) -> bool:
        return model_name.startswith("o1") or model_name.startswith("o3") or model_name.startswith("o4")
    
    if task_type == TaskType.DEBUG:
        # o3: Complex debugging, architecture analysis (cheaper than o1)
        model_name = DEBUG_MODEL
        return (
            ChatOpenAI(
                model=model_name,
                api_key=api_key,
                streaming=False,
            ),
            model_name,
            is_reasoning_model(model_name)
        )
    
    elif task_type == TaskType.CODE_GEN:
        # o4-mini: Code generation with reasoning (newer model, great value)
        model_name = CODEGEN_MODEL
        return (
            ChatOpenAI(
                model=model_name,
                api_key=api_key,
                streaming=False,
            ),
            model_name,
            is_reasoning_model(model_name)
        )
    
    else:  # TaskType.CHAT
        # gpt-4o: Fast chat, explanations, summaries
        model_name = ROUTING_MODEL
        return (
            ChatOpenAI(
                model=model_name,
                api_key=api_key,
                temperature=0.1,
                streaming=True,
            ),
            model_name,
            is_reasoning_model(model_name)
        )


def build_messages_for_model(
    query: str,
    context: str,
    is_reasoning_model: bool
) -> List:
    """
    Build messages appropriate for the target model.
    
    For reasoning models (o1/o3/o4-mini): Single user message (no system role supported)
    For gpt-4o: Standard system + user format
    
    Args:
        query: User's question
        context: Formatted code context
        is_reasoning_model: Whether targeting o-series reasoning model
        
    Returns:
        List of messages for the chat model
    """
    if is_reasoning_model:
        # Reasoning models: Merge into single user message, direct instructions
        prompt = O1_PROMPT_TEMPLATE.format(context=context, query=query)
        return [HumanMessage(content=prompt)]
    else:
        # gpt-4o: Standard system + user format
        system_prompt = SYSTEM_PROMPT_GPT4O.format(context=context)
        return [
            SystemMessage(content=system_prompt),
            HumanMessage(content=query)
        ]


def get_model_indicator(task_type: TaskType, model_name: str) -> str:
    """Get a user-friendly indicator for the model being used."""
    indicators = {
        TaskType.CHAT: f"⚡ Quick answer ({model_name})",
        TaskType.CODE_GEN: f"🧠 Deep code reasoning ({model_name})",
        TaskType.DEBUG: f"🔬 Complex analysis ({model_name})",
    }
    return indicators.get(task_type, f"💬 {model_name}")



# Keywords that indicate a "structural" query best answered with repo map
# These are phrase-based to reduce false positives
STRUCTURAL_QUERY_KEYWORDS = [
    "where is", "where are", "how does", "how do", "what is", "what are",
    "find the", "find all", "locate", "show me the", "show me all",
    "architecture", "structure", "overview", "purpose",
    "which file", "which class", "which function", "which method",
    "calls", "imports", "depends on", "uses",
    "defined", "declaration", "implemented",
    "flow", "workflow", "explain how", "explain the"
]


def format_chunks_for_context(chunks: list[dict]) -> str:
    """
    Format retrieved chunks for inclusion in the system prompt.
    
    Args:
        chunks: List of chunk dictionaries from vector search
    
    Returns:
        Formatted context string
    """
    if not chunks:
        return "No relevant code snippets found."
    
    formatted_parts = []
    for i, chunk in enumerate(chunks, 1):
        similarity_pct = chunk.get("similarity", 0) * 100
        formatted_parts.append(
            f"--- Snippet {i} [File: {chunk['file_path']} (Lines {chunk['start_line']}-{chunk['end_line']})] "
            f"[Relevance: {similarity_pct:.0f}%] ---\n"
            f"```{chunk.get('language', 'text')}\n"
            f"{chunk['content']}\n"
            f"```"
        )
    
    return "\n\n".join(formatted_parts)


class RAGChain:
    """RAG chain for code question answering."""
    
    def __init__(self):
        """Initialize the RAG chain with embeddings and chat models."""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY environment variable required."
            )
        
        self.embeddings = OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            api_key=api_key
        )
        
        self.chat_model = ChatOpenAI(
            model=CHAT_MODEL,
            api_key=api_key,
            temperature=0.1,  # Low temperature for factual answers
            streaming=True
        )
        
        # Non-streaming model for planning stage
        self.planning_model = ChatOpenAI(
            model=CHAT_MODEL,
            api_key=api_key,
            temperature=0.0,  # Zero temperature for deterministic file selection
            streaming=False
        )
        
        self.vector_store = get_vector_store()
    
    async def embed_text(self, text: str) -> list[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
        
        Returns:
            Embedding vector
        """
        return await self.embeddings.aembed_query(text)
    
    async def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 100,
        progress_callback=None
    ) -> list[list[float]]:
        """
        Generate embeddings for multiple texts in batches.
        
        Args:
            texts: List of texts to embed
            batch_size: Number of texts per API call
            progress_callback: Optional async callback for progress
        
        Returns:
            List of embedding vectors
        """
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = await self.embeddings.aembed_documents(batch)
            all_embeddings.extend(batch_embeddings)
            
            if progress_callback:
                await progress_callback(
                    f"Generated embeddings: {min(i + batch_size, len(texts))}/{len(texts)}"
                )
        
        return all_embeddings
    
    def _is_structural_query(self, query: str) -> bool:
        """Check if query is best answered using repo map navigation."""
        query_lower = query.lower()
        return any(keyword in query_lower for keyword in STRUCTURAL_QUERY_KEYWORDS)
    
    async def plan_with_map(
        self,
        query: str,
        repo_map_text: str
    ) -> List[str]:
        """
        Stage 1: Use LLM to identify relevant files from repo map.
        
        Args:
            query: User's question
            repo_map_text: Formatted repo map text
            
        Returns:
            List of file paths identified as relevant
        """
        # Build the planning prompt
        prompt = PLANNING_PROMPT_TEMPLATE.format(
            repo_map=repo_map_text,
            query=query
        )
        
        messages = [HumanMessage(content=prompt)]
        
        try:
            # Get non-streaming response for planning
            response = await self.planning_model.ainvoke(messages)
            response_text = response.content.strip()
            
            # Parse the JSON array of file paths
            # Handle potential markdown code blocks
            if "```" in response_text:
                # Extract JSON from code block
                match = re.search(r'```(?:json)?\s*(\[.*?\])\s*```', response_text, re.DOTALL)
                if match:
                    response_text = match.group(1)
            
            file_paths = json.loads(response_text)
            
            if isinstance(file_paths, list):
                # Validate and clean paths
                return [p.strip() for p in file_paths if isinstance(p, str) and p.strip()]
            
            return []
            
        except json.JSONDecodeError as e:
            # If JSON parsing fails, try to extract paths with regex
            paths = re.findall(r'["\']([^"\']+\.[a-zA-Z]+)["\']', response_text)
            return paths[:7] if paths else []
        except Exception as e:
            import logging
            logging.warning(f"Planning stage failed: {e}")
            return []
    
    async def retrieve_hybrid(
        self,
        query: str,
        repo_url: str,
        repo_map: Optional[RepoMap] = None,
        repo_map_text: Optional[str] = None,
        top_k: int = 8
    ) -> list[dict]:
        """
        Two-stage hybrid retrieval using repo map + vector search.
        
        Stage 1: If repo map available and query is structural, use LLM
                 to identify relevant files from the map.
        Stage 2: Perform vector search, optionally scoped to selected files.
        
        Falls back to pure vector search if no map or for semantic queries.
        
        Args:
            query: User's question
            repo_url: Repository URL
            repo_map: Optional RepoMap object
            repo_map_text: Optional pre-formatted map text
            top_k: Number of chunks to retrieve
            
        Returns:
            List of relevant chunk dictionaries
        """
        import logging
        logger = logging.getLogger(__name__)
        
        print("\n" + "="*80)
        print("🔍 HYBRID RETRIEVAL START")
        print("="*80)
        print(f"   Query: {query}")
        print(f"   Repo: {repo_url}")
        print(f"   Top-K: {top_k}")
        print(f"   Has repo_map object: {repo_map is not None}")
        print(f"   Has repo_map_text: {repo_map_text is not None}")
        print("="*80)
        
        logger.info("\n" + "="*80)
        logger.info("🔍 HYBRID RETRIEVAL")
        logger.info(f"   Query: {query}")
        logger.info(f"   Repo: {repo_url}")
        logger.info(f"   Top-K: {top_k}")
        logger.info("="*80)
        
        planned_files = []
        use_map = False
        
        # Decide whether to use repo map navigation
        is_structural = self._is_structural_query(query)
        print(f"\n   Is structural query: {is_structural}")
        
        if (repo_map or repo_map_text) and is_structural:
            use_map = True
            print("\n" + "="*80)
            print("📍 REPO MAP PLANNING STAGE")
            print("="*80)
            logger.info("\n📍 Using repo map for structural query navigation")
            
            # Format map if we have the object but not text
            if not repo_map_text and repo_map:
                repo_map_text = format_repo_map(repo_map, query=query, max_tokens=4000)
            
            if repo_map_text:
                # Stage 1: LLM planning
                print("   Planning relevant files with LLM...")
                logger.info("   Planning relevant files with LLM...")
                planned_files = await self.plan_with_map(query, repo_map_text)
                print(f"   ✅ LLM identified {len(planned_files)} relevant files:")
                for f in planned_files:
                    print(f"      - {f}")
                logger.info(f"   ✅ Planned {len(planned_files)} files: {planned_files[:5]}")
                if len(planned_files) > 5:
                    logger.info(f"      ... and {len(planned_files) - 5} more files")
                print("="*80)
        
        # Stage 2: Vector search (scoped or full)
        print("\n" + "="*80)
        print("🔎 VECTOR SEARCH STAGE")
        print("="*80)
        logger.info("\n🔎 Vector search stage")
        query_embedding = await self.embed_text(query)
        
        if planned_files:
            # Scoped search within planned files
            print(f"   Searching within {len(planned_files)} planned files...")
            logger.info(f"   Searching within {len(planned_files)} planned files...")
            chunks = self.vector_store.search_similar_in_files(
                query_embedding=query_embedding,
                repo_url=repo_url,
                file_paths=planned_files,
                top_k=top_k,
                similarity_threshold=0.15
            )
            print(f"   ✅ Found {len(chunks)} chunks in planned files")
            logger.info(f"   ✅ Found {len(chunks)} chunks in planned files")
            
            # If scoped search returns too few results, supplement with full search
            if len(chunks) < 3:
                print(f"   ⚠️  Too few results, supplementing with full search...")
                logger.info(f"   ⚠️  Too few results, supplementing with full search...")
                additional = self.vector_store.search_similar(
                    query_embedding=query_embedding,
                    repo_url=repo_url,
                    top_k=top_k - len(chunks),
                    similarity_threshold=0.2
                )
                # Add non-duplicate chunks
                existing_paths = {(c['file_path'], c['start_line']) for c in chunks}
                for chunk in additional:
                    key = (chunk['file_path'], chunk['start_line'])
                    if key not in existing_paths:
                        chunks.append(chunk)
                        existing_paths.add(key)
                print(f"   Added {len(additional)} additional chunks from full search")
                logger.info(f"   Added {len(additional)} additional chunks from full search")
        else:
            # Fall back to standard retrieval
            print("   Using standard vector retrieval (no map planning)")
            logger.info("   Using standard vector retrieval (no map planning)")
            chunks = await self.retrieve(query, repo_url, top_k)
        
        # Log the final results
        print("\n" + "="*80)
        print(f"✅ RETRIEVAL COMPLETE: {len(chunks)} chunks retrieved")
        print("="*80)
        logger.info(f"\n✅ Hybrid retrieval complete: {len(chunks)} chunks retrieved")
        for i, chunk in enumerate(chunks, 1):
            score = chunk.get('similarity', 0)
            print(f"   {i}. [{score:.4f}] {chunk['file_path']} (Lines {chunk.get('start_line', '?')}-{chunk.get('end_line', '?')})")
            logger.info(f"   {i}. {chunk['file_path']} (score: {score:.4f})")
            content_preview = chunk['content'][:100].replace('\n', ' ').strip()
            print(f"      Preview: {content_preview}...")
            logger.info(f"      {content_preview}...")
        print("="*80 + "\n")
        logger.info("="*80 + "\n")
        
        return chunks
    
    async def retrieve(
        self,
        query: str,
        repo_url: Optional[str] = None,
        top_k: int = 5
    ) -> list[dict]:
        """
        Retrieve relevant code chunks for a query.
        
        Args:
            query: User's question
            repo_url: Optional repository URL to filter
            top_k: Number of chunks to retrieve
        
        Returns:
            List of relevant chunk dictionaries
        """
        print("\n" + "="*80)
        print("🔎 STANDARD VECTOR RETRIEVAL (from retrieve())")
        print("="*80)
        print(f"   Query: {query[:80]}...")
        print(f"   Repo filter: {repo_url}")
        print(f"   Top-K: {top_k}")
        
        # Detect if this is a high-level documentation query
        doc_keywords = ["what does", "what is", "overview", "about", "purpose", "description", "explain the project", "how does", "summary", "features"]
        is_doc_query = any(keyword in query.lower() for keyword in doc_keywords)
        print(f"   Is doc query: {is_doc_query}")
        
        # Embed the query
        query_embedding = await self.embed_text(query)
        print(f"   Query embedding: {len(query_embedding)} dimensions")
        
        # Get more results if it's a doc query to allow filtering
        search_limit = top_k * 3 if is_doc_query else top_k
        print(f"   Search limit: {search_limit} (boosted for doc query: {is_doc_query})")
        
        # Search for similar chunks
        print("   Searching vector store...")
        chunks = self.vector_store.search_similar(
            query_embedding=query_embedding,
            repo_url=repo_url,
            top_k=search_limit,
            similarity_threshold=0.15  # Lower threshold to catch summaries
        )
        print(f"   Raw results from vector store: {len(chunks)} chunks")
        
        # Log raw results before boosting
        print("\n   RAW RESULTS (before boosting):")
        for i, chunk in enumerate(chunks[:5], 1):
            print(f"      {i}. [{chunk.get('similarity', 0):.4f}] {chunk['file_path']}")
        if len(chunks) > 5:
            print(f"      ... and {len(chunks) - 5} more")
        
        # Boost documentation and summary files in results
        if chunks:
            # Summaries generated by code analyzer get highest boost
            summary_patterns = ["__project_summary__", "__summary__"]
            doc_files = ["readme", "contributing", "changelog", "docs/", "documentation", "index.md", ".md"]
            metadata_files = ["package.json", "setup.py", "pyproject.toml", "cargo.toml", "composer.json"]
            
            for chunk in chunks:
                file_lower = chunk["file_path"].lower()
                
                # HIGHEST boost for generated summaries (these answer "what does X do?" questions)
                if any(pattern in file_lower for pattern in summary_patterns):
                    if "__project_summary__" in file_lower:
                        chunk["similarity"] = min(chunk["similarity"] * 2.5, 1.0)  # Project summary = top priority
                    else:
                        chunk["similarity"] = min(chunk["similarity"] * 2.0, 1.0)  # File summaries
                
                # Boost documentation files
                elif any(doc in file_lower for doc in doc_files):
                    if "readme" in file_lower:
                        if chunk.get("start_line", 999) <= 50:
                            chunk["similarity"] = min(chunk["similarity"] * 1.8, 1.0)
                        else:
                            chunk["similarity"] = min(chunk["similarity"] * 1.5, 1.0)
                    else:
                        chunk["similarity"] = min(chunk["similarity"] * 1.4, 1.0)
                
                # Boost package/metadata files
                elif any(meta in file_lower for meta in metadata_files):
                    chunk["similarity"] = min(chunk["similarity"] * 1.5, 1.0)
            
            # Re-sort by boosted similarity and take top_k
            chunks = sorted(chunks, key=lambda x: x["similarity"], reverse=True)[:top_k]
        
        # Log final results
        print("\n   FINAL RESULTS (after boosting & re-ranking):")
        print("="*80)
        for i, chunk in enumerate(chunks, 1):
            score = chunk.get('similarity', 0)
            print(f"   {i}. [{score:.4f}] {chunk['file_path']} (Lines {chunk.get('start_line', '?')}-{chunk.get('end_line', '?')})")
            content_preview = chunk['content'][:100].replace('\n', ' ').strip()
            print(f"      Preview: {content_preview}...")
        print("="*80 + "\n")
        
        return chunks
    
    async def generate_answer(
        self,
        query: str,
        repo_url: Optional[str] = None,
        top_k: int = 5
    ) -> AsyncIterator[str]:
        """
        Generate a streaming answer for a code question.
        
        Args:
            query: User's question
            repo_url: Optional repository URL to filter
            top_k: Number of context chunks to use
        
        Yields:
            Answer tokens as they're generated
        """
        # Retrieve relevant chunks
        chunks = await self.retrieve(query, repo_url, top_k)
        
        # Format context
        context = format_chunks_for_context(chunks)
        
        # Build messages
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context)
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=query)
        ]
        
        # Stream the response
        async for chunk in self.chat_model.astream(messages):
            if chunk.content:
                yield chunk.content
    
    async def generate_answer_with_sources(
        self,
        query: str,
        repo_url: Optional[str] = None,
        top_k: int = 5
    ) -> tuple[AsyncIterator[str], list[dict]]:
        """
        Generate answer and return sources.
        
        Args:
            query: User's question
            repo_url: Optional repository URL to filter
            top_k: Number of context chunks
        
        Returns:
            Tuple of (answer stream, list of source chunks)
        """
        # Retrieve chunks first
        chunks = await self.retrieve(query, repo_url, top_k)
        
        # Format context
        context = format_chunks_for_context(chunks)
        
        # Build messages
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context)
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=query)
        ]
        
        # Create streaming generator
        async def stream_answer():
            async for chunk in self.chat_model.astream(messages):
                if chunk.content:
                    yield chunk.content
        
        return stream_answer(), chunks
    
    async def generate_answer_hybrid(
        self,
        query: str,
        repo_url: str,
        repo_map: Optional[RepoMap] = None,
        repo_map_text: Optional[str] = None,
        top_k: int = 8
    ) -> tuple[AsyncIterator[str], list[dict], List[str]]:
        """
        Generate answer using two-stage hybrid retrieval.
        
        Uses repo map for planning (Stage 1) then scoped vector search
        (Stage 2) for better code understanding.
        
        Args:
            query: User's question
            repo_url: Repository URL
            repo_map: Optional RepoMap object
            repo_map_text: Optional pre-formatted map text
            top_k: Number of context chunks
        
        Returns:
            Tuple of (answer stream, source chunks, planned file paths)
        """
        # Get planned files for transparency
        planned_files = []
        
        if (repo_map or repo_map_text) and self._is_structural_query(query):
            if not repo_map_text and repo_map:
                repo_map_text = format_repo_map(repo_map, query=query, max_tokens=4000)
            if repo_map_text:
                planned_files = await self.plan_with_map(query, repo_map_text)
        
        # Retrieve using hybrid approach
        chunks = await self.retrieve_hybrid(
            query=query,
            repo_url=repo_url,
            repo_map=repo_map,
            repo_map_text=repo_map_text,
            top_k=top_k
        )
        
        # Format context
        context = format_chunks_for_context(chunks)
        
        # Build messages
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context)
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=query)
        ]
        
        # Create streaming generator
        async def stream_answer():
            async for chunk in self.chat_model.astream(messages):
                if chunk.content:
                    yield chunk.content
        
        return stream_answer(), chunks, planned_files


# Module-level instance
_rag_chain: Optional[RAGChain] = None


def get_rag_chain() -> RAGChain:
    """Get the singleton RAG chain instance."""
    global _rag_chain
    if _rag_chain is None:
        _rag_chain = RAGChain()
    return _rag_chain
