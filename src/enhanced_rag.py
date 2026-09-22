"""
Enhanced RAG Integration Module.

This module provides a unified interface for the enhanced RAG pipeline:
- AST-based chunking (symbol-boundary aware)
- Knowledge graph construction
- Framework-aware symbol extraction
- Multi-stage retrieval (vector → graph → cross-encoder)
- Context enrichment

Usage:
    from src.enhanced_rag import EnhancedRAGPipeline

    pipeline = EnhancedRAGPipeline(embeddings, vector_store)
    
    # Index a repository
    await pipeline.index_repository(repo_url, repo_files)
    
    # Query with enhanced retrieval
    results = pipeline.retrieve(query, repo_url)
"""

import logging
from typing import List, Dict, Optional, Any
from dataclasses import dataclass

from .ast_chunker import ASTChunker, ASTCodeChunk
from .knowledge_graph import CodeGraph, CodeGraphBuilder
from .context_enricher import ContextEnricher, EnrichmentConfig, EnrichedChunk
from .multi_stage_retriever import (
    MultiStageRetriever,
    RetrievalConfig,
    RetrievalResult,
    QdrantSearchAdapter
)
from .frameworks.detector import FrameworkDetector
from .frameworks.registry import FrameworkRegistry
from .frameworks.symbols import FrameworkSymbol, FrameworkAnalysis
from .frameworks.file_classifier import FileClassifier, FileCategory
from .chunker import CodeChunk
from .gitlab_client import RepoFile

logger = logging.getLogger(__name__)


@dataclass
class IndexingResult:
    """Result of indexing a repository."""
    total_chunks: int
    total_nodes: int
    total_edges: int
    frameworks_detected: List[str]
    framework_symbols: int
    languages: List[str]


@dataclass
class RetrievalOutput:
    """Output from enhanced retrieval."""
    results: List[EnrichedChunk]
    total_tokens: int
    retrieval_stages: Dict[str, int]  # Stage -> count


class EnhancedRAGPipeline:
    """
    Unified pipeline for enhanced RAG operations.
    
    Combines AST chunking, knowledge graphs, framework extraction,
    and multi-stage retrieval into a single interface.
    """
    
    def __init__(
        self,
        embeddings,
        vector_store,
        use_cross_encoder: bool = True,
        max_context_tokens: int = 8000
    ):
        """
        Initialize the enhanced RAG pipeline.
        
        Args:
            embeddings: Embedding model (e.g., OpenAI embeddings)
            vector_store: Vector store instance
            use_cross_encoder: Whether to use cross-encoder for reranking
            max_context_tokens: Maximum tokens for context enrichment
        """
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.use_cross_encoder = use_cross_encoder
        self.max_context_tokens = max_context_tokens
        
        # Initialize components
        self.ast_chunker = ASTChunker()
        self.framework_detector = FrameworkDetector()
        self.framework_registry = FrameworkRegistry()
        
        # These are built per-repo during indexing
        self._graphs: Dict[str, CodeGraph] = {}
        self._framework_analyses: Dict[str, FrameworkAnalysis] = {}
    
    async def index_repository(
        self,
        repo_url: str,
        repo_files: Dict[str, str],
        progress_callback=None
    ) -> IndexingResult:
        """
        Index a repository with enhanced processing.
        
        Args:
            repo_url: Repository URL for identification
            repo_files: Dict of file_path -> content
            progress_callback: Optional async callback for progress updates
            
        Returns:
            IndexingResult with statistics
        """
        if progress_callback:
            await progress_callback("Starting enhanced indexing...")
        
        # Step 1: Detect frameworks
        if progress_callback:
            await progress_callback("Detecting frameworks...")
        
        # FrameworkDetector.detect() takes file_paths list and optional file_contents dict
        file_paths = list(repo_files.keys())
        detected_frameworks = self.framework_detector.detect(file_paths, repo_files)
        framework_names = [fw.name for fw in detected_frameworks]
        logger.info(f"Detected frameworks: {framework_names}")
        
        # Initialize file classifier with detected frameworks
        file_classifier = FileClassifier(framework_names)
        
        # Step 2: AST-based chunking with file classification
        if progress_callback:
            await progress_callback("Chunking code with AST awareness...")
        
        all_chunks: List[ASTCodeChunk] = []
        for file_path, content in repo_files.items():
            # Classify the file
            file_category, file_priority = file_classifier.get_category_and_priority(file_path)
            
            # Create RepoFile object for AST chunker
            repo_file = RepoFile(
                path=file_path,
                content=content,
                language=self._detect_language(file_path),
                size=len(content)
            )
            chunks = self.ast_chunker.chunk_file(repo_file)
            
            # Add file classification to each chunk
            for chunk in chunks:
                chunk.file_category = file_category.value
                chunk.file_priority = file_priority
            
            all_chunks.extend(chunks)
        
        logger.info(f"Created {len(all_chunks)} AST-aware chunks")
        
        # Step 3: Build knowledge graph
        if progress_callback:
            await progress_callback("Building knowledge graph...")
        
        from .ast_parser import MultiLanguageParser
        parser = MultiLanguageParser()
        
        all_file_symbols = []
        for file_path, content in repo_files.items():
            language = self._detect_language(file_path)
            file_symbols = parser.parse_file(file_path, content, language)
            all_file_symbols.append(file_symbols)
        
        graph_builder = CodeGraphBuilder()
        graph = graph_builder.build_from_file_symbols(all_file_symbols)
        self._graphs[repo_url] = graph
        
        logger.info(f"Built graph with {len(graph.get_all_nodes())} nodes, {len(graph.get_all_edges())} edges")
        
        # Step 4: Extract framework-specific symbols
        if progress_callback:
            await progress_callback("Extracting framework symbols...")
        
        all_framework_symbols: List[FrameworkSymbol] = []
        
        for fw_info in detected_frameworks:
            extractor = self.framework_registry.get_extractor(fw_info.name)
            if extractor:
                for file_path, content in repo_files.items():
                    if extractor.should_process(file_path):
                        symbols = extractor.extract(file_path, content, fw_info)
                        all_framework_symbols.extend(symbols)
                        
                        # Add framework symbols to graph
                        for symbol in symbols:
                            graph_builder._add_framework_symbol_to_graph(graph, symbol)
        
        # Store framework analysis
        self._framework_analyses[repo_url] = FrameworkAnalysis(
            frameworks=detected_frameworks,
            symbols=all_framework_symbols
        )
        
        logger.info(f"Extracted {len(all_framework_symbols)} framework symbols")
        
        # Step 5: Generate embeddings
        if progress_callback:
            await progress_callback("Generating embeddings...")
        
        # Add framework symbols as additional chunks for embedding
        framework_chunks = self._create_framework_chunks(all_framework_symbols)
        combined_chunks = all_chunks + framework_chunks
        
        texts = [chunk.content for chunk in combined_chunks]
        chunk_embeddings = await self._embed_in_batches(texts, progress_callback)
        
        # Step 6: Store in vector database
        if progress_callback:
            await progress_callback("Storing in vector database...")
        
        await self.vector_store.upsert_chunks(
            repo_url=repo_url,
            chunks=combined_chunks,
            embeddings=chunk_embeddings
        )
        
        # Get unique languages
        languages = list(set(
            chunk.language for chunk in all_chunks
            if chunk.language
        ))
        
        if progress_callback:
            await progress_callback("Indexing complete!")
        
        return IndexingResult(
            total_chunks=len(combined_chunks),
            total_nodes=len(graph.get_all_nodes()),
            total_edges=len(graph.get_all_edges()),
            frameworks_detected=framework_names,
            framework_symbols=len(all_framework_symbols),
            languages=languages
        )
    
    def retrieve(
        self,
        query: str,
        repo_url: str,
        top_k: int = 10,
        enrich_context: bool = True
    ) -> RetrievalOutput:
        """
        Retrieve relevant code with enhanced multi-stage retrieval.
        
        Args:
            query: User's question
            repo_url: Repository URL to search in
            top_k: Number of results to return
            enrich_context: Whether to enrich results with additional context
            
        Returns:
            RetrievalOutput with enriched chunks
        """
        # Get graph for this repo
        graph = self._graphs.get(repo_url)
        
        # Configure retrieval
        config = RetrievalConfig(
            vector_top_k=top_k * 2,  # Get more candidates for reranking
            expand_with_graph=graph is not None,
            use_reranker=self.use_cross_encoder,
            rerank_top_k=top_k
        )
        
        # Create retriever
        adapter = QdrantSearchAdapter(self.vector_store, self.embeddings)
        retriever = MultiStageRetriever(adapter, graph, config)
        
        # Retrieve - pass repo_url in filter_dict for the adapter
        results = retriever.retrieve(query, filter_dict={'repo_url': repo_url})
        
        # Track stages
        stage_counts = {
            "vector": sum(1 for r in results if r.stage.value == "vector"),
            "graph": sum(1 for r in results if r.stage.value == "graph"),
            "rerank": sum(1 for r in results if r.stage.value == "rerank"),
        }
        
        # Enrich context if requested
        if enrich_context and graph:
            enricher = ContextEnricher(
                graph=graph,
                config=EnrichmentConfig(max_tokens=self.max_context_tokens)
            )
            
            # Convert results to ASTCodeChunk for enrichment
            ast_chunks = []
            for result in results:
                chunk = ASTCodeChunk(
                    content=result.content,
                    file_path=result.file_path,
                    language=result.metadata.get("language"),
                    start_line=result.metadata.get("start_line", 0),
                    end_line=result.metadata.get("end_line", 0),
                    chunk_index=0,
                    node_id=result.node_id,
                    symbol_name=result.metadata.get("symbol_name"),
                    symbol_type=result.metadata.get("symbol_type"),
                )
                chunk.score = result.score
                ast_chunks.append(chunk)
            
            enriched = enricher.enrich_chunks(ast_chunks, query)
            total_tokens = sum(e.token_count for e in enriched)
        else:
            # No enrichment - wrap in EnrichedChunk
            enriched = []
            total_tokens = 0
            for result in results:
                chunk = ASTCodeChunk(
                    content=result.content,
                    file_path=result.file_path,
                    language=result.metadata.get("language"),
                    start_line=result.metadata.get("start_line", 0),
                    end_line=result.metadata.get("end_line", 0),
                    chunk_index=0,
                    node_id=result.node_id,
                )
                ec = EnrichedChunk(original_chunk=chunk, relevance_score=result.score)
                enriched.append(ec)
        
        return RetrievalOutput(
            results=enriched,
            total_tokens=total_tokens,
            retrieval_stages=stage_counts
        )
    
    def get_framework_context(self, repo_url: str, symbol_type: str = None) -> str:
        """
        Get framework-specific context for a repository.
        
        Useful for answering questions about routes, roles, middleware, etc.
        
        Args:
            repo_url: Repository URL
            symbol_type: Optional filter by symbol type (e.g., "ROLE", "ROUTE")
            
        Returns:
            Formatted string of framework information
        """
        analysis = self._framework_analyses.get(repo_url)
        if not analysis:
            return ""
        
        lines = []
        
        # Add framework info
        for fw in analysis.frameworks:
            lines.append(f"Framework: {fw.name} ({fw.language})")
        
        lines.append("")
        
        # Add symbols
        symbols = analysis.symbols
        if symbol_type:
            symbols = [s for s in symbols if s.symbol_type.value == symbol_type]
        
        # Group by type
        by_type: Dict[str, List[FrameworkSymbol]] = {}
        for sym in symbols:
            type_name = sym.symbol_type.value
            if type_name not in by_type:
                by_type[type_name] = []
            by_type[type_name].append(sym)
        
        for type_name, type_symbols in by_type.items():
            lines.append(f"\n{type_name}s ({len(type_symbols)}):")
            for sym in type_symbols[:20]:  # Limit to 20 per type
                meta = sym.metadata or {}
                if sym.symbol_type.value == "ROUTE":
                    methods = meta.get("http_methods", ["ANY"])
                    url = meta.get("url_pattern", sym.name)
                    lines.append(f"  • [{', '.join(methods)}] {url}")
                elif sym.symbol_type.value == "ROLE":
                    lines.append(f"  • {sym.name}")
                else:
                    lines.append(f"  • {sym.name} ({sym.file_path}:{sym.line_start})")
        
        return "\n".join(lines)
    
    def _create_framework_chunks(
        self,
        symbols: List[FrameworkSymbol]
    ) -> List[ASTCodeChunk]:
        """Create searchable chunks from framework symbols."""
        chunks = []
        
        for symbol in symbols:
            # Create a rich text representation of the symbol
            content_parts = [
                f"# {symbol.symbol_type.value}: {symbol.name}",
                f"File: {symbol.file_path}",
            ]
            
            if symbol.metadata:
                for key, value in symbol.metadata.items():
                    if value and key not in ('file_path', 'name'):
                        content_parts.append(f"{key}: {value}")
            
            content = "\n".join(content_parts)
            
            chunk = ASTCodeChunk(
                content=content,
                file_path=symbol.file_path,
                language="text",  # Framework symbols are metadata
                start_line=symbol.line_start,
                end_line=symbol.line_end,
                chunk_index=0,
                node_id=f"FRAMEWORK:{symbol.symbol_type.value}:{symbol.file_path}:{symbol.name}",
                symbol_name=symbol.name,
                symbol_type=symbol.symbol_type.value,
            )
            chunks.append(chunk)
        
        return chunks
    
    async def _embed_in_batches(
        self,
        texts: List[str],
        progress_callback=None,
        batch_size: int = 100
    ) -> List[List[float]]:
        """Embed texts in batches."""
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            if progress_callback:
                await progress_callback(f"Embedding batch {i // batch_size + 1}/{(len(texts) - 1) // batch_size + 1}...")
            
            batch_embeddings = self.embeddings.embed_documents(batch)
            all_embeddings.extend(batch_embeddings)
        
        return all_embeddings
    
    def _detect_language(self, file_path: str) -> str:
        """Detect language from file extension."""
        ext_map = {
            '.py': 'python',
            '.js': 'javascript',
            '.ts': 'typescript',
            '.jsx': 'javascript',
            '.tsx': 'typescript',
            '.java': 'java',
            '.php': 'php',
            '.rb': 'ruby',
            '.go': 'go',
            '.rs': 'rust',
            '.c': 'c',
            '.cpp': 'cpp',
            '.h': 'c',
            '.hpp': 'cpp',
            '.cs': 'csharp',
            '.swift': 'swift',
            '.kt': 'kotlin',
            '.scala': 'scala',
            '.sql': 'sql',
            '.md': 'markdown',
            '.json': 'json',
            '.yaml': 'yaml',
            '.yml': 'yaml',
            '.xml': 'xml',
            '.html': 'html',
            '.css': 'css',
            '.sh': 'bash',
            '.txt': 'text',
        }
        ext = '.' + file_path.rsplit('.', 1)[-1].lower() if '.' in file_path else ''
        return ext_map.get(ext, 'text')


def _add_framework_symbol_to_graph(graph: CodeGraph, symbol: FrameworkSymbol):
    """Add a framework symbol to the knowledge graph."""
    from .knowledge_graph import GraphNode, NodeType
    
    # Map framework symbol types to graph node types
    type_mapping = {
        "ROUTE": NodeType.ROUTE,
        "CONTROLLER": NodeType.CLASS,
        "MIDDLEWARE": NodeType.FUNCTION,
        "MODEL": NodeType.CLASS,
        "ROLE": NodeType.VARIABLE,
        "HANDLER": NodeType.FUNCTION,
        "SERVICE": NodeType.CLASS,
        "POLICY": NodeType.CLASS,
    }
    
    node_type = type_mapping.get(symbol.symbol_type.value, NodeType.OTHER)
    node_id = f"FRAMEWORK:{symbol.symbol_type.value}:{symbol.file_path}:{symbol.name}"
    
    node = GraphNode(
        node_id=node_id,
        node_type=node_type,
        name=symbol.name,
        file_path=symbol.file_path,
        line_start=symbol.line_start,
        line_end=symbol.line_end,
        metadata=symbol.metadata
    )
    
    graph.add_node(node)


# Monkey-patch the method onto CodeGraphBuilder
CodeGraphBuilder._add_framework_symbol_to_graph = staticmethod(_add_framework_symbol_to_graph)


def create_enhanced_pipeline(
    embeddings,
    vector_store,
    use_cross_encoder: bool = True,
    max_context_tokens: int = 8000
) -> EnhancedRAGPipeline:
    """
    Factory function to create an enhanced RAG pipeline.
    
    Args:
        embeddings: Embedding model
        vector_store: Vector store instance
        use_cross_encoder: Enable cross-encoder reranking
        max_context_tokens: Token budget for context
        
    Returns:
        Configured EnhancedRAGPipeline
    """
    return EnhancedRAGPipeline(
        embeddings=embeddings,
        vector_store=vector_store,
        use_cross_encoder=use_cross_encoder,
        max_context_tokens=max_context_tokens
    )
