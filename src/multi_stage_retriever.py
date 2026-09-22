"""
Multi-Stage Retriever for enhanced RAG.

Implements a multi-stage retrieval pipeline:
1. Vector search (fast, broad recall)
1.5. Category boosting (query-intent-aware file prioritization)
2. Graph expansion (structural context)
3. Cross-encoder reranking (precision)

This hybrid approach combines the speed of vector search with
the precision of cross-encoder models and the structural
awareness of knowledge graphs. The category boosting stage
uses query intent classification to dynamically adjust scores
based on whether the user is asking about logic, UI, config, etc.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Set, Optional, Tuple, Any
from enum import Enum
import logging
from abc import ABC, abstractmethod

from .query_intent import QueryIntentClassifier, QueryIntent, INTENT_WEIGHTS

logger = logging.getLogger(__name__)


class RetrievalStage(Enum):
    """Stages in the retrieval pipeline."""
    VECTOR = "vector"
    BOOSTED = "boosted"  # After category boosting
    GRAPH = "graph"
    RERANK = "rerank"


@dataclass
class RetrievalResult:
    """Result from retrieval pipeline."""
    node_id: str
    content: str
    file_path: str
    score: float
    stage: RetrievalStage
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __hash__(self):
        return hash(self.node_id)
    
    def __eq__(self, other):
        if isinstance(other, RetrievalResult):
            return self.node_id == other.node_id
        return False


@dataclass
class RetrievalConfig:
    """Configuration for multi-stage retrieval."""
    # Vector search config
    vector_top_k: int = 20  # Initial candidates from vector search
    vector_score_threshold: float = 0.2  # Lowered from 0.5 - cosine similarity on code is typically 0.3-0.5
    
    # Category boosting config (Stage 1.5 - after vector, before graph)
    use_category_boost: bool = True  # Enable query-intent-aware file prioritization
    category_boost_weight: float = 0.5  # How much category affects score (0=none, 1=full)
    # Increased from 0.3 to 0.5 to more aggressively filter out tests (which have high
    # semantic similarity because they describe what code does)
    boosted_top_k: int = 30  # Keep top N after boosting for graph expansion
    
    # Graph expansion config
    expand_with_graph: bool = True
    max_graph_hops: int = 1
    include_callers: bool = True
    include_callees: bool = True
    max_graph_nodes: int = 30  # Max nodes after graph expansion
    
    # Reranking config
    use_reranker: bool = True
    rerank_top_k: int = 10  # Final results after reranking
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    
    # Hybrid scoring
    vector_weight: float = 0.4
    graph_weight: float = 0.2
    rerank_weight: float = 0.4


class CrossEncoderReranker:
    """
    Cross-encoder model for precise relevance scoring.
    
    Uses sentence-transformers cross-encoder models to score
    query-document pairs for reranking.
    """
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None
    
    @property
    def model(self):
        """Lazy load the cross-encoder model."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
                logger.info(f"Loaded cross-encoder model: {self.model_name}")
            except ImportError:
                logger.warning(
                    "sentence-transformers not installed. "
                    "Install with: pip install sentence-transformers"
                )
                raise
        return self._model
    
    def rerank(
        self,
        query: str,
        candidates: List[RetrievalResult],
        top_k: int = 10
    ) -> List[RetrievalResult]:
        """
        Rerank candidates using cross-encoder.
        
        Args:
            query: The search query
            candidates: List of candidate results to rerank
            top_k: Number of top results to return
            
        Returns:
            Reranked list of results
        """
        if not candidates:
            return []
        
        # Create query-document pairs
        pairs = [(query, c.content) for c in candidates]
        
        # Get cross-encoder scores
        scores = self.model.predict(pairs)
        
        # Assign scores to candidates
        scored_candidates = []
        for candidate, score in zip(candidates, scores):
            result = RetrievalResult(
                node_id=candidate.node_id,
                content=candidate.content,
                file_path=candidate.file_path,
                score=float(score),
                stage=RetrievalStage.RERANK,
                metadata=candidate.metadata
            )
            scored_candidates.append(result)
        
        # Sort by score descending
        scored_candidates.sort(key=lambda x: x.score, reverse=True)
        
        return scored_candidates[:top_k]


class VectorSearchAdapter(ABC):
    """Abstract adapter for vector search backends."""
    
    @abstractmethod
    def search(
        self,
        query: str,
        top_k: int = 20,
        filter_dict: Optional[Dict] = None
    ) -> List[RetrievalResult]:
        """Perform vector search."""
        pass
    
    @abstractmethod
    def get_chunks_by_node_ids(
        self,
        node_ids: List[str]
    ) -> List[Dict]:
        """Fetch chunks by node IDs."""
        pass


class QdrantSearchAdapter(VectorSearchAdapter):
    """Adapter for Qdrant vector search."""
    
    def __init__(self, vector_store, embeddings):
        """
        Args:
            vector_store: Qdrant vector store instance
            embeddings: Embeddings model for query encoding
        """
        self.vector_store = vector_store
        self.embeddings = embeddings
    
    def search(
        self,
        query: str,
        top_k: int = 20,
        filter_dict: Optional[Dict] = None
    ) -> List[RetrievalResult]:
        """Perform vector search using Qdrant."""
        print("\n" + "="*80)
        print("🔍 QDRANT SEARCH ADAPTER")
        print("="*80)
        print(f"   Query: {query[:50]}...")
        print(f"   Top-K: {top_k}")
        print(f"   Filter Dict: {filter_dict}")
        
        # Get query embedding
        query_embedding = self.embeddings.embed_query(query)
        
        # Extract repo_url from filter if available
        repo_url = None
        if filter_dict and 'repo_id' in filter_dict:
            # Use raw search to handle repo_id filtering
            # The vector_store.search_similar uses repo_url which then converts to repo_id
            # For simplicity, we'll just pass repo_url=None and filter ourselves
            pass
        
        # Search using VectorStore's search_similar
        # Note: VectorStore.search_similar returns list of dicts, not QueryResponse objects
        results = self.vector_store.search_similar(
            query_embedding=query_embedding,
            repo_url=filter_dict.get('repo_url') if filter_dict else None,
            top_k=top_k,
        )
        
        print(f"   Results from VectorStore: {len(results)}")
        print("="*80 + "\n")
        
        retrieval_results = []
        for hit in results:
            # Handle dict results from search_similar
            retrieval_results.append(RetrievalResult(
                node_id=hit.get('node_id', ''),
                content=hit.get('content', ''),
                file_path=hit.get('file_path', ''),
                score=hit.get('similarity', 0.0),
                stage=RetrievalStage.VECTOR,
                metadata=hit
            ))
        
        return retrieval_results
    
    def get_chunks_by_node_ids(
        self,
        node_ids: List[str]
    ) -> List[Dict]:
        """Fetch chunks by node IDs from vector store."""
        # Extract repo_url from the first search result if needed
        # For now, we'll fetch without repo filtering (node_ids are unique globally)
        return self.vector_store.get_chunks_by_node_ids(
            repo_url=None,  # Could be passed if needed
            node_ids=node_ids
        )


class MultiStageRetriever:
    """
    Multi-stage retrieval pipeline combining vector search,
    query-intent-aware category boosting, graph expansion,
    and cross-encoder reranking.
    """
    
    def __init__(
        self,
        vector_adapter: VectorSearchAdapter,
        graph: Optional['CodeGraph'] = None,
        config: Optional[RetrievalConfig] = None
    ):
        """
        Args:
            vector_adapter: Adapter for vector search
            graph: Optional code knowledge graph for expansion
            config: Retrieval configuration
        """
        self.vector_adapter = vector_adapter
        self.graph = graph
        self.config = config or RetrievalConfig()
        
        self._reranker = None
        self._intent_classifier = QueryIntentClassifier()
    
    @property
    def reranker(self) -> CrossEncoderReranker:
        """Lazy load the reranker."""
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(self.config.rerank_model)
        return self._reranker
    
    def retrieve(
        self,
        query: str,
        repo_id: Optional[str] = None,
        filter_dict: Optional[Dict] = None
    ) -> List[RetrievalResult]:
        """
        Execute multi-stage retrieval pipeline.
        
        Args:
            query: The search query
            repo_id: Optional repository ID to filter by
            filter_dict: Optional additional filters
            
        Returns:
            List of retrieval results, ranked by relevance
        """
        # Build filter
        search_filter = filter_dict or {}
        if repo_id:
            search_filter['repo_id'] = repo_id
        
        # Stage 0: Classify query intent (fast, lightweight)
        intent, confidence, intent_scores = self._intent_classifier.classify_with_confidence(query)
        logger.info(f"Stage 0: Query intent = {intent.value} (confidence: {confidence:.2f})")
        
        # Stage 1: Vector search
        logger.info(f"Stage 1: Vector search (top_k={self.config.vector_top_k})")
        vector_results = self._stage_vector_search(query, search_filter)
        logger.info(f"  Found {len(vector_results)} vector results")
        
        if not vector_results:
            return []
        
        # Stage 1.5: Apply query-intent-aware category boosting (BEFORE graph expansion)
        # This ensures relevant files survive to be expanded/reranked
        if self.config.use_category_boost:
            logger.info(f"Stage 1.5: Category boosting for intent '{intent.value}'")
            boosted_results = self._apply_category_boost(vector_results, intent)
            # Keep top N for next stages
            boosted_results = boosted_results[:self.config.boosted_top_k]
            logger.info(f"  Boosted and kept top {len(boosted_results)} results")
        else:
            boosted_results = vector_results
        
        # Stage 2: Graph expansion
        if self.config.expand_with_graph and self.graph:
            logger.info("Stage 2: Graph expansion")
            expanded_results = self._stage_graph_expansion(boosted_results)
            logger.info(f"  Expanded to {len(expanded_results)} results")
        else:
            expanded_results = boosted_results
        
        # Stage 3: Cross-encoder reranking
        if self.config.use_reranker:
            logger.info(f"Stage 3: Cross-encoder reranking (top_k={self.config.rerank_top_k})")
            try:
                final_results = self._stage_rerank(query, expanded_results)
                logger.info(f"  Final {len(final_results)} results after reranking")
            except ImportError:
                logger.warning("Reranker not available, skipping rerank stage")
                final_results = expanded_results[:self.config.rerank_top_k]
        else:
            final_results = expanded_results[:self.config.rerank_top_k]
        
        return final_results
    
    def _stage_vector_search(
        self,
        query: str,
        filter_dict: Dict
    ) -> List[RetrievalResult]:
        """Stage 1: Vector similarity search."""
        results = self.vector_adapter.search(
            query=query,
            top_k=self.config.vector_top_k,
            filter_dict=filter_dict if filter_dict else None
        )
        
        # Filter by score threshold
        return [
            r for r in results
            if r.score >= self.config.vector_score_threshold
        ]
    
    def _stage_graph_expansion(
        self,
        vector_results: List[RetrievalResult]
    ) -> List[RetrievalResult]:
        """Stage 2: Expand results using knowledge graph."""
        if not self.graph:
            return vector_results
        
        # Collect node IDs from vector results
        seed_node_ids = [r.node_id for r in vector_results if r.node_id]
        
        # Expand using graph
        expanded_node_ids = self.graph.expand_nodes_for_retrieval(
            node_ids=seed_node_ids,
            include_callers=self.config.include_callers,
            include_callees=self.config.include_callees,
            max_hops=self.config.max_graph_hops
        )
        
        # Build result set, keeping track of seen nodes
        results_by_id = {r.node_id: r for r in vector_results}
        
        # Find new node IDs that need content fetching
        new_node_ids = [nid for nid in expanded_node_ids if nid not in results_by_id]
        
        # Fetch actual chunks from vector store for graph-expanded nodes
        if new_node_ids:
            expanded_chunks = self.vector_adapter.get_chunks_by_node_ids(new_node_ids)
            
            for chunk in expanded_chunks:
                if len(results_by_id) >= self.config.max_graph_nodes:
                    break
                
                node_id = chunk.get('node_id')
                if node_id and node_id not in results_by_id:
                    results_by_id[node_id] = RetrievalResult(
                        node_id=node_id,
                        content=chunk.get('content', ''),
                        file_path=chunk.get('file_path', ''),
                        score=0.5,  # Default score for graph-expanded nodes
                        stage=RetrievalStage.GRAPH,
                        metadata={
                            'start_line': chunk.get('start_line'),
                            'end_line': chunk.get('end_line'),
                            'language': chunk.get('language'),
                            'symbol_name': chunk.get('symbol_name'),
                            'symbol_type': chunk.get('symbol_type'),
                            'file_category': chunk.get('file_category', 'other'),
                            'file_priority': chunk.get('file_priority'),
                        }
                    )
        
        # Sort by original score (vector results first)
        all_results = list(results_by_id.values())
        all_results.sort(key=lambda x: (
            0 if x.stage == RetrievalStage.VECTOR else 1,
            -x.score
        ))
        
        return all_results[:self.config.max_graph_nodes]
    
    def _stage_rerank(
        self,
        query: str,
        candidates: List[RetrievalResult]
    ) -> List[RetrievalResult]:
        """Stage 3: Rerank using cross-encoder."""
        return self.reranker.rerank(
            query=query,
            candidates=candidates,
            top_k=self.config.rerank_top_k
        )
    
    def _apply_category_boost(
        self,
        results: List[RetrievalResult],
        intent: QueryIntent
    ) -> List[RetrievalResult]:
        """
        Stage 1.5: Apply query-intent-aware category boosting.
        
        Dynamically adjusts scores based on what the user is asking about:
        - Logic questions: boost controllers, services; demote views
        - UI questions: boost views, templates; demote backend files
        - Config questions: boost config files
        
        Args:
            results: List of results from vector search
            intent: Detected query intent
            
        Returns:
            Results with adjusted scores, re-sorted
        """
        if not results:
            return results
        
        # Get weights for this intent
        weights = INTENT_WEIGHTS.get(intent, INTENT_WEIGHTS[QueryIntent.GENERAL])
        weight_factor = self.config.category_boost_weight
        
        adjusted = []
        for result in results:
            # Get file category from metadata (default to 'other')
            file_category = result.metadata.get('file_category', 'other')
            
            # Get the multiplier for this category (default to 0.5)
            category_multiplier = weights.get(file_category, 0.5)
            
            # Compute adjusted score:
            # adjusted = base_score * (1 - weight_factor) + base_score * multiplier * weight_factor
            # This blends the original score with the category-adjusted score
            original_score = result.score
            adjusted_score = original_score * (1 - weight_factor) + original_score * category_multiplier * weight_factor
            
            # Log ALL adjustments (not just non-default)
            logger.info(
                f"  [{file_category:12}] {result.file_path[:60]:60} "
                f"{original_score:.4f} × {category_multiplier:.2f} → {adjusted_score:.4f}"
            )
            
            # Create new result with adjusted score
            adjusted_result = RetrievalResult(
                node_id=result.node_id,
                content=result.content,
                file_path=result.file_path,
                score=adjusted_score,
                stage=RetrievalStage.BOOSTED,
                metadata={
                    **result.metadata,
                    'original_vector_score': original_score,
                    'category_boost_applied': True,
                    'query_intent': intent.value,
                    'category_multiplier': category_multiplier
                }
            )
            adjusted.append(adjusted_result)
        
        # Re-sort by adjusted score
        adjusted.sort(key=lambda x: -x.score)
        
        return adjusted
    
    def retrieve_with_scores(
        self,
        query: str,
        repo_id: Optional[str] = None
    ) -> List[Tuple[RetrievalResult, Dict[str, float]]]:
        """
        Retrieve with detailed scoring from each stage.
        
        Returns results along with scores from each stage
        for debugging and analysis.
        """
        # This is a more detailed version that tracks scores at each stage
        # Useful for debugging and tuning the pipeline
        
        search_filter = {'repo_id': repo_id} if repo_id else None
        
        # Stage 1
        vector_results = self._stage_vector_search(query, search_filter or {})
        vector_scores = {r.node_id: r.score for r in vector_results}
        
        # Stage 2
        if self.config.expand_with_graph and self.graph:
            expanded_results = self._stage_graph_expansion(vector_results)
        else:
            expanded_results = vector_results
        
        # Stage 3
        if self.config.use_reranker:
            try:
                final_results = self._stage_rerank(query, expanded_results)
            except ImportError:
                final_results = expanded_results[:self.config.rerank_top_k]
        else:
            final_results = expanded_results[:self.config.rerank_top_k]
        
        # Build detailed output
        output = []
        for result in final_results:
            scores = {
                'vector': vector_scores.get(result.node_id, 0.0),
                'graph': 1.0 if result.stage == RetrievalStage.GRAPH else 0.0,
                'rerank': result.score if result.stage == RetrievalStage.RERANK else 0.0,
                'final': result.score
            }
            output.append((result, scores))
        
        return output


def create_retriever(
    vector_store,
    embeddings,
    graph: Optional['CodeGraph'] = None,
    **config_kwargs
) -> MultiStageRetriever:
    """
    Factory function to create a multi-stage retriever.
    
    Args:
        vector_store: Qdrant vector store instance
        embeddings: Embeddings model
        graph: Optional code knowledge graph
        **config_kwargs: Additional config options
        
    Returns:
        Configured MultiStageRetriever instance
    """
    adapter = QdrantSearchAdapter(vector_store, embeddings)
    config = RetrievalConfig(**config_kwargs)
    return MultiStageRetriever(adapter, graph, config)
