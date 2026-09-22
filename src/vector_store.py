"""
Vector store implementation using Qdrant Cloud.

Handles storing and retrieving code chunk embeddings with metadata.
"""

import hashlib
import json
import os
from typing import Optional
from datetime import datetime

from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
from dotenv import load_dotenv

from .chunker import CodeChunk

load_dotenv()

# Embedding dimensions for text-embedding-3-small
EMBEDDING_DIMENSIONS = 1536

# Collection names
CHUNKS_COLLECTION = "code_chunks"
REPOS_COLLECTION = "repositories"
REPO_MAPS_COLLECTION = "repo_maps"


def get_qdrant_client() -> QdrantClient:
    """Get a Qdrant client instance."""
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    
    if not qdrant_url:
        raise ValueError(
            "QDRANT_URL environment variable required. "
            "Example: https://your-cluster.qdrant.io"
        )
    
    return QdrantClient(
        url=qdrant_url,
        api_key=qdrant_api_key,
        timeout=60
    )


def init_database():
    """Initialize the Qdrant collections."""
    client = get_qdrant_client()
    
    try:
        # Create code_chunks collection
        collections = [c.name for c in client.get_collections().collections]
        
        if CHUNKS_COLLECTION not in collections:
            client.create_collection(
                collection_name=CHUNKS_COLLECTION,
                vectors_config=VectorParams(
                    size=EMBEDDING_DIMENSIONS,
                    distance=Distance.COSINE
                )
            )
            # Create payload index for repo_id filtering
            client.create_payload_index(
                collection_name=CHUNKS_COLLECTION,
                field_name="repo_id",
                field_schema=models.PayloadSchemaType.KEYWORD
            )
            client.create_payload_index(
                collection_name=CHUNKS_COLLECTION,
                field_name="file_path",
                field_schema=models.PayloadSchemaType.KEYWORD
            )
            # Create payload index for node_id (knowledge graph integration)
            client.create_payload_index(
                collection_name=CHUNKS_COLLECTION,
                field_name="node_id",
                field_schema=models.PayloadSchemaType.KEYWORD
            )
            print(f"Created collection: {CHUNKS_COLLECTION}")
        
        if REPOS_COLLECTION not in collections:
            # Repos collection doesn't need vectors, just metadata
            client.create_collection(
                collection_name=REPOS_COLLECTION,
                vectors_config=VectorParams(
                    size=1,  # Minimal vector size for metadata-only collection
                    distance=Distance.COSINE
                )
            )
            client.create_payload_index(
                collection_name=REPOS_COLLECTION,
                field_name="repo_id",
                field_schema=models.PayloadSchemaType.KEYWORD
            )
            print(f"Created collection: {REPOS_COLLECTION}")
        
        if REPO_MAPS_COLLECTION not in collections:
            client.create_collection(
                collection_name=REPO_MAPS_COLLECTION,
                vectors_config=VectorParams(
                    size=1,  # Minimal vector size for metadata-only collection
                    distance=Distance.COSINE
                )
            )
            client.create_payload_index(
                collection_name=REPO_MAPS_COLLECTION,
                field_name="repo_id",
                field_schema=models.PayloadSchemaType.KEYWORD
            )
            print(f"Created collection: {REPO_MAPS_COLLECTION}")
        
        print("Database initialized successfully")
        
    finally:
        client.close()


def generate_chunk_hash(repo_id: str, chunk: CodeChunk) -> str:
    """Generate a unique hash for a chunk to enable upsert."""
    content = f"{repo_id}:{chunk.file_path}:{chunk.start_line}:{chunk.end_line}:{chunk.content}"
    return hashlib.sha256(content.encode()).hexdigest()


def generate_repo_id(repo_url: str) -> str:
    """Generate a consistent repo ID from URL."""
    # Normalize the URL
    normalized = repo_url.lower().rstrip("/")
    if normalized.endswith(".git"):
        normalized = normalized[:-4]
    
    return hashlib.sha256(normalized.encode()).hexdigest()[:16]


def _hash_to_int(hash_str: str) -> int:
    """Convert a hex hash string to a positive integer for Qdrant point ID."""
    # Use first 16 chars of hash to create a unique integer
    return int(hash_str[:16], 16)


class VectorStore:
    """Vector store for code chunks using Qdrant Cloud."""
    
    def __init__(self):
        """Initialize the vector store."""
        self.client = None
    
    def _get_client(self) -> QdrantClient:
        """Get or create a Qdrant client."""
        if self.client is None:
            self.client = get_qdrant_client()
        return self.client
    
    def close(self):
        """Close the Qdrant client."""
        if self.client:
            self.client.close()
            self.client = None
    
    async def upsert_chunks(
        self,
        repo_url: str,
        chunks: list[CodeChunk],
        embeddings: list[list[float]],
        project_description: str = None,
        progress_callback=None
    ) -> int:
        """
        Insert or update code chunks with embeddings.
        
        Args:
            repo_url: Repository URL for identification
            chunks: List of CodeChunk objects
            embeddings: List of embedding vectors
            project_description: Optional project description
            progress_callback: Optional async callback for progress
        
        Returns:
            Number of chunks inserted/updated
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")
        
        repo_id = generate_repo_id(repo_url)
        client = self._get_client()
        
        # Delete existing chunks for this repo (full reindex)
        client.delete(
            collection_name=CHUNKS_COLLECTION,
            points_selector=models.FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="repo_id",
                            match=MatchValue(value=repo_id)
                        )
                    ]
                )
            )
        )
        
        # Prepare points for batch upsert
        points = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            chunk_hash = generate_chunk_hash(repo_id, chunk)
            point_id = _hash_to_int(chunk_hash)
            
            # Build payload with optional node_id for graph integration
            payload = {
                "repo_id": repo_id,
                "chunk_hash": chunk_hash,
                "file_path": chunk.file_path,
                "language": chunk.language,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content
            }
            
            # Add node_id if chunk has it (from ASTCodeChunk)
            if hasattr(chunk, 'node_id') and chunk.node_id:
                payload["node_id"] = chunk.node_id
            
            # Add symbol info if available
            if hasattr(chunk, 'symbol_name') and chunk.symbol_name:
                payload["symbol_name"] = chunk.symbol_name
            if hasattr(chunk, 'symbol_type') and chunk.symbol_type:
                payload["symbol_type"] = chunk.symbol_type
            if hasattr(chunk, 'parent_symbol') and chunk.parent_symbol:
                payload["parent_symbol"] = chunk.parent_symbol
            
            # Add file classification for retrieval boosting
            if hasattr(chunk, 'file_category') and chunk.file_category:
                payload["file_category"] = chunk.file_category
            if hasattr(chunk, 'file_priority') and chunk.file_priority is not None:
                payload["file_priority"] = chunk.file_priority
            
            points.append(PointStruct(
                id=point_id,
                vector=embedding,
                payload=payload
            ))
        
        # Batch upsert in groups of 100
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            client.upsert(
                collection_name=CHUNKS_COLLECTION,
                points=batch
            )
        
        # Update or insert repo metadata
        repo_point_id = _hash_to_int(repo_id + "repo")
        client.upsert(
            collection_name=REPOS_COLLECTION,
            points=[PointStruct(
                id=repo_point_id,
                vector=[0.0],  # Dummy vector for metadata-only
                payload={
                    "repo_id": repo_id,
                    "repo_url": repo_url,
                    "project_description": project_description,
                    "total_chunks": len(chunks),
                    "indexed_at": datetime.utcnow().isoformat()
                }
            )]
        )
        
        if progress_callback:
            await progress_callback(f"Stored {len(chunks)} chunks in database")
        
        return len(chunks)
    
    def search_similar(
        self,
        query_embedding: list[float],
        repo_url: Optional[str] = None,
        top_k: int = 5,
        similarity_threshold: float = 0.2
    ) -> list[dict]:
        """
        Search for similar code chunks using cosine similarity.
        
        Args:
            query_embedding: Query vector
            repo_url: Optional repo URL to filter results
            top_k: Number of results to return
            similarity_threshold: Minimum similarity score (0-1)
        
        Returns:
            List of chunk dictionaries with similarity scores
        """
        client = self._get_client()
        
        print("\n" + "="*80)
        print("🔍 VECTOR STORE SEARCH")
        print("="*80)
        print(f"   Collection: {CHUNKS_COLLECTION}")
        print(f"   Top-K: {top_k}")
        print(f"   Similarity threshold: {similarity_threshold}")
        
        query_filter = None
        if repo_url:
            repo_id = generate_repo_id(repo_url)
            print(f"   Repo URL: {repo_url}")
            print(f"   Repo ID (hash): {repo_id}")
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="repo_id",
                        match=MatchValue(value=repo_id)
                    )
                ]
            )
            
            # Debug: count points in collection with this repo_id
            try:
                count_result = client.count(
                    collection_name=CHUNKS_COLLECTION,
                    count_filter=query_filter
                )
                print(f"   Chunks in collection for this repo: {count_result.count}")
            except Exception as e:
                print(f"   Could not count chunks: {e}")
        else:
            print("   No repo filter (searching all)")
        
        results = client.query_points(
            collection_name=CHUNKS_COLLECTION,
            query=query_embedding,
            query_filter=query_filter,
            limit=top_k,
            score_threshold=similarity_threshold
        )
        
        print(f"   Results found: {len(results.points)}")
        if results.points:
            for i, hit in enumerate(results.points[:3], 1):
                print(f"      {i}. [{hit.score:.4f}] {hit.payload.get('file_path', 'unknown')}")
        print("="*80 + "\n")
        
        results = client.query_points(
            collection_name=CHUNKS_COLLECTION,
            query=query_embedding,
            query_filter=query_filter,
            limit=top_k,
            score_threshold=similarity_threshold
        )
        
        return [
            {
                "node_id": hit.payload.get("node_id"),
                "file_path": hit.payload["file_path"],
                "language": hit.payload.get("language"),
                "start_line": hit.payload.get("start_line"),
                "end_line": hit.payload.get("end_line"),
                "content": hit.payload["content"],
                "similarity": hit.score,
                "symbol_name": hit.payload.get("symbol_name"),
                "symbol_type": hit.payload.get("symbol_type"),
                "file_category": hit.payload.get("file_category", "other"),  # Include for boosting
                "file_priority": hit.payload.get("file_priority"),
            }
            for hit in results.points
        ]
    
    def search_similar_in_files(
        self,
        query_embedding: list[float],
        repo_url: str,
        file_paths: list[str],
        top_k: int = 10,
        similarity_threshold: float = 0.2
    ) -> list[dict]:
        """
        Search for similar code chunks within specific files only.
        
        Used by Stage 2 of two-stage RAG to search within files
        identified by the repo map planning stage.
        
        Args:
            query_embedding: Query vector
            repo_url: Repository URL
            file_paths: List of file paths to search within
            top_k: Number of results to return
            similarity_threshold: Minimum similarity score (0-1)
        
        Returns:
            List of chunk dictionaries with similarity scores
        """
        if not file_paths:
            return []
        
        repo_id = generate_repo_id(repo_url)
        client = self._get_client()
        
        # Build filter for repo_id AND file_paths
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="repo_id",
                    match=MatchValue(value=repo_id)
                ),
                FieldCondition(
                    key="file_path",
                    match=models.MatchAny(any=file_paths)
                )
            ]
        )
        
        results = client.query_points(
            collection_name=CHUNKS_COLLECTION,
            query=query_embedding,
            query_filter=query_filter,
            limit=top_k,
            score_threshold=similarity_threshold
        )
        
        return [
            {
                "node_id": hit.payload.get("node_id"),
                "file_path": hit.payload["file_path"],
                "language": hit.payload.get("language"),
                "start_line": hit.payload.get("start_line"),
                "end_line": hit.payload.get("end_line"),
                "content": hit.payload["content"],
                "similarity": hit.score,
                "symbol_name": hit.payload.get("symbol_name"),
                "symbol_type": hit.payload.get("symbol_type"),
                "file_category": hit.payload.get("file_category", "other"),  # Include for boosting
                "file_priority": hit.payload.get("file_priority"),
            }
            for hit in results.points
        ]
    
    def get_chunks_by_node_ids(
        self,
        repo_url: Optional[str],
        node_ids: list[str]
    ) -> list[dict]:
        """
        Get chunks by their knowledge graph node IDs.
        
        Used by multi-stage retrieval to fetch chunks identified
        through graph traversal.
        
        Args:
            repo_url: Repository URL (optional, used for filtering)
            node_ids: List of node IDs to fetch
        
        Returns:
            List of chunk dictionaries
        """
        if not node_ids:
            return []
        
        client = self._get_client()
        
        # Build filter conditions
        must_conditions = [
            FieldCondition(
                key="node_id",
                match=models.MatchAny(any=node_ids)
            )
        ]
        
        # Add repo_id filter only if repo_url is provided
        if repo_url:
            repo_id = generate_repo_id(repo_url)
            must_conditions.append(
                FieldCondition(
                    key="repo_id",
                    match=MatchValue(value=repo_id)
                )
            )
            
        query_filter = Filter(must=must_conditions)
        
        # Use scroll to fetch all matching points (no vector query)
        results, _ = client.scroll(
            collection_name=CHUNKS_COLLECTION,
            scroll_filter=query_filter,
            limit=len(node_ids),
            with_payload=True,
            with_vectors=False
        )
        
        return [
            {
                "node_id": point.payload.get("node_id"),
                "file_path": point.payload["file_path"],
                "language": point.payload.get("language"),
                "start_line": point.payload.get("start_line"),
                "end_line": point.payload.get("end_line"),
                "content": point.payload["content"],
                "symbol_name": point.payload.get("symbol_name"),
                "symbol_type": point.payload.get("symbol_type"),
                "parent_symbol": point.payload.get("parent_symbol"),
                "file_category": point.payload.get("file_category", "other"),
                "file_priority": point.payload.get("file_priority"),
            }
            for point in results
        ]
    
    def store_repo_map(
        self,
        repo_url: str,
        map_json: str,
        map_text: str,
        total_files: int,
        total_symbols: int,
        languages: list[str]
    ) -> None:
        """
        Store a repo map in the database.
        
        Args:
            repo_url: Repository URL
            map_json: JSON serialization of the repo map
            map_text: Pre-formatted LLM-friendly text
            total_files: Number of files in the map
            total_symbols: Number of symbols extracted
            languages: List of programming languages
        """
        repo_id = generate_repo_id(repo_url)
        client = self._get_client()
        
        point_id = _hash_to_int(repo_id + "map")
        client.upsert(
            collection_name=REPO_MAPS_COLLECTION,
            points=[PointStruct(
                id=point_id,
                vector=[0.0],  # Dummy vector for metadata-only
                payload={
                    "repo_id": repo_id,
                    "map_json": map_json,
                    "map_text": map_text,
                    "total_files": total_files,
                    "total_symbols": total_symbols,
                    "languages": languages,
                    "created_at": datetime.utcnow().isoformat()
                }
            )]
        )
    
    def get_repo_map(
        self,
        repo_url: str
    ) -> Optional[dict]:
        """
        Retrieve a repo map from the database.
        
        Args:
            repo_url: Repository URL
            
        Returns:
            Dict with map_json, map_text, and metadata, or None if not found
        """
        repo_id = generate_repo_id(repo_url)
        client = self._get_client()
        
        results = client.scroll(
            collection_name=REPO_MAPS_COLLECTION,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="repo_id",
                        match=MatchValue(value=repo_id)
                    )
                ]
            ),
            limit=1
        )
        
        points, _ = results
        if points:
            payload = points[0].payload
            return {
                "map_json": payload.get("map_json"),
                "map_text": payload.get("map_text"),
                "total_files": payload.get("total_files"),
                "total_symbols": payload.get("total_symbols"),
                "languages": payload.get("languages"),
                "created_at": payload.get("created_at")
            }
        return None
    
    def get_repo_stats(self, repo_url: str) -> Optional[dict]:
        """Get statistics for an indexed repository."""
        repo_id = generate_repo_id(repo_url)
        client = self._get_client()
        
        results = client.scroll(
            collection_name=REPOS_COLLECTION,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="repo_id",
                        match=MatchValue(value=repo_id)
                    )
                ]
            ),
            limit=1
        )
        
        points, _ = results
        if points:
            return dict(points[0].payload)
        return None
    
    def delete_repo(self, repo_url: str) -> int:
        """Delete all chunks for a repository."""
        repo_id = generate_repo_id(repo_url)
        client = self._get_client()
        
        # Count chunks before deletion
        count_result = client.count(
            collection_name=CHUNKS_COLLECTION,
            count_filter=Filter(
                must=[
                    FieldCondition(
                        key="repo_id",
                        match=MatchValue(value=repo_id)
                    )
                ]
            )
        )
        deleted_count = count_result.count
        
        # Delete chunks
        client.delete(
            collection_name=CHUNKS_COLLECTION,
            points_selector=models.FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="repo_id",
                            match=MatchValue(value=repo_id)
                        )
                    ]
                )
            )
        )
        
        # Delete repo map
        client.delete(
            collection_name=REPO_MAPS_COLLECTION,
            points_selector=models.FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="repo_id",
                            match=MatchValue(value=repo_id)
                        )
                    ]
                )
            )
        )
        
        # Delete repo metadata
        client.delete(
            collection_name=REPOS_COLLECTION,
            points_selector=models.FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="repo_id",
                            match=MatchValue(value=repo_id)
                        )
                    ]
                )
            )
        )
        
        return deleted_count
    
    def list_repos(self) -> list[dict]:
        """List all indexed repositories."""
        client = self._get_client()
        
        results = client.scroll(
            collection_name=REPOS_COLLECTION,
            limit=100,
            with_payload=True
        )
        
        points, _ = results
        repos = []
        for point in points:
            payload = point.payload
            repos.append({
                "repo_url": payload.get("repo_url"),
                "total_chunks": payload.get("total_chunks"),
                "indexed_at": payload.get("indexed_at")
            })
        
        # Sort by indexed_at descending
        repos.sort(key=lambda x: x.get("indexed_at", ""), reverse=True)
        return repos


# Module-level instance for convenience
_vector_store: Optional[VectorStore] = None


def get_vector_store() -> VectorStore:
    """Get the singleton vector store instance."""
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store
