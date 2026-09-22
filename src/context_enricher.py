"""
Context Enricher for RAG retrieval.

Enriches retrieved code chunks with additional context from the knowledge graph:
- Parent class/module headers
- Import statements
- Related symbols (callers, callees)
- Framework-specific context

Uses a token budget to ensure enriched context fits LLM constraints.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Set, Optional, Tuple
from enum import Enum
import tiktoken

from .ast_chunker import ASTCodeChunk
from .knowledge_graph import CodeGraph, NodeType, EdgeType


class EnrichmentType(Enum):
    """Types of context enrichment."""
    PARENT_CLASS = "parent_class"
    IMPORTS = "imports"
    CALLERS = "callers"
    CALLEES = "callees"
    RELATED_METHODS = "related_methods"
    FILE_HEADER = "file_header"
    FRAMEWORK_CONTEXT = "framework_context"


@dataclass
class EnrichedChunk:
    """A code chunk with enriched context."""
    original_chunk: ASTCodeChunk
    enrichments: Dict[EnrichmentType, str] = field(default_factory=dict)
    token_count: int = 0
    relevance_score: float = 0.0
    
    @property
    def content(self) -> str:
        """Get the original content."""
        return self.original_chunk.content
    
    @property
    def node_id(self) -> Optional[str]:
        """Get the node ID for graph lookups."""
        return self.original_chunk.node_id
    
    def get_full_context(self) -> str:
        """Get full enriched content."""
        parts = []
        
        # Add file header first
        if EnrichmentType.FILE_HEADER in self.enrichments:
            parts.append(f"// File context:\n{self.enrichments[EnrichmentType.FILE_HEADER]}")
        
        # Add imports
        if EnrichmentType.IMPORTS in self.enrichments:
            parts.append(f"// Imports:\n{self.enrichments[EnrichmentType.IMPORTS]}")
        
        # Add parent class context
        if EnrichmentType.PARENT_CLASS in self.enrichments:
            parts.append(f"// Parent class:\n{self.enrichments[EnrichmentType.PARENT_CLASS]}")
        
        # Add the main content
        parts.append(f"// Main code:\n{self.original_chunk.content}")
        
        # Add callers context
        if EnrichmentType.CALLERS in self.enrichments:
            parts.append(f"// Called by:\n{self.enrichments[EnrichmentType.CALLERS]}")
        
        # Add callees context
        if EnrichmentType.CALLEES in self.enrichments:
            parts.append(f"// Calls:\n{self.enrichments[EnrichmentType.CALLEES]}")
        
        # Add framework context
        if EnrichmentType.FRAMEWORK_CONTEXT in self.enrichments:
            parts.append(f"// Framework info:\n{self.enrichments[EnrichmentType.FRAMEWORK_CONTEXT]}")
        
        return "\n\n".join(parts)


@dataclass
class EnrichmentConfig:
    """Configuration for context enrichment."""
    max_tokens: int = 8000  # Total token budget
    tokens_per_chunk: int = 2000  # Max tokens per enriched chunk
    include_imports: bool = True
    include_parent_class: bool = True
    include_callers: bool = True
    include_callees: bool = True
    max_callers: int = 3
    max_callees: int = 5
    include_file_header: bool = True
    file_header_lines: int = 30  # First N lines of file


class ContextEnricher:
    """
    Enriches retrieved code chunks with additional context.
    
    Uses the knowledge graph to find related symbols and adds
    contextual information while staying within token budget.
    """
    
    def __init__(
        self,
        graph: CodeGraph,
        config: Optional[EnrichmentConfig] = None,
        tokenizer_model: str = "cl100k_base"  # GPT-4 tokenizer
    ):
        self.graph = graph
        self.config = config or EnrichmentConfig()
        self.tokenizer = tiktoken.get_encoding(tokenizer_model)
        
        # Cache for file contents (to extract headers, imports)
        self._file_cache: Dict[str, str] = {}
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.tokenizer.encode(text))
    
    def set_file_content(self, file_path: str, content: str):
        """Cache file content for enrichment."""
        self._file_cache[file_path] = content
    
    def enrich_chunks(
        self,
        chunks: List[ASTCodeChunk],
        query: str = "",
        file_contents: Optional[Dict[str, str]] = None
    ) -> List[EnrichedChunk]:
        """
        Enrich a list of chunks with additional context.
        
        Args:
            chunks: List of code chunks to enrich
            query: The user's query (for relevance-based prioritization)
            file_contents: Optional dict of file_path -> content
            
        Returns:
            List of enriched chunks within token budget
        """
        if file_contents:
            self._file_cache.update(file_contents)
        
        enriched = []
        total_tokens = 0
        
        for chunk in chunks:
            if total_tokens >= self.config.max_tokens:
                break
            
            enriched_chunk = self._enrich_single_chunk(chunk)
            enriched_chunk.token_count = self.count_tokens(enriched_chunk.get_full_context())
            
            # Check if adding this chunk would exceed budget
            if total_tokens + enriched_chunk.token_count > self.config.max_tokens:
                # Try to fit a trimmed version
                trimmed = self._trim_enrichments(enriched_chunk, self.config.max_tokens - total_tokens)
                if trimmed:
                    enriched.append(trimmed)
                    total_tokens += trimmed.token_count
                break
            
            enriched.append(enriched_chunk)
            total_tokens += enriched_chunk.token_count
        
        return enriched
    
    def _enrich_single_chunk(self, chunk: ASTCodeChunk) -> EnrichedChunk:
        """Enrich a single chunk with context."""
        enriched = EnrichedChunk(
            original_chunk=chunk,
            relevance_score=getattr(chunk, 'score', 0.0)
        )
        
        file_path = chunk.file_path
        file_content = self._file_cache.get(file_path, "")
        
        # Add file header
        if self.config.include_file_header and file_content:
            header = self._extract_file_header(file_content)
            if header:
                enriched.enrichments[EnrichmentType.FILE_HEADER] = header
        
        # Add imports
        if self.config.include_imports and file_content:
            imports = self._extract_imports(file_content, chunk.language)
            if imports:
                enriched.enrichments[EnrichmentType.IMPORTS] = imports
        
        # Add parent class context
        if self.config.include_parent_class and chunk.node_id:
            parent_context = self._get_parent_class_context(chunk)
            if parent_context:
                enriched.enrichments[EnrichmentType.PARENT_CLASS] = parent_context
        
        # Add callers
        if self.config.include_callers and chunk.node_id:
            callers = self._get_callers_context(chunk)
            if callers:
                enriched.enrichments[EnrichmentType.CALLERS] = callers
        
        # Add callees
        if self.config.include_callees and chunk.node_id:
            callees = self._get_callees_context(chunk)
            if callees:
                enriched.enrichments[EnrichmentType.CALLEES] = callees
        
        return enriched
    
    def _extract_file_header(self, content: str) -> str:
        """Extract the header of a file (first N lines)."""
        lines = content.split('\n')[:self.config.file_header_lines]
        return '\n'.join(lines)
    
    def _extract_imports(self, content: str, language: Optional[str]) -> str:
        """Extract import statements from file content."""
        import re
        
        patterns = {
            'python': r'^(?:from|import)\s+.+$',
            'javascript': r'^(?:import|const|let|var)\s+.+(?:from|require)\s*\(.+\)',
            'typescript': r'^(?:import|const|let|var)\s+.+(?:from|require)\s*\(.+\)',
            'java': r'^import\s+.+;$',
            'php': r'^(?:use|require|include|require_once|include_once)\s+.+;?$',
            'ruby': r'^require\s+.+$',
            'go': r'^import\s+(?:\([\s\S]*?\)|".+")$',
            'rust': r'^use\s+.+;$',
            'csharp': r'^using\s+.+;$',
        }
        
        pattern = patterns.get(language, patterns['python'])
        
        imports = []
        for line in content.split('\n')[:100]:  # Check first 100 lines
            if re.match(pattern, line.strip(), re.MULTILINE):
                imports.append(line.strip())
        
        return '\n'.join(imports) if imports else ""
    
    def _get_parent_class_context(self, chunk: ASTCodeChunk) -> str:
        """Get parent class header for a method chunk."""
        if not chunk.node_id or not chunk.parent_symbol:
            return ""
        
        # Look for the parent class node in the graph
        parent_node_id = f"CLASS:{chunk.file_path}:{chunk.parent_symbol}"
        parent_node = self.graph.get_node(parent_node_id)
        
        if not parent_node:
            # Try to find it by searching for class nodes in the same file
            file_nodes = [
                n for n in self.graph.get_all_nodes()
                if n.file_path == chunk.file_path and n.node_type == NodeType.CLASS
            ]
            if file_nodes:
                parent_node = file_nodes[0]
        
        if parent_node:
            # Return class signature (first few lines)
            metadata = parent_node.metadata or {}
            return metadata.get('signature', f"class {parent_node.name}")
        
        return ""
    
    def _get_callers_context(self, chunk: ASTCodeChunk) -> str:
        """Get context about what calls this symbol."""
        if not chunk.node_id:
            return ""
        
        callers = self.graph.get_callers(chunk.node_id)[:self.config.max_callers]
        
        if not callers:
            return ""
        
        context_parts = []
        for caller in callers:
            node = self.graph.get_node(caller)
            if node:
                context_parts.append(f"- {node.name} ({node.file_path})")
        
        return '\n'.join(context_parts) if context_parts else ""
    
    def _get_callees_context(self, chunk: ASTCodeChunk) -> str:
        """Get context about what this symbol calls."""
        if not chunk.node_id:
            return ""
        
        callees = self.graph.get_callees(chunk.node_id)[:self.config.max_callees]
        
        if not callees:
            return ""
        
        context_parts = []
        for callee in callees:
            node = self.graph.get_node(callee)
            if node:
                context_parts.append(f"- {node.name} ({node.file_path})")
        
        return '\n'.join(context_parts) if context_parts else ""
    
    def _trim_enrichments(
        self,
        chunk: EnrichedChunk,
        max_tokens: int
    ) -> Optional[EnrichedChunk]:
        """Trim enrichments to fit within token budget."""
        if max_tokens <= 0:
            return None
        
        # Start with just the original content
        base_tokens = self.count_tokens(chunk.content)
        if base_tokens > max_tokens:
            return None  # Can't fit even the base chunk
        
        # Priority order for enrichments
        priority_order = [
            EnrichmentType.PARENT_CLASS,
            EnrichmentType.IMPORTS,
            EnrichmentType.FILE_HEADER,
            EnrichmentType.CALLEES,
            EnrichmentType.CALLERS,
            EnrichmentType.FRAMEWORK_CONTEXT,
        ]
        
        trimmed = EnrichedChunk(
            original_chunk=chunk.original_chunk,
            relevance_score=chunk.relevance_score
        )
        
        remaining_tokens = max_tokens - base_tokens
        
        for enrichment_type in priority_order:
            if enrichment_type in chunk.enrichments:
                enrichment_text = chunk.enrichments[enrichment_type]
                enrichment_tokens = self.count_tokens(enrichment_text)
                
                if enrichment_tokens <= remaining_tokens:
                    trimmed.enrichments[enrichment_type] = enrichment_text
                    remaining_tokens -= enrichment_tokens
        
        trimmed.token_count = self.count_tokens(trimmed.get_full_context())
        return trimmed
    
    def get_expanded_context(
        self,
        node_ids: List[str],
        max_tokens: int = 4000
    ) -> List[Tuple[str, str]]:
        """
        Get expanded context for a list of node IDs.
        
        Uses the graph to find related nodes and returns their content.
        
        Args:
            node_ids: List of node IDs to expand
            max_tokens: Maximum tokens for all expanded context
            
        Returns:
            List of (node_id, content) tuples
        """
        expanded = self.graph.expand_nodes_for_retrieval(
            node_ids,
            include_callers=True,
            include_callees=True,
            max_hops=1
        )
        
        results = []
        total_tokens = 0
        
        for node_id in expanded:
            node = self.graph.get_node(node_id)
            if not node:
                continue
            
            # Get content from metadata
            content = node.metadata.get('content', '') if node.metadata else ''
            if not content:
                content = f"// {node.node_type.value}: {node.name}"
            
            tokens = self.count_tokens(content)
            if total_tokens + tokens > max_tokens:
                break
            
            results.append((node_id, content))
            total_tokens += tokens
        
        return results


def create_enricher(
    graph: CodeGraph,
    max_tokens: int = 8000,
    **config_kwargs
) -> ContextEnricher:
    """Factory function to create a context enricher."""
    config = EnrichmentConfig(max_tokens=max_tokens, **config_kwargs)
    return ContextEnricher(graph, config)
