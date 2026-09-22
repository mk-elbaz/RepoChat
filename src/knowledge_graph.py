"""
Knowledge Graph Module - Code relationship graph using NetworkX.

Builds and manages a graph of code relationships:
- Nodes: FILES, CLASSES, FUNCTIONS, METHODS, MODULES
- Edges: IMPORTS, CALLS, BELONGS_TO, EXTENDS, IMPLEMENTS

Used for graph-based retrieval expansion and context enrichment.
"""

import json
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, Any
from enum import Enum

import networkx as nx

from .ast_parser import FileSymbols, Symbol, SymbolType
from .repo_map import RepoMap, FileNode

logger = logging.getLogger(__name__)


class NodeType(Enum):
    """Types of nodes in the knowledge graph."""
    FILE = "file"
    CLASS = "class"
    FUNCTION = "function"
    METHOD = "method"
    MODULE = "module"
    INTERFACE = "interface"
    # Framework-specific (to be extended)
    ROUTE = "route"
    CONTROLLER = "controller"
    MODEL = "model"
    MIDDLEWARE = "middleware"
    SERVICE = "service"


class EdgeType(Enum):
    """Types of edges in the knowledge graph."""
    # Structural relationships
    DEFINED_IN = "defined_in"       # Symbol -> File
    BELONGS_TO = "belongs_to"       # Method -> Class
    CONTAINS = "contains"           # Class -> Method (reverse of BELONGS_TO)
    
    # Dependency relationships
    IMPORTS = "imports"             # File -> File
    IMPORTED_BY = "imported_by"     # File -> File (reverse)
    USES = "uses"                   # Function -> Class/Function
    CALLS = "calls"                 # Function -> Function
    CALLED_BY = "called_by"         # Function -> Function (reverse)
    
    # Inheritance relationships
    EXTENDS = "extends"             # Class -> Class
    IMPLEMENTS = "implements"       # Class -> Interface
    EXTENDED_BY = "extended_by"     # Class -> Class (reverse)
    
    # Framework relationships
    HANDLES = "handles"             # Route -> Controller
    ROUTES_TO = "routes_to"         # Controller -> Route (reverse)


@dataclass
class GraphNode:
    """Represents a node in the knowledge graph."""
    node_id: str
    node_type: NodeType
    name: str
    file_path: str
    line_start: int = 0
    line_end: int = 0
    signature: str = ""
    docstring: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Scoring for retrieval prioritization
    centrality_score: float = 0.0
    
    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type.value,
            "name": self.name,
            "file_path": self.file_path,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "signature": self.signature,
            "docstring": self.docstring,
            "centrality_score": self.centrality_score,
            "metadata": self.metadata,
        }
    
    @staticmethod
    def from_dict(data: dict) -> "GraphNode":
        return GraphNode(
            node_id=data["node_id"],
            node_type=NodeType(data["node_type"]),
            name=data["name"],
            file_path=data["file_path"],
            line_start=data.get("line_start", 0),
            line_end=data.get("line_end", 0),
            signature=data.get("signature", ""),
            docstring=data.get("docstring", ""),
            centrality_score=data.get("centrality_score", 0.0),
            metadata=data.get("metadata", {}),
        )


@dataclass 
class GraphEdge:
    """Represents an edge in the knowledge graph."""
    source: str
    target: str
    edge_type: EdgeType
    weight: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "target": self.target,
            "edge_type": self.edge_type.value,
            "weight": self.weight,
            "metadata": self.metadata,
        }
    
    @staticmethod
    def from_dict(data: dict) -> "GraphEdge":
        return GraphEdge(
            source=data["source"],
            target=data["target"],
            edge_type=EdgeType(data["edge_type"]),
            weight=data.get("weight", 1.0),
            metadata=data.get("metadata", {}),
        )


class CodeGraph:
    """
    Knowledge graph for code relationships.
    
    Wraps NetworkX DiGraph with code-specific node/edge types
    and provides methods for graph-based retrieval.
    """
    
    def __init__(self):
        self.graph = nx.DiGraph()
        self._nodes: Dict[str, GraphNode] = {}
        self._file_to_nodes: Dict[str, Set[str]] = {}  # file_path -> node_ids
    
    # ==================== Node Operations ====================
    
    def add_node(self, node: GraphNode) -> None:
        """Add a node to the graph."""
        self.graph.add_node(node.node_id, **node.to_dict())
        self._nodes[node.node_id] = node
        
        # Track file -> nodes mapping
        if node.file_path not in self._file_to_nodes:
            self._file_to_nodes[node.file_path] = set()
        self._file_to_nodes[node.file_path].add(node.node_id)
    
    def get_node(self, node_id: str) -> Optional[GraphNode]:
        """Get a node by ID."""
        return self._nodes.get(node_id)
    
    def get_nodes_by_file(self, file_path: str) -> List[GraphNode]:
        """Get all nodes defined in a file."""
        node_ids = self._file_to_nodes.get(file_path, set())
        return [self._nodes[nid] for nid in node_ids if nid in self._nodes]
    
    def get_nodes_by_type(self, node_type: NodeType) -> List[GraphNode]:
        """Get all nodes of a specific type."""
        return [n for n in self._nodes.values() if n.node_type == node_type]
    
    def get_all_nodes(self) -> List[GraphNode]:
        """Get all nodes in the graph."""
        return list(self._nodes.values())
    
    def get_all_edges(self) -> List[GraphEdge]:
        """Get all edges in the graph."""
        edges = []
        for source, target, data in self.graph.edges(data=True):
            edge = GraphEdge(
                source=source,
                target=target,
                edge_type=EdgeType(data.get('edge_type', 'uses')),
                weight=data.get('weight', 1.0),
                metadata={k: v for k, v in data.items() if k not in ('edge_type', 'weight')}
            )
            edges.append(edge)
        return edges
    
    # ==================== Edge Operations ====================
    
    def add_edge(self, edge: GraphEdge) -> None:
        """Add an edge to the graph."""
        self.graph.add_edge(
            edge.source,
            edge.target,
            edge_type=edge.edge_type.value,
            weight=edge.weight,
            **edge.metadata
        )
    
    def get_edges_from(self, node_id: str, edge_type: Optional[EdgeType] = None) -> List[Tuple[str, str, dict]]:
        """Get all outgoing edges from a node."""
        if node_id not in self.graph:
            return []
        
        edges = []
        for _, target, data in self.graph.out_edges(node_id, data=True):
            if edge_type is None or data.get("edge_type") == edge_type.value:
                edges.append((node_id, target, data))
        return edges
    
    def get_edges_to(self, node_id: str, edge_type: Optional[EdgeType] = None) -> List[Tuple[str, str, dict]]:
        """Get all incoming edges to a node."""
        if node_id not in self.graph:
            return []
        
        edges = []
        for source, _, data in self.graph.in_edges(node_id, data=True):
            if edge_type is None or data.get("edge_type") == edge_type.value:
                edges.append((source, node_id, data))
        return edges
    
    # ==================== Graph Traversal ====================
    
    def get_neighbors(
        self,
        node_id: str,
        max_hops: int = 1,
        edge_types: Optional[List[EdgeType]] = None,
        direction: str = "both"  # "out", "in", "both"
    ) -> Set[str]:
        """
        Get neighboring nodes within max_hops.
        
        Args:
            node_id: Starting node
            max_hops: Maximum traversal depth
            edge_types: Filter by edge types (None = all)
            direction: Traversal direction
            
        Returns:
            Set of neighbor node IDs
        """
        if node_id not in self.graph:
            return set()
        
        visited = set()
        current_level = {node_id}
        
        for _ in range(max_hops):
            next_level = set()
            
            for nid in current_level:
                # Outgoing edges
                if direction in ("out", "both"):
                    for _, target, data in self.graph.out_edges(nid, data=True):
                        if edge_types is None or EdgeType(data.get("edge_type")) in edge_types:
                            if target not in visited:
                                next_level.add(target)
                
                # Incoming edges
                if direction in ("in", "both"):
                    for source, _, data in self.graph.in_edges(nid, data=True):
                        if edge_types is None or EdgeType(data.get("edge_type")) in edge_types:
                            if source not in visited:
                                next_level.add(source)
            
            visited.update(current_level)
            current_level = next_level - visited
            
            if not current_level:
                break
        
        visited.update(current_level)
        visited.discard(node_id)  # Remove starting node
        return visited
    
    def get_callers(self, node_id: str) -> List[str]:
        """Get functions/methods that call this symbol."""
        return [src for src, _, _ in self.get_edges_to(node_id, EdgeType.CALLS)]
    
    def get_callees(self, node_id: str) -> List[str]:
        """Get functions/methods called by this symbol."""
        return [tgt for _, tgt, _ in self.get_edges_from(node_id, EdgeType.CALLS)]
    
    def get_parent_class(self, method_node_id: str) -> Optional[str]:
        """Get the parent class of a method."""
        edges = self.get_edges_from(method_node_id, EdgeType.BELONGS_TO)
        if edges:
            return edges[0][1]  # Return first (should be only) parent
        return None
    
    def get_class_methods(self, class_node_id: str) -> List[str]:
        """Get all methods of a class."""
        return [src for src, _, _ in self.get_edges_to(class_node_id, EdgeType.BELONGS_TO)]
    
    def get_file_imports(self, file_node_id: str) -> List[str]:
        """Get files imported by this file."""
        return [tgt for _, tgt, _ in self.get_edges_from(file_node_id, EdgeType.IMPORTS)]
    
    def get_file_importers(self, file_node_id: str) -> List[str]:
        """Get files that import this file."""
        return [src for src, _, _ in self.get_edges_to(file_node_id, EdgeType.IMPORTS)]
    
    # ==================== Centrality & Scoring ====================
    
    def compute_centrality(self, algorithm: str = "pagerank") -> Dict[str, float]:
        """
        Compute centrality scores for all nodes.
        
        Args:
            algorithm: "pagerank", "betweenness", or "degree"
            
        Returns:
            Dict of node_id -> centrality score
        """
        if len(self.graph) == 0:
            return {}
        
        try:
            if algorithm == "pagerank":
                scores = nx.pagerank(self.graph, weight="weight")
            elif algorithm == "betweenness":
                scores = nx.betweenness_centrality(self.graph, weight="weight")
            elif algorithm == "degree":
                scores = dict(self.graph.degree())
                # Normalize
                max_degree = max(scores.values()) if scores else 1
                scores = {k: v / max_degree for k, v in scores.items()}
            else:
                scores = nx.pagerank(self.graph)
            
            # Update node centrality scores
            for node_id, score in scores.items():
                if node_id in self._nodes:
                    self._nodes[node_id].centrality_score = score
            
            return scores
            
        except Exception as e:
            logger.warning(f"Centrality computation failed: {e}")
            return {}
    
    # ==================== Serialization ====================
    
    def to_json(self) -> str:
        """Serialize graph to JSON."""
        data = {
            "nodes": [node.to_dict() for node in self._nodes.values()],
            "edges": [
                {
                    "source": u,
                    "target": v,
                    **d
                }
                for u, v, d in self.graph.edges(data=True)
            ]
        }
        return json.dumps(data, indent=2)
    
    @classmethod
    def from_json(cls, json_str: str) -> "CodeGraph":
        """Deserialize graph from JSON."""
        data = json.loads(json_str)
        graph = cls()
        
        # Load nodes
        for node_data in data.get("nodes", []):
            node = GraphNode.from_dict(node_data)
            graph.add_node(node)
        
        # Load edges
        for edge_data in data.get("edges", []):
            edge = GraphEdge(
                source=edge_data["source"],
                target=edge_data["target"],
                edge_type=EdgeType(edge_data["edge_type"]),
                weight=edge_data.get("weight", 1.0),
                metadata={k: v for k, v in edge_data.items() 
                         if k not in ("source", "target", "edge_type", "weight")}
            )
            graph.add_edge(edge)
        
        return graph
    
    # ==================== Retrieval Expansion ====================
    
    def expand_nodes_for_retrieval(
        self,
        node_ids: List[str],
        include_callers: bool = True,
        include_callees: bool = True,
        max_hops: int = 1,
        max_nodes: int = 20
    ) -> List[str]:
        """
        Expand seed nodes to related nodes for retrieval augmentation.
        
        Args:
            node_ids: Initial nodes from vector search
            include_callers: Include functions that call the seed nodes
            include_callees: Include functions called by seed nodes
            max_hops: Maximum graph traversal depth
            max_nodes: Maximum number of expanded nodes to return
            
        Returns:
            List of expanded node IDs, sorted by centrality
        """
        # Determine edge types to follow
        edge_types = [EdgeType.BELONGS_TO, EdgeType.CONTAINS]
        
        if include_callers:
            edge_types.append(EdgeType.CALLS)
            edge_types.append(EdgeType.IMPORTED_BY)
        
        if include_callees:
            edge_types.append(EdgeType.CALLS)
            edge_types.append(EdgeType.IMPORTS)
        
        expanded = set()
        
        for seed_id in node_ids:
            neighbors = self.get_neighbors(
                seed_id,
                max_hops=max_hops,
                edge_types=edge_types
            )
            expanded.update(neighbors)
        
        # Remove seed nodes from expanded (we already have them)
        expanded -= set(node_ids)
        
        # Sort by centrality score
        expanded_with_scores = [
            (nid, self.get_node(nid).centrality_score if self.get_node(nid) else 0)
            for nid in expanded
        ]
        expanded_with_scores.sort(key=lambda x: x[1], reverse=True)
        
        return [nid for nid, _ in expanded_with_scores[:max_nodes]]
    
    # ==================== Statistics ====================
    
    def stats(self) -> Dict[str, Any]:
        """Get graph statistics."""
        return {
            "total_nodes": len(self._nodes),
            "total_edges": self.graph.number_of_edges(),
            "nodes_by_type": {
                t.value: len(self.get_nodes_by_type(t))
                for t in NodeType
            },
            "total_files": len(self._file_to_nodes),
            "avg_degree": sum(dict(self.graph.degree()).values()) / max(len(self.graph), 1),
        }


class CodeGraphBuilder:
    """
    Builds a CodeGraph from parsed code artifacts.
    
    Sources:
    - FileSymbols from AST parser
    - RepoMap for import relationships
    - Call analysis for function calls
    """
    
    def __init__(self):
        self.graph = CodeGraph()
    
    def build_from_repo_map(self, repo_map: RepoMap) -> CodeGraph:
        """
        Build graph from an existing RepoMap.
        
        Uses the RepoMap's file nodes, symbols, and import graph.
        """
        # Add file nodes
        for path, file_node in repo_map.files.items():
            node = GraphNode(
                node_id=f"FILE:{path}",
                node_type=NodeType.FILE,
                name=path.split("/")[-1],
                file_path=path,
                centrality_score=file_node.centrality_score,
                metadata={"language": file_node.language, "size": file_node.size_bytes}
            )
            self.graph.add_node(node)
            
            # Add symbols from file
            for symbol in file_node.symbols:
                self._add_symbol_node(symbol, path)
        
        # Add import edges from RepoMap's import graph
        for source_path, imported_paths in repo_map.import_graph.items():
            source_id = f"FILE:{source_path}"
            for imported_path in imported_paths:
                target_id = f"FILE:{imported_path}"
                if source_id in self.graph._nodes and target_id in self.graph._nodes:
                    self.graph.add_edge(GraphEdge(
                        source=source_id,
                        target=target_id,
                        edge_type=EdgeType.IMPORTS
                    ))
                    # Add reverse edge
                    self.graph.add_edge(GraphEdge(
                        source=target_id,
                        target=source_id,
                        edge_type=EdgeType.IMPORTED_BY
                    ))
        
        # Compute centrality
        self.graph.compute_centrality()
        
        return self.graph
    
    def build_from_file_symbols(
        self,
        all_file_symbols: List[FileSymbols]
    ) -> CodeGraph:
        """
        Build graph from parsed file symbols.
        """
        # First pass: add all nodes
        for file_symbols in all_file_symbols:
            # Add file node
            file_node = GraphNode(
                node_id=f"FILE:{file_symbols.file_path}",
                node_type=NodeType.FILE,
                name=file_symbols.file_path.split("/")[-1],
                file_path=file_symbols.file_path,
                metadata={"language": file_symbols.language}
            )
            self.graph.add_node(file_node)
            
            # Add symbol nodes
            for symbol in file_symbols.symbols:
                self._add_symbol_node(symbol, file_symbols.file_path)
        
        # Second pass: add edges
        for file_symbols in all_file_symbols:
            self._add_symbol_edges(file_symbols)
        
        # Compute centrality
        self.graph.compute_centrality()
        
        return self.graph
    
    def _add_symbol_node(self, symbol: Symbol, file_path: str) -> str:
        """Add a symbol as a graph node."""
        # Map SymbolType to NodeType
        type_mapping = {
            SymbolType.FUNCTION: NodeType.FUNCTION,
            SymbolType.CLASS: NodeType.CLASS,
            SymbolType.METHOD: NodeType.METHOD,
            SymbolType.INTERFACE: NodeType.INTERFACE,
            SymbolType.MODULE: NodeType.MODULE,
        }
        
        node_type = type_mapping.get(symbol.symbol_type, NodeType.FUNCTION)
        node_id = f"{node_type.value.upper()}:{file_path}:{symbol.name}"
        
        node = GraphNode(
            node_id=node_id,
            node_type=node_type,
            name=symbol.name,
            file_path=file_path,
            line_start=symbol.line_start,
            line_end=symbol.line_end,
            signature=symbol.signature,
            docstring=symbol.docstring,
            metadata={"parent": symbol.parent}
        )
        self.graph.add_node(node)
        
        # Add DEFINED_IN edge to file
        self.graph.add_edge(GraphEdge(
            source=node_id,
            target=f"FILE:{file_path}",
            edge_type=EdgeType.DEFINED_IN
        ))
        
        return node_id
    
    def _add_symbol_edges(self, file_symbols: FileSymbols) -> None:
        """Add edges between symbols (BELONGS_TO, CALLS, etc.)."""
        file_path = file_symbols.file_path
        
        for symbol in file_symbols.symbols:
            node_type = NodeType.METHOD if symbol.symbol_type == SymbolType.METHOD else (
                NodeType.CLASS if symbol.symbol_type == SymbolType.CLASS else NodeType.FUNCTION
            )
            node_id = f"{node_type.value.upper()}:{file_path}:{symbol.name}"
            
            # Add BELONGS_TO edge for methods
            if symbol.parent:
                parent_id = f"CLASS:{file_path}:{symbol.parent}"
                if parent_id in self.graph._nodes:
                    self.graph.add_edge(GraphEdge(
                        source=node_id,
                        target=parent_id,
                        edge_type=EdgeType.BELONGS_TO
                    ))
                    # Add reverse edge
                    self.graph.add_edge(GraphEdge(
                        source=parent_id,
                        target=node_id,
                        edge_type=EdgeType.CONTAINS
                    ))
    
    def add_call_edges(
        self,
        calls: List[Tuple[str, str, str, str]]  # (caller_file, caller_name, callee_file, callee_name)
    ) -> None:
        """
        Add CALLS edges from static call analysis.
        
        Args:
            calls: List of (caller_file, caller_name, callee_file, callee_name) tuples
        """
        for caller_file, caller_name, callee_file, callee_name in calls:
            # Try to find caller node
            caller_id = None
            for node_type in [NodeType.FUNCTION, NodeType.METHOD]:
                candidate = f"{node_type.value.upper()}:{caller_file}:{caller_name}"
                if candidate in self.graph._nodes:
                    caller_id = candidate
                    break
            
            # Try to find callee node
            callee_id = None
            for node_type in [NodeType.FUNCTION, NodeType.METHOD]:
                candidate = f"{node_type.value.upper()}:{callee_file}:{callee_name}"
                if candidate in self.graph._nodes:
                    callee_id = candidate
                    break
            
            if caller_id and callee_id:
                self.graph.add_edge(GraphEdge(
                    source=caller_id,
                    target=callee_id,
                    edge_type=EdgeType.CALLS
                ))
                self.graph.add_edge(GraphEdge(
                    source=callee_id,
                    target=caller_id,
                    edge_type=EdgeType.CALLED_BY
                ))
    
    def add_inheritance_edges(
        self,
        inheritance: List[Tuple[str, str, str, str]]  # (child_file, child_class, parent_file, parent_class)
    ) -> None:
        """Add EXTENDS edges for class inheritance."""
        for child_file, child_class, parent_file, parent_class in inheritance:
            child_id = f"CLASS:{child_file}:{child_class}"
            parent_id = f"CLASS:{parent_file}:{parent_class}"
            
            if child_id in self.graph._nodes and parent_id in self.graph._nodes:
                self.graph.add_edge(GraphEdge(
                    source=child_id,
                    target=parent_id,
                    edge_type=EdgeType.EXTENDS
                ))
                self.graph.add_edge(GraphEdge(
                    source=parent_id,
                    target=child_id,
                    edge_type=EdgeType.EXTENDED_BY
                ))


def expand_nodes_for_retrieval(
    graph: CodeGraph,
    seed_node_ids: List[str],
    max_hops: int = 1,
    max_expanded: int = 20,
    edge_types: Optional[List[EdgeType]] = None
) -> List[str]:
    """
    Expand seed nodes to related nodes for retrieval augmentation.
    
    Args:
        graph: The code knowledge graph
        seed_node_ids: Initial nodes from vector search
        max_hops: Maximum graph traversal depth
        max_expanded: Maximum number of expanded nodes to return
        edge_types: Edge types to follow (None = all)
        
    Returns:
        List of expanded node IDs, sorted by relevance
    """
    if edge_types is None:
        # Default: follow structural and dependency edges
        edge_types = [
            EdgeType.IMPORTS,
            EdgeType.BELONGS_TO,
            EdgeType.CALLS,
            EdgeType.EXTENDS,
            EdgeType.CONTAINS,
        ]
    
    expanded = set()
    
    for seed_id in seed_node_ids:
        neighbors = graph.get_neighbors(
            seed_id,
            max_hops=max_hops,
            edge_types=edge_types
        )
        expanded.update(neighbors)
    
    # Remove seed nodes from expanded (we already have them)
    expanded -= set(seed_node_ids)
    
    # Sort by centrality score
    expanded_with_scores = [
        (nid, graph.get_node(nid).centrality_score if graph.get_node(nid) else 0)
        for nid in expanded
    ]
    expanded_with_scores.sort(key=lambda x: x[1], reverse=True)
    
    return [nid for nid, _ in expanded_with_scores[:max_expanded]]
