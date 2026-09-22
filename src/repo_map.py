"""
Repo Map Module - Builds structured code maps for LLM navigation.

Creates a token-optimized representation of repository structure including:
- File tree
- Symbol definitions (classes, functions, methods)
- Import/dependency relationships
- Centrality scoring (which files are most "important")
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set, Tuple
from collections import defaultdict
import re
import logging
import json

from .ast_parser import MultiLanguageParser, FileSymbols, Symbol, SymbolType
from .gitlab_client import RepoFile

logger = logging.getLogger(__name__)


@dataclass
class FileNode:
    """Represents a file in the repo map with its symbols and relationships."""
    path: str
    language: str
    symbols: List[Symbol] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)
    imported_by: List[str] = field(default_factory=list)  # Files that import this file
    centrality_score: float = 0.0
    size_bytes: int = 0


@dataclass
class RepoMap:
    """
    Complete structural map of a repository.
    
    Contains file tree, symbols, and dependency relationships
    for LLM-based code navigation.
    """
    files: Dict[str, FileNode] = field(default_factory=dict)
    total_symbols: int = 0
    total_files: int = 0
    languages: Set[str] = field(default_factory=set)
    
    # Dependency graph edges: file_path -> list of imported file paths
    import_graph: Dict[str, List[str]] = field(default_factory=dict)
    
    def to_json(self) -> str:
        """Serialize repo map to JSON for storage."""
        data = {
            "files": {
                path: {
                    "path": node.path,
                    "language": node.language,
                    "symbols": [
                        {
                            "name": s.name,
                            "type": s.symbol_type.value,
                            "line_start": s.line_start,
                            "line_end": s.line_end,
                            "signature": s.signature,
                            "docstring": s.docstring,
                            "parent": s.parent,
                        }
                        for s in node.symbols
                    ],
                    "imports": node.imports,
                    "imported_by": node.imported_by,
                    "centrality_score": node.centrality_score,
                    "size_bytes": node.size_bytes,
                }
                for path, node in self.files.items()
            },
            "total_symbols": self.total_symbols,
            "total_files": self.total_files,
            "languages": list(self.languages),
            "import_graph": self.import_graph,
        }
        return json.dumps(data, indent=2)
    
    @classmethod
    def from_json(cls, json_str: str) -> "RepoMap":
        """Deserialize repo map from JSON."""
        data = json.loads(json_str)
        repo_map = cls()
        
        for path, file_data in data.get("files", {}).items():
            symbols = [
                Symbol(
                    name=s["name"],
                    symbol_type=SymbolType(s["type"]),
                    file_path=path,
                    line_start=s["line_start"],
                    line_end=s["line_end"],
                    signature=s.get("signature", ""),
                    docstring=s.get("docstring", ""),
                    parent=s.get("parent"),
                )
                for s in file_data.get("symbols", [])
            ]
            
            repo_map.files[path] = FileNode(
                path=path,
                language=file_data["language"],
                symbols=symbols,
                imports=file_data.get("imports", []),
                imported_by=file_data.get("imported_by", []),
                centrality_score=file_data.get("centrality_score", 0.0),
                size_bytes=file_data.get("size_bytes", 0),
            )
        
        repo_map.total_symbols = data.get("total_symbols", 0)
        repo_map.total_files = data.get("total_files", 0)
        repo_map.languages = set(data.get("languages", []))
        repo_map.import_graph = data.get("import_graph", {})
        
        return repo_map


class RepoMapBuilder:
    """
    Builds a RepoMap from repository files.
    
    Uses AST parsing to extract symbols and analyzes imports
    to build a dependency graph with centrality scoring.
    """
    
    def __init__(self):
        self.parser = MultiLanguageParser()
    
    def build(self, files: List[RepoFile]) -> RepoMap:
        """
        Build a complete repo map from a list of files.
        
        Args:
            files: List of RepoFile objects from GitLab client
            
        Returns:
            RepoMap with all symbols, imports, and centrality scores
        """
        repo_map = RepoMap()
        
        # Phase 1: Parse all files and extract symbols
        print("\n" + "="*80)
        print("🗺️ REPO MAP BUILDING (AST-based)")
        print("="*80)
        print(f"   Phase 1: Parsing {len(files)} files with tree-sitter AST...")
        logger.info(f"Parsing {len(files)} files for repo map...")
        
        parsed_count = 0
        error_count = 0
        symbol_by_type = {}
        
        for file in files:
            file_symbols = self.parser.parse_file(
                file_path=file.path,
                content=file.content,
                language=file.language
            )
            
            if file_symbols.parse_error:
                error_count += 1
                logger.debug(f"Parse error for {file.path}: {file_symbols.parse_error}")
            else:
                parsed_count += 1
            
            # Track symbols by type
            for sym in file_symbols.symbols:
                sym_type = sym.symbol_type.value
                symbol_by_type[sym_type] = symbol_by_type.get(sym_type, 0) + 1
            
            file_node = FileNode(
                path=file.path,
                language=file.language,
                symbols=file_symbols.symbols,
                imports=file_symbols.imports,
                size_bytes=file.size
            )
            
            repo_map.files[file.path] = file_node
            repo_map.total_symbols += len(file_symbols.symbols)
            repo_map.languages.add(file.language)
        
        repo_map.total_files = len(repo_map.files)
        
        print(f"   ✅ Parsed {parsed_count} files successfully, {error_count} parse errors")
        print(f"   Symbols found by type:")
        for sym_type, count in sorted(symbol_by_type.items(), key=lambda x: -x[1]):
            print(f"      - {sym_type}: {count}")
        
        # Phase 2: Build import graph
        print("\n   Phase 2: Building import/dependency graph...")
        logger.info("Building import graph...")
        self._build_import_graph(repo_map)
        
        import_edges = sum(len(deps) for deps in repo_map.import_graph.values())
        print(f"   ✅ Found {import_edges} import relationships")
        
        # Phase 3: Compute centrality scores
        print("\n   Phase 3: Computing file centrality scores...")
        logger.info("Computing file centrality scores...")
        self._compute_centrality(repo_map)
        
        # Show top central files
        sorted_files = sorted(
            repo_map.files.items(),
            key=lambda x: x[1].centrality_score,
            reverse=True
        )
        print("   Top central files:")
        for path, node in sorted_files[:5]:
            print(f"      - {path}: score={node.centrality_score:.2f}")
        
        print("\n" + "="*80)
        print(f"✅ REPO MAP COMPLETE")
        print(f"   Files: {repo_map.total_files}")
        print(f"   Symbols: {repo_map.total_symbols}")
        print(f"   Languages: {list(repo_map.languages)}")
        print("="*80 + "\n")
        
        logger.info(
            f"Repo map complete: {repo_map.total_files} files, "
            f"{repo_map.total_symbols} symbols, "
            f"{len(repo_map.languages)} languages"
        )
        
        return repo_map
    
    def _build_import_graph(self, repo_map: RepoMap) -> None:
        """
        Analyze imports to build dependency graph.
        
        Maps import statements to actual file paths in the repository.
        """
        # Build a lookup from module names to file paths
        file_paths = list(repo_map.files.keys())
        path_lookup = self._build_path_lookup(file_paths)
        
        for file_path, file_node in repo_map.files.items():
            imported_files = []
            
            for import_stmt in file_node.imports:
                # Try to resolve import to actual file paths
                resolved = self._resolve_import(
                    import_stmt,
                    file_node.language,
                    file_path,
                    path_lookup
                )
                imported_files.extend(resolved)
            
            repo_map.import_graph[file_path] = imported_files
            
            # Update imported_by for reverse lookup
            for imported in imported_files:
                if imported in repo_map.files:
                    repo_map.files[imported].imported_by.append(file_path)
    
    def _build_path_lookup(self, file_paths: List[str]) -> Dict[str, List[str]]:
        """Build lookup from module/file names to full paths."""
        lookup: Dict[str, List[str]] = defaultdict(list)
        
        for path in file_paths:
            # Add full path
            lookup[path].append(path)
            
            # Add filename without extension
            filename = path.split("/")[-1]
            name_no_ext = filename.rsplit(".", 1)[0] if "." in filename else filename
            lookup[name_no_ext].append(path)
            
            # Add module-style path (e.g., "src.utils.helpers" -> "src/utils/helpers.py")
            module_path = path.replace("/", ".").replace("\\", ".")
            if module_path.endswith(".py"):
                module_path = module_path[:-3]
            lookup[module_path].append(path)
            
            # Add relative module parts
            parts = path.replace("\\", "/").split("/")
            for i in range(len(parts)):
                partial = ".".join(parts[i:])
                if partial.endswith(".py"):
                    partial = partial[:-3]
                lookup[partial].append(path)
        
        return lookup
    
    def _resolve_import(
        self,
        import_stmt: str,
        language: str,
        current_file: str,
        path_lookup: Dict[str, List[str]]
    ) -> List[str]:
        """Resolve an import statement to actual file paths."""
        resolved = []
        
        if language == "python":
            # Handle: "import foo", "from foo import bar", "from .foo import bar"
            match = re.search(r'(?:from\s+)?([.\w]+)\s*(?:import)?', import_stmt)
            if match:
                module = match.group(1).strip('.')
                if module in path_lookup:
                    resolved.extend(path_lookup[module])
        
        elif language in ("javascript", "typescript", "tsx"):
            # Handle: import x from './foo', require('./foo')
            match = re.search(r'''['"](\.{0,2}/[^'"]+|@[^'"]+)['"]''', import_stmt)
            if match:
                import_path = match.group(1)
                # Normalize path
                import_path = import_path.lstrip("./")
                if import_path in path_lookup:
                    resolved.extend(path_lookup[import_path])
                # Try with common extensions
                for ext in ["", ".js", ".ts", ".tsx", ".jsx"]:
                    test_path = import_path + ext
                    if test_path in path_lookup:
                        resolved.extend(path_lookup[test_path])
        
        elif language == "java":
            # Handle: import com.example.Foo;
            match = re.search(r'import\s+(?:static\s+)?([a-zA-Z_][\w.]*)', import_stmt)
            if match:
                import_path = match.group(1)
                # Convert to path style
                path_style = import_path.replace(".", "/")
                if path_style in path_lookup:
                    resolved.extend(path_lookup[path_style])
        
        elif language == "go":
            # Handle: import "github.com/user/repo/pkg"
            match = re.search(r'"([^"]+)"', import_stmt)
            if match:
                import_path = match.group(1).split("/")[-1]  # Last component
                if import_path in path_lookup:
                    resolved.extend(path_lookup[import_path])
        
        elif language == "rust":
            # Handle: use crate::foo::bar;
            match = re.search(r'use\s+(?:crate::)?([a-zA-Z_][\w:]*)', import_stmt)
            if match:
                import_path = match.group(1).replace("::", "/")
                if import_path in path_lookup:
                    resolved.extend(path_lookup[import_path])
        
        # Generic: try to find any identifier that matches a known file
        if not resolved:
            words = re.findall(r'[a-zA-Z_]\w+', import_stmt)
            for word in words:
                if word in path_lookup:
                    resolved.extend(path_lookup[word])
        
        # Deduplicate and filter out self-references
        resolved = list(set(resolved))
        if current_file in resolved:
            resolved.remove(current_file)
        
        return resolved[:5]  # Limit to prevent explosion
    
    def _compute_centrality(self, repo_map: RepoMap) -> None:
        """
        Compute file importance using PageRank-style algorithm.
        
        Files that are imported by many other files get higher scores.
        """
        if not repo_map.files:
            return
        
        file_paths = list(repo_map.files.keys())
        n = len(file_paths)
        
        if n == 0:
            return
        
        # Initialize scores uniformly
        scores = {path: 1.0 / n for path in file_paths}
        
        damping = 0.85
        iterations = 10
        
        for _ in range(iterations):
            new_scores = {}
            
            for path in file_paths:
                # Base score (random jump)
                score = (1 - damping) / n
                
                # Add contributions from files that import this file
                file_node = repo_map.files[path]
                for importer in file_node.imported_by:
                    if importer in scores:
                        # Number of outgoing links from importer
                        out_links = len(repo_map.import_graph.get(importer, []))
                        if out_links > 0:
                            score += damping * scores[importer] / out_links
                
                new_scores[path] = score
            
            scores = new_scores
        
        # Normalize scores to 0-1 range
        max_score = max(scores.values()) if scores else 1.0
        if max_score > 0:
            for path in file_paths:
                repo_map.files[path].centrality_score = scores[path] / max_score
        
        # Boost entry points and main files
        for path, file_node in repo_map.files.items():
            filename = path.split("/")[-1].lower()
            if filename in ("main.py", "app.py", "index.js", "index.ts", "main.go", "main.rs"):
                file_node.centrality_score = min(1.0, file_node.centrality_score + 0.3)
            elif filename.startswith("__init__") or filename == "mod.rs":
                file_node.centrality_score = min(1.0, file_node.centrality_score + 0.1)


class RepoMapFormatter:
    """
    Formats a RepoMap into token-optimized text for LLM consumption.
    
    Supports query-aware filtering to fit within token budgets.
    """
    
    def __init__(self, max_tokens: int = 4000):
        """
        Args:
            max_tokens: Maximum tokens for the formatted map (approximate)
        """
        self.max_tokens = max_tokens
        # Rough approximation: 1 token ≈ 4 characters
        self.max_chars = max_tokens * 4
    
    def format(
        self,
        repo_map: RepoMap,
        query: Optional[str] = None,
        include_docstrings: bool = True
    ) -> str:
        """
        Format repo map as LLM-friendly text.
        
        Args:
            repo_map: The repo map to format
            query: Optional query for relevance filtering
            include_docstrings: Whether to include docstrings
            
        Returns:
            Token-optimized text representation
        """
        if not repo_map.files:
            return "# Repository Map\n\nNo files found."
        
        # Score and rank files
        ranked_files = self._rank_files(repo_map, query)
        
        # Build the map text
        lines = ["# Repository Structure\n"]
        
        total_chars = len(lines[0])
        included_files = 0
        
        for path, relevance_score in ranked_files:
            file_node = repo_map.files[path]
            
            # Format file section
            file_section = self._format_file(file_node, include_docstrings)
            section_chars = len(file_section)
            
            # Check budget
            if total_chars + section_chars > self.max_chars and included_files > 3:
                lines.append(f"\n... and {len(ranked_files) - included_files} more files")
                break
            
            lines.append(file_section)
            total_chars += section_chars
            included_files += 1
        
        return "\n".join(lines)
    
    def _rank_files(
        self,
        repo_map: RepoMap,
        query: Optional[str]
    ) -> List[Tuple[str, float]]:
        """
        Rank files by relevance to query and centrality.
        
        Returns list of (file_path, score) tuples, sorted by score descending.
        """
        scores: Dict[str, float] = {}
        
        # Prepare query terms for matching
        query_terms = set()
        if query:
            query_lower = query.lower()
            # Extract words from query
            query_terms = set(re.findall(r'[a-z_][a-z0-9_]*', query_lower))
        
        for path, file_node in repo_map.files.items():
            score = 0.0
            
            # Base: centrality score (0-1)
            score += file_node.centrality_score * 0.3
            
            # File has symbols (more useful than empty files)
            if file_node.symbols:
                score += 0.1
            
            # Query-aware scoring
            if query_terms:
                path_lower = path.lower()
                
                # Filename match
                filename = path.split("/")[-1].lower()
                for term in query_terms:
                    if term in filename:
                        score += 0.4
                    elif term in path_lower:
                        score += 0.2
                
                # Symbol name match
                for symbol in file_node.symbols:
                    symbol_name = symbol.name.lower()
                    for term in query_terms:
                        if term in symbol_name:
                            score += 0.3
                        # Fuzzy: check if term is substring of symbol or vice versa
                        elif symbol_name in term or term in symbol.signature.lower():
                            score += 0.15
                
                # Docstring match
                for symbol in file_node.symbols:
                    if symbol.docstring:
                        doc_lower = symbol.docstring.lower()
                        for term in query_terms:
                            if term in doc_lower:
                                score += 0.1
            
            scores[path] = score
        
        # Sort by score descending, then by path alphabetically
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        
        return ranked
    
    def _format_file(
        self,
        file_node: FileNode,
        include_docstrings: bool
    ) -> str:
        """Format a single file's symbols."""
        lines = [f"\n## {file_node.path}"]
        
        if not file_node.symbols:
            lines.append("  (no symbols extracted)")
            return "\n".join(lines)
        
        # Group symbols: top-level first, then by parent
        top_level = []
        by_parent: Dict[str, List[Symbol]] = defaultdict(list)
        
        for symbol in file_node.symbols:
            if symbol.parent:
                by_parent[symbol.parent].append(symbol)
            else:
                top_level.append(symbol)
        
        # Format top-level symbols
        for symbol in top_level:
            lines.append(self._format_symbol(symbol, include_docstrings, indent=1))
            
            # Add children (methods) if this is a class
            if symbol.name in by_parent:
                for child in by_parent[symbol.name]:
                    lines.append(self._format_symbol(child, include_docstrings, indent=2))
        
        return "\n".join(lines)
    
    def _format_symbol(
        self,
        symbol: Symbol,
        include_docstrings: bool,
        indent: int
    ) -> str:
        """Format a single symbol."""
        prefix = "  " * indent + "│"
        
        # Type indicator
        type_map = {
            SymbolType.CLASS: "class",
            SymbolType.INTERFACE: "interface",
            SymbolType.STRUCT: "struct",
            SymbolType.TRAIT: "trait",
            SymbolType.ENUM: "enum",
            SymbolType.FUNCTION: "def",
            SymbolType.METHOD: "def",
            SymbolType.MODULE: "module",
        }
        type_str = type_map.get(symbol.symbol_type, "")
        
        # Build signature line
        if symbol.signature:
            sig = symbol.signature
            # Truncate very long signatures
            if len(sig) > 80:
                sig = sig[:77] + "..."
            line = f"{prefix}{type_str} {sig}"
        else:
            line = f"{prefix}{type_str} {symbol.name}"
        
        # Add line reference
        line += f"  [L{symbol.line_start}]"
        
        # Add docstring if available
        if include_docstrings and symbol.docstring:
            doc = symbol.docstring.replace("\n", " ")
            if len(doc) > 60:
                doc = doc[:57] + "..."
            line += f"\n{prefix}  # {doc}"
        
        return line


# Convenience functions

def build_repo_map(files: List[RepoFile]) -> RepoMap:
    """Build a repo map from a list of files."""
    builder = RepoMapBuilder()
    return builder.build(files)


def format_repo_map(
    repo_map: RepoMap,
    query: Optional[str] = None,
    max_tokens: int = 4000
) -> str:
    """Format a repo map as LLM-friendly text."""
    formatter = RepoMapFormatter(max_tokens=max_tokens)
    return formatter.format(repo_map, query=query)
