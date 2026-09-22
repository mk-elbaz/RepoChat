"""
AST-Based Chunker - Semantic code chunking using AST boundaries.

Replaces character-based splitting with symbol-aware chunking that keeps
functions, classes, and methods intact as logical units.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
import logging

from .ast_parser import MultiLanguageParser, FileSymbols, Symbol, SymbolType
from .gitlab_client import RepoFile
from .chunker import CodeChunk, MIN_CHUNK_SIZE

logger = logging.getLogger(__name__)

# Maximum chunk size before we need to split a symbol
MAX_CHUNK_SIZE = 4000  # ~1000 tokens
MIN_SYMBOL_CHUNK_SIZE = 200  # Don't create tiny symbol chunks

# Fallback chunk settings for non-AST chunking
FALLBACK_CHUNK_SIZE = 1500
FALLBACK_OVERLAP = 200


@dataclass
class ASTCodeChunk(CodeChunk):
    """
    Extended CodeChunk with AST-derived metadata.
    
    Includes symbol information for knowledge graph linking.
    """
    # Symbol metadata
    symbol_name: Optional[str] = None
    symbol_type: Optional[str] = None  # "class", "function", "method", "module", "header"
    parent_symbol: Optional[str] = None  # Parent class name for methods
    signature: Optional[str] = None  # Function/class signature
    
    # Graph linking
    node_id: Optional[str] = None  # Unique ID for knowledge graph: "FUNCTION:path:name"
    
    # File classification (for retrieval boosting)
    file_category: Optional[str] = None  # "controller", "view", "model", etc.
    file_priority: Optional[float] = None  # 0.0-1.0 priority score
    
    # Dependencies
    imports: List[str] = field(default_factory=list)
    calls: List[str] = field(default_factory=list)  # Functions/methods called
    
    def to_dict(self) -> dict:
        """Convert to dictionary for storage."""
        base = super().to_dict()
        base.update({
            "symbol_name": self.symbol_name,
            "symbol_type": self.symbol_type,
            "parent_symbol": self.parent_symbol,
            "signature": self.signature,
            "node_id": self.node_id,
            "imports": self.imports,
            "calls": self.calls,
            "file_category": self.file_category,
            "file_priority": self.file_priority,
        })
        return base
    
    @staticmethod
    def generate_node_id(symbol_type: str, file_path: str, symbol_name: str) -> str:
        """Generate a unique node ID for the knowledge graph."""
        type_prefix = symbol_type.upper() if symbol_type else "CHUNK"
        return f"{type_prefix}:{file_path}:{symbol_name}"


class ASTChunker:
    """
    AST-aware code chunker that creates semantic chunks based on code structure.
    
    Strategy:
    1. Parse file with tree-sitter to get symbols (functions, classes, methods)
    2. Create chunks at symbol boundaries
    3. Handle header content (imports, globals) as separate chunk
    4. Split oversized symbols intelligently at logical boundaries
    """
    
    def __init__(self):
        self.parser = MultiLanguageParser()
    
    def chunk_file(self, repo_file: RepoFile) -> List[ASTCodeChunk]:
        """
        Chunk a file using AST-based boundaries.
        
        Args:
            repo_file: The repository file to chunk
            
        Returns:
            List of ASTCodeChunk objects
        """
        if not repo_file.content.strip():
            return []
        
        # Try AST-based chunking
        file_symbols = self.parser.parse_file(
            file_path=repo_file.path,
            content=repo_file.content,
            language=repo_file.language
        )
        
        # If parsing failed or no symbols, fall back to simple chunking
        if file_symbols.parse_error or not file_symbols.symbols:
            logger.debug(f"AST parsing failed for {repo_file.path}, using fallback chunking")
            return self._fallback_chunk(repo_file)
        
        return self._chunk_with_symbols(repo_file, file_symbols)
    
    def _chunk_with_symbols(
        self,
        repo_file: RepoFile,
        file_symbols: FileSymbols
    ) -> List[ASTCodeChunk]:
        """
        Create chunks based on AST symbol boundaries.
        """
        chunks = []
        content_lines = repo_file.content.split('\n')
        total_lines = len(content_lines)
        
        # Separate top-level symbols from nested ones
        top_level_symbols = [s for s in file_symbols.symbols if s.parent is None]
        
        # Sort symbols by line number
        top_level_symbols.sort(key=lambda s: s.line_start)
        
        # Track which lines are covered by symbols
        covered_lines = set()
        for symbol in file_symbols.symbols:
            for line in range(symbol.line_start, symbol.line_end + 1):
                covered_lines.add(line)
        
        # 1. Create header chunk (imports, globals before first symbol)
        if top_level_symbols:
            first_symbol_line = min(s.line_start for s in top_level_symbols)
            if first_symbol_line > 1:
                header_chunk = self._create_header_chunk(
                    repo_file, content_lines, first_symbol_line - 1, file_symbols.imports
                )
                if header_chunk:
                    chunks.append(header_chunk)
        
        # 2. Create chunks for each top-level symbol
        for symbol in top_level_symbols:
            symbol_chunks = self._chunk_symbol(repo_file, content_lines, symbol, file_symbols)
            chunks.extend(symbol_chunks)
        
        # 3. Handle any uncovered code (globals between symbols, etc.)
        uncovered_chunks = self._chunk_uncovered_lines(
            repo_file, content_lines, covered_lines, top_level_symbols
        )
        chunks.extend(uncovered_chunks)
        
        # Sort by line number and assign chunk indices
        chunks.sort(key=lambda c: c.start_line)
        for i, chunk in enumerate(chunks):
            chunk.chunk_index = i
        
        return chunks
    
    def _create_header_chunk(
        self,
        repo_file: RepoFile,
        content_lines: List[str],
        end_line: int,
        imports: List[str]
    ) -> Optional[ASTCodeChunk]:
        """Create a chunk for the file header (imports, module docstring, globals)."""
        header_content = '\n'.join(content_lines[:end_line])
        
        if len(header_content.strip()) < MIN_SYMBOL_CHUNK_SIZE:
            return None
        
        return ASTCodeChunk(
            content=header_content,
            file_path=repo_file.path,
            language=repo_file.language,
            start_line=1,
            end_line=end_line,
            chunk_index=0,
            symbol_name="__header__",
            symbol_type="header",
            node_id=ASTCodeChunk.generate_node_id("header", repo_file.path, "__header__"),
            imports=imports
        )
    
    def _chunk_symbol(
        self,
        repo_file: RepoFile,
        content_lines: List[str],
        symbol: Symbol,
        file_symbols: FileSymbols
    ) -> List[ASTCodeChunk]:
        """
        Create chunk(s) for a single symbol.
        
        If the symbol is too large, split it intelligently.
        """
        # Extract content for this symbol (1-indexed to 0-indexed)
        start_idx = symbol.line_start - 1
        end_idx = symbol.line_end  # inclusive end, so no -1 needed for slice
        symbol_content = '\n'.join(content_lines[start_idx:end_idx])
        
        # Determine symbol type string
        symbol_type_str = self._get_symbol_type_str(symbol)
        
        # Check if we need to split
        if len(symbol_content) <= MAX_CHUNK_SIZE:
            # Single chunk for this symbol
            return [ASTCodeChunk(
                content=symbol_content,
                file_path=repo_file.path,
                language=repo_file.language,
                start_line=symbol.line_start,
                end_line=symbol.line_end,
                chunk_index=0,
                symbol_name=symbol.name,
                symbol_type=symbol_type_str,
                parent_symbol=symbol.parent,
                signature=symbol.signature,
                node_id=ASTCodeChunk.generate_node_id(symbol_type_str, repo_file.path, symbol.name),
                imports=symbol.imports
            )]
        
        # Symbol is too large - split it intelligently
        return self._split_large_symbol(
            repo_file, content_lines, symbol, symbol_type_str, file_symbols
        )
    
    def _split_large_symbol(
        self,
        repo_file: RepoFile,
        content_lines: List[str],
        symbol: Symbol,
        symbol_type_str: str,
        file_symbols: FileSymbols
    ) -> List[ASTCodeChunk]:
        """
        Split a large symbol into multiple chunks at logical boundaries.
        
        For classes: Split by method boundaries
        For functions: Split at blank lines or control flow blocks
        """
        chunks = []
        start_idx = symbol.line_start - 1
        end_idx = symbol.line_end
        
        if symbol.symbol_type == SymbolType.CLASS:
            # For classes, find nested methods and create separate chunks
            nested_methods = [
                s for s in file_symbols.symbols
                if s.parent == symbol.name and s.symbol_type == SymbolType.METHOD
            ]
            
            if nested_methods:
                nested_methods.sort(key=lambda m: m.line_start)
                
                # Create a header chunk for the class definition
                first_method_line = nested_methods[0].line_start
                class_header_end = first_method_line - 1
                
                if class_header_end > symbol.line_start:
                    header_content = '\n'.join(content_lines[start_idx:class_header_end - 1])
                    if len(header_content.strip()) >= MIN_SYMBOL_CHUNK_SIZE:
                        chunks.append(ASTCodeChunk(
                            content=header_content,
                            file_path=repo_file.path,
                            language=repo_file.language,
                            start_line=symbol.line_start,
                            end_line=class_header_end - 1,
                            chunk_index=0,
                            symbol_name=f"{symbol.name}.__class_header__",
                            symbol_type="class_header",
                            parent_symbol=None,
                            signature=symbol.signature,
                            node_id=ASTCodeChunk.generate_node_id("class", repo_file.path, symbol.name),
                        ))
                
                # Create chunks for each method
                for method in nested_methods:
                    method_chunks = self._chunk_symbol(
                        repo_file, content_lines, method, file_symbols
                    )
                    chunks.extend(method_chunks)
                
                return chunks
        
        # For functions or classes without parsed methods: split at logical boundaries
        return self._split_at_boundaries(
            repo_file, content_lines, symbol, symbol_type_str, start_idx, end_idx
        )
    
    def _split_at_boundaries(
        self,
        repo_file: RepoFile,
        content_lines: List[str],
        symbol: Symbol,
        symbol_type_str: str,
        start_idx: int,
        end_idx: int
    ) -> List[ASTCodeChunk]:
        """
        Split content at logical boundaries (blank lines, control structures).
        """
        chunks = []
        current_start = start_idx
        current_content = []
        current_size = 0
        part_num = 0
        
        for i in range(start_idx, end_idx):
            line = content_lines[i]
            line_size = len(line) + 1  # +1 for newline
            
            # Check if adding this line would exceed max size
            if current_size + line_size > MAX_CHUNK_SIZE and current_content:
                # Try to find a good split point (blank line or reduced indent)
                split_point = self._find_split_point(current_content)
                
                if split_point > 0:
                    # Split at the found point
                    chunk_content = '\n'.join(current_content[:split_point])
                    chunks.append(self._create_part_chunk(
                        repo_file, chunk_content, symbol, symbol_type_str,
                        current_start + 1, current_start + split_point, part_num
                    ))
                    part_num += 1
                    
                    # Keep remaining content
                    current_content = current_content[split_point:]
                    current_start = current_start + split_point
                    current_size = sum(len(l) + 1 for l in current_content)
                else:
                    # No good split point, just split here
                    chunk_content = '\n'.join(current_content)
                    chunks.append(self._create_part_chunk(
                        repo_file, chunk_content, symbol, symbol_type_str,
                        current_start + 1, current_start + len(current_content), part_num
                    ))
                    part_num += 1
                    current_content = []
                    current_start = i
                    current_size = 0
            
            current_content.append(line)
            current_size += line_size
        
        # Don't forget the last chunk
        if current_content:
            chunk_content = '\n'.join(current_content)
            if len(chunk_content.strip()) >= MIN_SYMBOL_CHUNK_SIZE:
                chunks.append(self._create_part_chunk(
                    repo_file, chunk_content, symbol, symbol_type_str,
                    current_start + 1, current_start + len(current_content), part_num
                ))
        
        return chunks
    
    def _find_split_point(self, lines: List[str]) -> int:
        """
        Find a good point to split a list of lines.
        
        Prefers blank lines, then lines with reduced indentation.
        Searches from the middle outward.
        """
        if len(lines) < 4:
            return 0
        
        mid = len(lines) // 2
        search_range = len(lines) // 3  # Search within middle third
        
        # Look for blank lines near the middle
        for offset in range(search_range):
            for idx in [mid + offset, mid - offset]:
                if 0 < idx < len(lines):
                    if not lines[idx].strip():
                        return idx
        
        # Look for lines with reduced indentation (new block)
        for offset in range(search_range):
            for idx in [mid + offset, mid - offset]:
                if 1 < idx < len(lines) - 1:
                    curr_indent = len(lines[idx]) - len(lines[idx].lstrip())
                    prev_indent = len(lines[idx-1]) - len(lines[idx-1].lstrip())
                    if curr_indent < prev_indent and lines[idx].strip():
                        return idx
        
        return mid  # Fallback to middle
    
    def _create_part_chunk(
        self,
        repo_file: RepoFile,
        content: str,
        symbol: Symbol,
        symbol_type_str: str,
        start_line: int,
        end_line: int,
        part_num: int
    ) -> ASTCodeChunk:
        """Create a chunk for part of a split symbol."""
        return ASTCodeChunk(
            content=content,
            file_path=repo_file.path,
            language=repo_file.language,
            start_line=start_line,
            end_line=end_line,
            chunk_index=0,
            symbol_name=f"{symbol.name}.__part{part_num}__",
            symbol_type=symbol_type_str,
            parent_symbol=symbol.parent,
            signature=symbol.signature if part_num == 0 else None,
            node_id=ASTCodeChunk.generate_node_id(
                symbol_type_str, repo_file.path, f"{symbol.name}.__part{part_num}__"
            ),
        )
    
    def _chunk_uncovered_lines(
        self,
        repo_file: RepoFile,
        content_lines: List[str],
        covered_lines: set,
        top_level_symbols: List[Symbol]
    ) -> List[ASTCodeChunk]:
        """
        Create chunks for any lines not covered by symbols.
        
        This handles global code, decorators not attached to functions, etc.
        """
        chunks = []
        total_lines = len(content_lines)
        
        # Find contiguous uncovered regions
        uncovered_regions = []
        region_start = None
        
        for line_num in range(1, total_lines + 1):
            if line_num not in covered_lines:
                if region_start is None:
                    region_start = line_num
            else:
                if region_start is not None:
                    uncovered_regions.append((region_start, line_num - 1))
                    region_start = None
        
        # Don't forget the last region
        if region_start is not None:
            uncovered_regions.append((region_start, total_lines))
        
        # Create chunks for significant uncovered regions
        for start, end in uncovered_regions:
            # Skip regions already handled by header chunk
            if top_level_symbols:
                first_symbol_line = min(s.line_start for s in top_level_symbols)
                if end < first_symbol_line:
                    continue
            
            content = '\n'.join(content_lines[start - 1:end])
            if len(content.strip()) >= MIN_SYMBOL_CHUNK_SIZE:
                chunks.append(ASTCodeChunk(
                    content=content,
                    file_path=repo_file.path,
                    language=repo_file.language,
                    start_line=start,
                    end_line=end,
                    chunk_index=0,
                    symbol_name="__global__",
                    symbol_type="global",
                    node_id=ASTCodeChunk.generate_node_id("global", repo_file.path, f"__global_{start}__"),
                ))
        
        return chunks
    
    def _get_symbol_type_str(self, symbol: Symbol) -> str:
        """Convert SymbolType enum to string."""
        return symbol.symbol_type.value if symbol.symbol_type else "unknown"
    
    def _fallback_chunk(self, repo_file: RepoFile) -> List[ASTCodeChunk]:
        """
        Fallback to simple line-based chunking when AST parsing fails.
        """
        from .chunker import chunk_file as legacy_chunk_file
        
        legacy_chunks = legacy_chunk_file(
            repo_file,
            chunk_size=FALLBACK_CHUNK_SIZE,
            chunk_overlap=FALLBACK_OVERLAP
        )
        
        # Convert to ASTCodeChunk
        return [
            ASTCodeChunk(
                content=chunk.content,
                file_path=chunk.file_path,
                language=chunk.language,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                chunk_index=chunk.chunk_index,
                symbol_name=None,
                symbol_type="fallback",
                node_id=ASTCodeChunk.generate_node_id(
                    "chunk", chunk.file_path, f"__chunk_{chunk.chunk_index}__"
                ),
            )
            for chunk in legacy_chunks
        ]
    
    def chunk_repository(
        self,
        repo_files: List[RepoFile],
        progress_callback=None
    ) -> List[ASTCodeChunk]:
        """
        Chunk all files in a repository using AST-based boundaries.
        
        Args:
            repo_files: List of repository files
            progress_callback: Optional async callback for progress updates
            
        Returns:
            List of all ASTCodeChunk objects
        """
        all_chunks = []
        
        for i, repo_file in enumerate(repo_files):
            try:
                file_chunks = self.chunk_file(repo_file)
                all_chunks.extend(file_chunks)
                
                if progress_callback:
                    progress_callback(
                        f"AST Chunked {i + 1}/{len(repo_files)}: {repo_file.path} "
                        f"({len(file_chunks)} chunks)"
                    )
            except Exception as e:
                logger.warning(f"Error chunking {repo_file.path}: {e}")
                # Try fallback chunking
                fallback = self._fallback_chunk(repo_file)
                all_chunks.extend(fallback)
        
        return all_chunks
