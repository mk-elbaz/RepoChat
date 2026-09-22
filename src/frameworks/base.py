"""
Abstract base classes for framework extractors.

Each framework extractor knows how to:
1. Parse framework-specific files (routes, controllers, etc.)
2. Extract framework symbols (routes, middleware, services)
3. Resolve relationships between symbols
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Any
import re
import logging

from .symbols import FrameworkSymbol, FrameworkSymbolType, FrameworkInfo

logger = logging.getLogger(__name__)


class FrameworkExtractor(ABC):
    """
    Abstract base class for all framework-specific extractors.
    """
    
    # Framework identifier (override in subclass)
    FRAMEWORK_NAME: str = "unknown"
    FRAMEWORK_LANGUAGE: str = "unknown"
    
    # File patterns this extractor cares about (override in subclass)
    FILE_PATTERNS: List[str] = []
    
    def __init__(self, tree_sitter_parser=None):
        """
        Initialize extractor with optional tree-sitter parser.
        
        Args:
            tree_sitter_parser: MultiLanguageParser instance for AST parsing
        """
        self.parser = tree_sitter_parser
    
    @abstractmethod
    def extract(
        self,
        file_path: str,
        content: str,
        framework_info: FrameworkInfo
    ) -> List[FrameworkSymbol]:
        """
        Extract framework symbols from a single file.
        
        Args:
            file_path: Path to the file
            content: File content
            framework_info: Detected framework information
        
        Returns:
            List of extracted FrameworkSymbol objects
        """
        pass
    
    def should_process_file(self, file_path: str) -> bool:
        """
        Check if this extractor should process a file.
        
        Default implementation uses FILE_PATTERNS.
        Override for custom logic.
        """
        import fnmatch
        norm_path = file_path.replace("\\", "/").lower()
        return any(
            fnmatch.fnmatch(norm_path, pattern.lower()) or
            fnmatch.fnmatch(norm_path, f"*/{pattern.lower()}")
            for pattern in self.FILE_PATTERNS
        )
    
    def post_process(
        self,
        symbols: List[FrameworkSymbol],
        all_files: Dict[str, str]
    ) -> List[FrameworkSymbol]:
        """
        Post-process extracted symbols (resolve references, etc.).
        
        Override for framework-specific relationship resolution.
        """
        return symbols
    
    # ======================== HELPER METHODS ========================
    
    def _create_symbol(
        self,
        name: str,
        symbol_type: FrameworkSymbolType,
        file_path: str,
        line_start: int,
        line_end: int,
        **kwargs
    ) -> FrameworkSymbol:
        """Helper to create a FrameworkSymbol with common fields."""
        return FrameworkSymbol(
            name=name,
            symbol_type=symbol_type,
            framework=self.FRAMEWORK_NAME,
            file_path=file_path,
            line_start=line_start,
            line_end=line_end,
            **kwargs
        )
    
    def _extract_with_regex(
        self,
        content: str,
        pattern: str,
        symbol_type: FrameworkSymbolType,
        file_path: str,
        **extra_kwargs
    ) -> List[FrameworkSymbol]:
        """
        Fallback extraction using regex patterns.
        
        Useful for quick prototyping or when tree-sitter isn't available.
        """
        symbols = []
        
        for match in re.finditer(pattern, content, re.MULTILINE):
            line_start = content[:match.start()].count('\n') + 1
            line_end = content[:match.end()].count('\n') + 1
            
            # Extract named groups if present
            groups = match.groupdict()
            name = groups.get('name', match.group(0)[:50])
            
            symbol_kwargs = {
                "url_pattern": groups.get('url'),
                "handler": groups.get('handler'),
            }
            symbol_kwargs.update(extra_kwargs)
            
            # Handle http_methods
            method = groups.get('method')
            if method:
                symbol_kwargs["http_methods"] = [method.upper()]
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=symbol_type,
                file_path=file_path,
                line_start=line_start,
                line_end=line_end,
                **symbol_kwargs
            ))
        
        return symbols
    
    def _get_line_number(self, content: str, position: int) -> int:
        """Get line number for a character position."""
        return content[:position].count('\n') + 1


class RegexExtractor(FrameworkExtractor):
    """
    Base class for extractors that primarily use regex patterns.
    
    Subclasses define patterns in EXTRACTION_PATTERNS.
    """
    
    # Override in subclass: dict of pattern_name -> (regex, FrameworkSymbolType)
    EXTRACTION_PATTERNS: Dict[str, tuple] = {}
    
    def extract(
        self,
        file_path: str,
        content: str,
        framework_info: FrameworkInfo
    ) -> List[FrameworkSymbol]:
        """Extract using regex patterns."""
        symbols = []
        
        for pattern_name, (regex, symbol_type) in self.EXTRACTION_PATTERNS.items():
            pattern_symbols = self._extract_with_regex(
                content=content,
                pattern=regex,
                symbol_type=symbol_type,
                file_path=file_path
            )
            symbols.extend(pattern_symbols)
        
        return symbols
