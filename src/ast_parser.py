"""
AST Parser Module - Multi-language code parsing using tree-sitter.

Extracts structural symbols (functions, classes, imports) from source code
to build a "Repo Map" for LLM-based code navigation.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class SymbolType(Enum):
    """Types of symbols that can be extracted from code."""
    FUNCTION = "function"
    CLASS = "class"
    METHOD = "method"
    INTERFACE = "interface"
    STRUCT = "struct"
    IMPORT = "import"
    MODULE = "module"
    TRAIT = "trait"
    ENUM = "enum"


@dataclass
class Symbol:
    """Represents a code symbol extracted from AST."""
    name: str
    symbol_type: SymbolType
    file_path: str
    line_start: int
    line_end: int
    signature: str = ""  # Function signature with args/types
    docstring: str = ""  # Associated documentation
    parent: Optional[str] = None  # Parent class/module name
    children: List[str] = field(default_factory=list)  # Nested symbols
    imports: List[str] = field(default_factory=list)  # What this symbol imports/uses


@dataclass
class FileSymbols:
    """All symbols extracted from a single file."""
    file_path: str
    language: str
    symbols: List[Symbol] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)  # Top-level imports
    parse_error: Optional[str] = None


# Node type mappings for each language
# Maps our abstract symbol types to tree-sitter node types
NODE_TYPE_MAPPING: Dict[str, Dict[str, List[str]]] = {
    "python": {
        "function": ["function_definition"],
        "class": ["class_definition"],
        "import": ["import_statement", "import_from_statement"],
    },
    "javascript": {
        "function": ["function_declaration", "function_expression", "arrow_function", "method_definition"],
        "class": ["class_declaration", "class"],
        "import": ["import_statement"],
    },
    "typescript": {
        "function": ["function_declaration", "function_expression", "arrow_function", "method_definition"],
        "class": ["class_declaration", "class", "interface_declaration"],
        "import": ["import_statement"],
    },
    "java": {
        "function": ["method_declaration", "constructor_declaration"],
        "class": ["class_declaration", "interface_declaration", "enum_declaration"],
        "import": ["import_declaration"],
    },
    "go": {
        "function": ["function_declaration", "method_declaration"],
        "class": ["type_declaration"],  # structs
        "import": ["import_declaration"],
    },
    "rust": {
        "function": ["function_item"],
        "class": ["struct_item", "enum_item", "impl_item", "trait_item"],
        "import": ["use_declaration"],
    },
    "ruby": {
        "function": ["method", "singleton_method"],
        "class": ["class", "module", "singleton_class"],
        "import": [],  # Ruby uses method calls for require
    },
    "php": {
        "function": ["function_definition", "method_declaration"],
        "class": ["class_declaration", "interface_declaration", "trait_declaration"],
        "import": ["namespace_use_declaration"],
    },
    "c": {
        "function": ["function_definition"],
        "class": ["struct_specifier"],
        "import": ["preproc_include"],
    },
    "cpp": {
        "function": ["function_definition"],
        "class": ["class_specifier", "struct_specifier"],
        "import": ["preproc_include", "using_declaration"],
    },
    "csharp": {
        "function": ["method_declaration", "constructor_declaration"],
        "class": ["class_declaration", "interface_declaration", "struct_declaration"],
        "import": ["using_directive"],
    },
    "kotlin": {
        "function": ["function_declaration"],
        "class": ["class_declaration", "object_declaration", "interface_declaration"],
        "import": ["import_list", "import_header"],
    },
    "scala": {
        "function": ["function_definition"],
        "class": ["class_definition", "object_definition", "trait_definition"],
        "import": ["import_declaration"],
    },
}

# Field names for extracting symbol names by language
NAME_FIELD_MAPPING: Dict[str, Dict[str, str]] = {
    "python": {"function": "name", "class": "name"},
    "javascript": {"function": "name", "class": "name"},
    "typescript": {"function": "name", "class": "name"},
    "java": {"function": "name", "class": "name"},
    "go": {"function": "name", "class": "name"},
    "rust": {"function": "name", "class": "name"},
    "ruby": {"function": "name", "class": "name"},
    "php": {"function": "name", "class": "name"},
    "c": {"function": "declarator", "class": "name"},
    "cpp": {"function": "declarator", "class": "name"},
    "csharp": {"function": "name", "class": "name"},
    "kotlin": {"function": "simple_identifier", "class": "simple_identifier"},
    "scala": {"function": "name", "class": "name"},
}


class MultiLanguageParser:
    """
    Multi-language AST parser using tree-sitter.
    
    Lazily loads language grammars on demand to minimize memory usage.
    Extracts function signatures, class definitions, imports, and docstrings.
    """
    
    def __init__(self):
        self._parsers: Dict[str, Any] = {}
        self._languages: Dict[str, Any] = {}
        
    def _get_parser(self, language: str) -> Optional[Any]:
        """Lazily load and cache parser for a language."""
        if language in self._parsers:
            return self._parsers[language]
        
        try:
            from tree_sitter import Language, Parser
            
            # Map language names to their tree-sitter module imports
            lang_module_map = {
                "python": ("tree_sitter_python", "language"),
                "javascript": ("tree_sitter_javascript", "language"),
                "typescript": ("tree_sitter_typescript", "language_typescript"),
                "tsx": ("tree_sitter_typescript", "language_tsx"),
                "java": ("tree_sitter_java", "language"),
                "go": ("tree_sitter_go", "language"),
                "rust": ("tree_sitter_rust", "language"),
                "ruby": ("tree_sitter_ruby", "language"),
                "php": ("tree_sitter_php", "language_php"),
                "c": ("tree_sitter_c", "language"),
                "cpp": ("tree_sitter_cpp", "language"),
                "csharp": ("tree_sitter_c_sharp", "language"),
                "kotlin": ("tree_sitter_kotlin", "language"),
                "scala": ("tree_sitter_scala", "language"),
            }
            
            if language not in lang_module_map:
                logger.debug(f"No tree-sitter grammar for language: {language}")
                return None
            
            module_name, func_name = lang_module_map[language]
            
            # Dynamic import of the language module
            import importlib
            lang_module = importlib.import_module(module_name)
            lang_func = getattr(lang_module, func_name)
            
            # Create Language and Parser
            lang = Language(lang_func())
            parser = Parser(lang)
            
            self._languages[language] = lang
            self._parsers[language] = parser
            
            logger.debug(f"Loaded tree-sitter parser for {language}")
            return parser
            
        except ImportError as e:
            logger.warning(f"Could not import tree-sitter grammar for {language}: {e}")
            return None
        except Exception as e:
            logger.warning(f"Error loading parser for {language}: {e}")
            return None
    
    def parse_file(self, file_path: str, content: str, language: str) -> FileSymbols:
        """
        Parse a file and extract all symbols.
        
        Args:
            file_path: Path to the file (for reference)
            content: Source code content
            language: Programming language name
            
        Returns:
            FileSymbols containing all extracted symbols
        """
        # Normalize language name
        language = language.lower().strip()
        
        # Handle TypeScript variants
        if language == "tsx":
            parser = self._get_parser("tsx")
        elif language == "typescript":
            parser = self._get_parser("typescript")
        else:
            parser = self._get_parser(language)
        
        if parser is None:
            return FileSymbols(
                file_path=file_path,
                language=language,
                parse_error=f"No parser available for {language}"
            )
        
        try:
            # Parse the source code
            code_bytes = content.encode('utf-8')
            tree = parser.parse(code_bytes)
            
            # Extract symbols
            symbols = []
            imports = []
            
            self._extract_symbols(
                node=tree.root_node,
                code_bytes=code_bytes,
                language=language,
                file_path=file_path,
                symbols=symbols,
                imports=imports,
                parent_name=None,
                depth=0
            )
            
            return FileSymbols(
                file_path=file_path,
                language=language,
                symbols=symbols,
                imports=imports
            )
            
        except Exception as e:
            logger.error(f"Error parsing {file_path}: {e}")
            return FileSymbols(
                file_path=file_path,
                language=language,
                parse_error=str(e)
            )
    
    def _extract_symbols(
        self,
        node: Any,
        code_bytes: bytes,
        language: str,
        file_path: str,
        symbols: List[Symbol],
        imports: List[str],
        parent_name: Optional[str],
        depth: int
    ) -> None:
        """Recursively extract symbols from AST nodes."""
        if depth > 50:  # Prevent infinite recursion
            return
        
        node_types = NODE_TYPE_MAPPING.get(language, {})
        
        # Check if this node is a function
        if node.type in node_types.get("function", []):
            symbol = self._extract_function_symbol(
                node, code_bytes, language, file_path, parent_name
            )
            if symbol:
                symbols.append(symbol)
                # For methods, don't recurse into children for more functions
                # but do process nested classes
                for child in node.children:
                    if child.type in node_types.get("class", []):
                        self._extract_symbols(
                            child, code_bytes, language, file_path,
                            symbols, imports, symbol.name, depth + 1
                        )
                return
        
        # Check if this node is a class
        if node.type in node_types.get("class", []):
            symbol = self._extract_class_symbol(
                node, code_bytes, language, file_path, parent_name
            )
            if symbol:
                symbols.append(symbol)
                # Extract methods within the class
                for child in node.children:
                    self._extract_symbols(
                        child, code_bytes, language, file_path,
                        symbols, imports, symbol.name, depth + 1
                    )
                return
        
        # Check if this node is an import
        if node.type in node_types.get("import", []):
            import_text = self._extract_import_text(node, code_bytes, language)
            if import_text:
                imports.append(import_text)
            return
        
        # Recurse into children
        for child in node.children:
            self._extract_symbols(
                child, code_bytes, language, file_path,
                symbols, imports, parent_name, depth + 1
            )
    
    def _extract_function_symbol(
        self,
        node: Any,
        code_bytes: bytes,
        language: str,
        file_path: str,
        parent_name: Optional[str]
    ) -> Optional[Symbol]:
        """Extract a function/method symbol from an AST node."""
        try:
            # Get function name
            name = self._get_node_name(node, language, "function", code_bytes)
            if not name:
                return None
            
            # Determine if it's a method (has parent class)
            symbol_type = SymbolType.METHOD if parent_name else SymbolType.FUNCTION
            
            # Extract signature (parameters)
            signature = self._extract_signature(node, code_bytes, language)
            
            # Extract docstring
            docstring = self._extract_docstring(node, code_bytes, language)
            
            return Symbol(
                name=name,
                symbol_type=symbol_type,
                file_path=file_path,
                line_start=node.start_point[0] + 1,  # 1-indexed
                line_end=node.end_point[0] + 1,
                signature=signature,
                docstring=docstring,
                parent=parent_name
            )
        except Exception as e:
            logger.debug(f"Error extracting function symbol: {e}")
            return None
    
    def _extract_class_symbol(
        self,
        node: Any,
        code_bytes: bytes,
        language: str,
        file_path: str,
        parent_name: Optional[str]
    ) -> Optional[Symbol]:
        """Extract a class/struct/interface symbol from an AST node."""
        try:
            name = self._get_node_name(node, language, "class", code_bytes)
            if not name:
                return None
            
            # Determine specific type based on node type
            symbol_type = SymbolType.CLASS
            if "interface" in node.type:
                symbol_type = SymbolType.INTERFACE
            elif "struct" in node.type:
                symbol_type = SymbolType.STRUCT
            elif "trait" in node.type:
                symbol_type = SymbolType.TRAIT
            elif "enum" in node.type:
                symbol_type = SymbolType.ENUM
            elif "module" in node.type:
                symbol_type = SymbolType.MODULE
            
            # Extract class signature (inheritance, implements)
            signature = self._extract_class_signature(node, code_bytes, language)
            
            # Extract docstring
            docstring = self._extract_docstring(node, code_bytes, language)
            
            return Symbol(
                name=name,
                symbol_type=symbol_type,
                file_path=file_path,
                line_start=node.start_point[0] + 1,
                line_end=node.end_point[0] + 1,
                signature=signature,
                docstring=docstring,
                parent=parent_name
            )
        except Exception as e:
            logger.debug(f"Error extracting class symbol: {e}")
            return None
    
    def _get_node_name(
        self,
        node: Any,
        language: str,
        symbol_kind: str,
        code_bytes: bytes
    ) -> Optional[str]:
        """Get the name of a symbol from its AST node."""
        field_name = NAME_FIELD_MAPPING.get(language, {}).get(symbol_kind, "name")
        
        # Try to get name by field
        name_node = node.child_by_field_name(field_name)
        if name_node:
            return code_bytes[name_node.start_byte:name_node.end_byte].decode('utf-8')
        
        # Fallback: search children for identifier nodes
        for child in node.children:
            if child.type in ("identifier", "name", "simple_identifier", "type_identifier"):
                return code_bytes[child.start_byte:child.end_byte].decode('utf-8')
        
        # Special handling for C/C++ declarators
        if field_name == "declarator":
            declarator = node.child_by_field_name("declarator")
            if declarator:
                # Navigate through pointer/reference declarators
                while declarator and declarator.type in ("pointer_declarator", "reference_declarator", "function_declarator"):
                    next_decl = declarator.child_by_field_name("declarator")
                    if next_decl:
                        declarator = next_decl
                    else:
                        break
                if declarator.type == "identifier":
                    return code_bytes[declarator.start_byte:declarator.end_byte].decode('utf-8')
                # Check children
                for child in declarator.children:
                    if child.type == "identifier":
                        return code_bytes[child.start_byte:child.end_byte].decode('utf-8')
        
        return None
    
    def _extract_signature(
        self,
        node: Any,
        code_bytes: bytes,
        language: str
    ) -> str:
        """Extract function signature (parameters and return type)."""
        parts = []
        
        # Get function name
        name = self._get_node_name(node, language, "function", code_bytes)
        if name:
            parts.append(name)
        
        # Get parameters
        params_node = node.child_by_field_name("parameters")
        if params_node:
            params_text = code_bytes[params_node.start_byte:params_node.end_byte].decode('utf-8')
            parts.append(params_text)
        else:
            # Search for parameter list
            for child in node.children:
                if child.type in ("parameters", "parameter_list", "formal_parameters", "function_parameters"):
                    params_text = code_bytes[child.start_byte:child.end_byte].decode('utf-8')
                    parts.append(params_text)
                    break
        
        # Get return type (if available)
        return_type = node.child_by_field_name("return_type")
        if return_type:
            return_text = code_bytes[return_type.start_byte:return_type.end_byte].decode('utf-8')
            parts.append(f"-> {return_text}")
        else:
            # Python type annotation
            returns = node.child_by_field_name("returns")
            if returns:
                return_text = code_bytes[returns.start_byte:returns.end_byte].decode('utf-8')
                parts.append(f"-> {return_text}")
        
        return " ".join(parts) if parts else ""
    
    def _extract_class_signature(
        self,
        node: Any,
        code_bytes: bytes,
        language: str
    ) -> str:
        """Extract class signature (name, inheritance, implementations)."""
        parts = []
        
        # Get class name
        name = self._get_node_name(node, language, "class", code_bytes)
        if name:
            parts.append(name)
        
        # Get superclass/extends
        superclass = node.child_by_field_name("superclass")
        if superclass:
            super_text = code_bytes[superclass.start_byte:superclass.end_byte].decode('utf-8')
            parts.append(f"extends {super_text}")
        
        # Check for argument_list (Python inheritance)
        for child in node.children:
            if child.type == "argument_list":
                args_text = code_bytes[child.start_byte:child.end_byte].decode('utf-8')
                parts.append(args_text)
                break
        
        # Get interfaces/implements
        interfaces = node.child_by_field_name("interfaces")
        if interfaces:
            impl_text = code_bytes[interfaces.start_byte:interfaces.end_byte].decode('utf-8')
            parts.append(f"implements {impl_text}")
        
        return " ".join(parts) if parts else name or ""
    
    def _extract_docstring(
        self,
        node: Any,
        code_bytes: bytes,
        language: str
    ) -> str:
        """Extract docstring/documentation comment for a symbol."""
        docstring = ""
        
        if language == "python":
            # Python: look for string expression as first statement in body
            body = node.child_by_field_name("body")
            if body and body.children:
                first_stmt = body.children[0]
                if first_stmt.type == "expression_statement":
                    for child in first_stmt.children:
                        if child.type == "string":
                            docstring = code_bytes[child.start_byte:child.end_byte].decode('utf-8')
                            # Clean up triple quotes
                            docstring = docstring.strip('"""').strip("'''").strip()
                            break
        else:
            # Other languages: look for comment node immediately before this node
            # Check previous sibling
            prev = node.prev_sibling
            while prev and prev.type in ("comment", "line_comment", "block_comment"):
                comment_text = code_bytes[prev.start_byte:prev.end_byte].decode('utf-8')
                # Clean up comment markers
                comment_text = comment_text.strip()
                for prefix in ("//", "/*", "*/", "/**", "*", "#", "///"):
                    comment_text = comment_text.replace(prefix, "").strip()
                if comment_text:
                    docstring = comment_text + ("\n" + docstring if docstring else "")
                prev = prev.prev_sibling
        
        # Truncate long docstrings
        if len(docstring) > 200:
            docstring = docstring[:197] + "..."
        
        return docstring.strip()
    
    def _extract_import_text(
        self,
        node: Any,
        code_bytes: bytes,
        language: str
    ) -> Optional[str]:
        """Extract import statement as text."""
        try:
            import_text = code_bytes[node.start_byte:node.end_byte].decode('utf-8')
            # Clean up and normalize
            import_text = import_text.strip()
            # Truncate very long imports
            if len(import_text) > 150:
                import_text = import_text[:147] + "..."
            return import_text
        except Exception:
            return None
    
    def get_supported_languages(self) -> List[str]:
        """Return list of supported languages."""
        return list(NODE_TYPE_MAPPING.keys())


# Convenience function for single file parsing
def parse_code(file_path: str, content: str, language: str) -> FileSymbols:
    """
    Parse a single file and extract symbols.
    
    Creates a new parser instance for each call - for batch processing,
    use MultiLanguageParser directly to benefit from parser caching.
    """
    parser = MultiLanguageParser()
    return parser.parse_file(file_path, content, language)
