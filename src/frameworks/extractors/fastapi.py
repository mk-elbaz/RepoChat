"""
FastAPI framework extractor.

Extracts routes, dependencies, and other FastAPI-specific symbols.
"""

import re
from typing import List, Dict

from ..base import FrameworkExtractor
from ..symbols import FrameworkSymbol, FrameworkSymbolType, FrameworkInfo


class FastAPIExtractor(FrameworkExtractor):
    """Extracts FastAPI-specific symbols."""
    
    FRAMEWORK_NAME = "fastapi"
    FRAMEWORK_LANGUAGE = "python"
    
    FILE_PATTERNS = [
        "*.py",
        "*/routers/*.py",
        "*/routes/*.py",
        "*/api/*.py",
    ]
    
    # Route decorator patterns
    ROUTE_PATTERN = re.compile(
        r"@(?P<router>\w+)\.(get|post|put|delete|patch|options|head)\s*\(\s*"
        r"['\"](?P<url>[^'\"]+)['\"]"
        r"[^)]*\)"
        r"\s*(?:@\w+\([^)]*\)\s*)*"
        r"(?:async\s+)?def\s+(?P<name>\w+)",
        re.MULTILINE | re.DOTALL
    )
    
    # APIRouter definition
    ROUTER_PATTERN = re.compile(
        r"(?P<name>\w+)\s*=\s*APIRouter\s*\("
        r"(?:\s*prefix\s*=\s*['\"](?P<prefix>[^'\"]+)['\"])?"
        r"(?:\s*,\s*tags\s*=\s*\[(?P<tags>[^\]]+)\])?",
        re.MULTILINE
    )
    
    # Dependency injection
    DEPENDS_PATTERN = re.compile(
        r"Depends\s*\(\s*(?P<dep>\w+)\s*\)",
        re.MULTILINE
    )
    
    # Pydantic model
    PYDANTIC_MODEL_PATTERN = re.compile(
        r"class\s+(?P<name>\w+)\s*\(\s*(?:pydantic\.)?BaseModel\s*\)",
        re.MULTILINE
    )
    
    def extract(
        self,
        file_path: str,
        content: str,
        framework_info: FrameworkInfo
    ) -> List[FrameworkSymbol]:
        """Extract FastAPI symbols from a file."""
        symbols = []
        
        # Check if this file has FastAPI imports
        if 'fastapi' not in content.lower() and 'APIRouter' not in content:
            return symbols
        
        # Extract routes
        symbols.extend(self._extract_routes(file_path, content))
        
        # Extract routers
        symbols.extend(self._extract_routers(file_path, content))
        
        # Extract Pydantic models (schemas)
        symbols.extend(self._extract_schemas(file_path, content))
        
        # Extract dependencies
        symbols.extend(self._extract_dependencies(file_path, content))
        
        return symbols
    
    def _extract_routes(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract FastAPI routes."""
        symbols = []
        
        for match in self.ROUTE_PATTERN.finditer(content):
            method = match.group(2).upper()
            url = match.group('url')
            name = match.group('name')
            
            line_start = content[:match.start()].count('\n') + 1
            line_end = content[:match.end()].count('\n') + 1
            
            # Extract dependencies from function signature
            func_start = content.find(f"def {name}", match.start())
            if func_start != -1:
                func_end = content.find(":", func_start)
                if func_end != -1:
                    func_sig = content[func_start:func_end]
                    deps = self.DEPENDS_PATTERN.findall(func_sig)
                else:
                    deps = []
            else:
                deps = []
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.ROUTE,
                file_path=file_path,
                line_start=line_start,
                line_end=line_end,
                http_methods=[method],
                url_pattern=url,
                handler=name,
                dependencies=deps,
            ))
        
        return symbols
    
    def _extract_routers(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract FastAPI routers."""
        symbols = []
        
        for match in self.ROUTER_PATTERN.finditer(content):
            name = match.group('name')
            prefix = match.group('prefix') or ""
            tags = match.group('tags') or ""
            
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.ROUTE_GROUP,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
                url_pattern=prefix,
                metadata={"tags": tags}
            ))
        
        return symbols
    
    def _extract_schemas(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract Pydantic schemas."""
        symbols = []
        
        for match in self.PYDANTIC_MODEL_PATTERN.finditer(content):
            name = match.group('name')
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.SCHEMA,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
            ))
        
        return symbols
    
    def _extract_dependencies(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract dependency functions."""
        symbols = []
        
        # Find functions used in Depends()
        deps_used = set(self.DEPENDS_PATTERN.findall(content))
        
        # Find function definitions that match
        for dep_name in deps_used:
            func_pattern = re.compile(
                rf"(?:async\s+)?def\s+{dep_name}\s*\(",
                re.MULTILINE
            )
            match = func_pattern.search(content)
            if match:
                line_start = content[:match.start()].count('\n') + 1
                
                symbols.append(self._create_symbol(
                    name=dep_name,
                    symbol_type=FrameworkSymbolType.INJECTABLE,
                    file_path=file_path,
                    line_start=line_start,
                    line_end=line_start,
                ))
        
        return symbols
