"""
Express.js framework extractor.

Extracts routes, middleware, and other Express-specific symbols.
"""

import re
from typing import List, Dict

from ..base import FrameworkExtractor
from ..symbols import FrameworkSymbol, FrameworkSymbolType, FrameworkInfo


class ExpressExtractor(FrameworkExtractor):
    """Extracts Express.js-specific symbols."""
    
    FRAMEWORK_NAME = "express"
    FRAMEWORK_LANGUAGE = "javascript"
    
    FILE_PATTERNS = [
        "*.js",
        "*.ts",
        "routes/*.js",
        "routes/*.ts",
        "controllers/*.js",
        "controllers/*.ts",
        "middleware/*.js",
        "middleware/*.ts",
    ]
    
    # Route patterns
    ROUTE_PATTERN = re.compile(
        r"(?P<router>app|router|\w+)\.(get|post|put|delete|patch|all|use)\s*\(\s*"
        r"['\"](?P<url>[^'\"]+)['\"]"
        r"(?:\s*,\s*(?P<handlers>[^;]+))?"
        r"\s*\)",
        re.MULTILINE
    )
    
    # Router definition
    ROUTER_PATTERN = re.compile(
        r"(?:const|let|var)\s+(?P<name>\w+)\s*=\s*(?:express\.)?Router\s*\(\s*\)",
        re.MULTILINE
    )
    
    # Middleware use
    MIDDLEWARE_USE_PATTERN = re.compile(
        r"(?:app|router)\s*\.\s*use\s*\(\s*(?P<middleware>[^)]+)\s*\)",
        re.MULTILINE
    )
    
    # Controller function
    CONTROLLER_PATTERN = re.compile(
        r"(?:exports\.)?(?P<name>\w+)\s*=\s*(?:async\s*)?\(\s*req\s*,\s*res",
        re.MULTILINE
    )
    
    # Module exports for controller
    MODULE_EXPORTS_PATTERN = re.compile(
        r"module\.exports\s*=\s*\{(?P<exports>[^}]+)\}",
        re.MULTILINE
    )
    
    def extract(
        self,
        file_path: str,
        content: str,
        framework_info: FrameworkInfo
    ) -> List[FrameworkSymbol]:
        """Extract Express symbols from a file."""
        symbols = []
        path_lower = file_path.lower().replace("\\", "/")
        
        # Extract routes
        symbols.extend(self._extract_routes(file_path, content))
        
        # Extract routers
        symbols.extend(self._extract_routers(file_path, content))
        
        # Extract controllers
        if "/controllers/" in path_lower:
            symbols.extend(self._extract_controllers(file_path, content))
        
        # Extract middleware
        if "/middleware/" in path_lower:
            symbols.extend(self._extract_middleware(file_path, content))
        
        return symbols
    
    def _extract_routes(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract Express routes."""
        symbols = []
        
        for match in self.ROUTE_PATTERN.finditer(content):
            method = match.group(2).upper()
            url = match.group('url')
            handlers = match.group('handlers') or ""
            
            # Skip middleware-only .use() calls without a path
            if method == "USE" and not url.startswith('/'):
                continue
            
            line_start = content[:match.start()].count('\n') + 1
            line_end = content[:match.end()].count('\n') + 1
            
            # Try to extract handler name
            handler = "anonymous"
            handler_match = re.search(r'(\w+)(?:\.(\w+))?', handlers)
            if handler_match:
                handler = handler_match.group(0)
            
            # Extract middleware from handler chain
            middleware = []
            middleware_matches = re.findall(r'(\w+Middleware|\w+Auth|\w+Validator)', handlers)
            middleware.extend(middleware_matches)
            
            symbols.append(self._create_symbol(
                name=url,
                symbol_type=FrameworkSymbolType.ROUTE,
                file_path=file_path,
                line_start=line_start,
                line_end=line_end,
                http_methods=[method] if method != "ALL" else ["ANY"],
                url_pattern=url,
                handler=handler,
                middleware=middleware,
            ))
        
        return symbols
    
    def _extract_routers(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract Express routers."""
        symbols = []
        
        for match in self.ROUTER_PATTERN.finditer(content):
            name = match.group('name')
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.ROUTE_GROUP,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
            ))
        
        return symbols
    
    def _extract_controllers(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract Express controllers."""
        symbols = []
        
        for match in self.CONTROLLER_PATTERN.finditer(content):
            name = match.group('name')
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.HANDLER,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
            ))
        
        return symbols
    
    def _extract_middleware(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract Express middleware."""
        symbols = []
        
        # Look for middleware pattern: (req, res, next) =>
        middleware_pattern = re.compile(
            r"(?:const|let|var|exports\.)\s*(?P<name>\w+)\s*=\s*"
            r"(?:async\s*)?\(?(?:req|request)\s*,\s*(?:res|response)\s*,\s*next",
            re.MULTILINE
        )
        
        for match in middleware_pattern.finditer(content):
            name = match.group('name')
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.MIDDLEWARE,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
            ))
        
        return symbols
