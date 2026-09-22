"""
Flask framework extractor.

Extracts routes, blueprints, and other Flask-specific symbols.
"""

import re
from typing import List, Dict

from ..base import FrameworkExtractor
from ..symbols import FrameworkSymbol, FrameworkSymbolType, FrameworkInfo


class FlaskExtractor(FrameworkExtractor):
    """Extracts Flask-specific symbols."""
    
    FRAMEWORK_NAME = "flask"
    FRAMEWORK_LANGUAGE = "python"
    
    FILE_PATTERNS = [
        "*.py",
        "app/*.py",
        "*/routes.py",
        "*/views.py",
    ]
    
    # Route decorator pattern
    ROUTE_PATTERN = re.compile(
        r"@(?P<app>\w+)\.route\s*\(\s*"
        r"['\"](?P<url>[^'\"]+)['\"]"
        r"(?:\s*,\s*methods\s*=\s*\[(?P<methods>[^\]]+)\])?"
        r"[^)]*\)"
        r"\s*(?:@\w+\([^)]*\)\s*)*"  # Additional decorators
        r"(?:async\s+)?def\s+(?P<name>\w+)",
        re.MULTILINE | re.DOTALL
    )
    
    # Blueprint definition
    BLUEPRINT_PATTERN = re.compile(
        r"(?P<name>\w+)\s*=\s*Blueprint\s*\(\s*"
        r"['\"](?P<bp_name>[^'\"]+)['\"]",
        re.MULTILINE
    )
    
    # Blueprint route
    BP_ROUTE_PATTERN = re.compile(
        r"@(?P<bp>\w+)\.route\s*\(\s*"
        r"['\"](?P<url>[^'\"]+)['\"]"
        r"(?:\s*,\s*methods\s*=\s*\[(?P<methods>[^\]]+)\])?"
        r"[^)]*\)"
        r"\s*(?:@\w+\([^)]*\)\s*)*"
        r"(?:async\s+)?def\s+(?P<name>\w+)",
        re.MULTILINE | re.DOTALL
    )
    
    # Login required decorator (auth indicator)
    LOGIN_REQUIRED_PATTERN = re.compile(
        r"@login_required\s*(?:\([^)]*\))?\s*"
        r"(?:@\w+\([^)]*\)\s*)*"
        r"(?:async\s+)?def\s+(?P<name>\w+)",
        re.MULTILINE
    )
    
    def extract(
        self,
        file_path: str,
        content: str,
        framework_info: FrameworkInfo
    ) -> List[FrameworkSymbol]:
        """Extract Flask symbols from a file."""
        symbols = []
        
        # Check if this file has Flask imports
        if 'flask' not in content.lower() and '@' not in content:
            return symbols
        
        # Extract routes
        symbols.extend(self._extract_routes(file_path, content))
        
        # Extract blueprints
        symbols.extend(self._extract_blueprints(file_path, content))
        
        return symbols
    
    def _extract_routes(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract Flask routes."""
        symbols = []
        
        for match in self.ROUTE_PATTERN.finditer(content):
            url = match.group('url')
            name = match.group('name')
            methods_str = match.group('methods') or "'GET'"
            
            # Parse methods
            methods = [m.strip().strip("'\"").upper() 
                      for m in methods_str.split(',')]
            
            line_start = content[:match.start()].count('\n') + 1
            line_end = content[:match.end()].count('\n') + 1
            
            # Check if requires auth
            requires_auth = '@login_required' in content[max(0, match.start()-100):match.start()]
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.ROUTE,
                file_path=file_path,
                line_start=line_start,
                line_end=line_end,
                http_methods=methods,
                url_pattern=url,
                handler=name,
                metadata={"requires_auth": requires_auth}
            ))
        
        return symbols
    
    def _extract_blueprints(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract Flask blueprints."""
        symbols = []
        
        for match in self.BLUEPRINT_PATTERN.finditer(content):
            var_name = match.group('name')
            bp_name = match.group('bp_name')
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=bp_name,
                symbol_type=FrameworkSymbolType.ROUTE_GROUP,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
                metadata={"variable_name": var_name}
            ))
        
        return symbols
