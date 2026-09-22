"""
Laravel framework extractor.

Extracts routes, controllers, middleware, models, and other Laravel-specific symbols.
"""

import re
from typing import List, Dict

from ..base import FrameworkExtractor
from ..symbols import FrameworkSymbol, FrameworkSymbolType, FrameworkInfo


class LaravelExtractor(FrameworkExtractor):
    """
    Extracts Laravel-specific symbols: routes, controllers, middleware, models, etc.
    """
    
    FRAMEWORK_NAME = "laravel"
    FRAMEWORK_LANGUAGE = "php"
    
    FILE_PATTERNS = [
        "routes/*.php",
        "app/Http/Controllers/*.php",
        "app/Http/Controllers/**/*.php",
        "app/Http/Middleware/*.php",
        "app/Models/*.php",
        "app/Providers/*.php",
        "app/Policies/*.php",
        "config/*.php",
    ]
    
    # ======================== REGEX PATTERNS ========================
    
    # Route patterns
    ROUTE_PATTERN = re.compile(
        r"Route::(get|post|put|patch|delete|any|match)\s*\(\s*"
        r"['\"](?P<url>[^'\"]+)['\"]"
        r"(?:,\s*(?:"
        r"\[\s*(?P<controller>\w+)::class\s*,\s*['\"](?P<action>\w+)['\"]\s*\]"
        r"|['\"](?P<handler>[^'\"]+)['\"]"
        r"|(?P<closure>function\s*\()"
        r"))?"
        r"[^;]*"
        r"(?:->name\s*\(\s*['\"](?P<name>[^'\"]+)['\"]\s*\))?"
        r"(?:->middleware\s*\(\s*(?P<middleware>[^)]+)\s*\))?",
        re.MULTILINE | re.DOTALL
    )
    
    ROUTE_GROUP_PATTERN = re.compile(
        r"Route::(middleware|prefix|group)\s*\(\s*"
        r"(?:\[\s*)?['\"]?(?P<value>[^'\"\]\)]+)['\"]?(?:\s*\])?"
        r"\s*(?:,\s*function|\)->group)",
        re.MULTILINE
    )
    
    # Middleware string pattern (to extract roles like 'auth.role:admin')
    MIDDLEWARE_STRING_PATTERN = re.compile(
        r"['\"](?P<middleware>[^'\"]+)['\"]",
        re.MULTILINE
    )
    
    # Controller patterns
    CONTROLLER_PATTERN = re.compile(
        r"class\s+(?P<name>\w+Controller)\s+extends\s+(?P<parent>\w+)",
        re.MULTILINE
    )
    
    ACTION_PATTERN = re.compile(
        r"public\s+function\s+(?P<name>\w+)\s*\((?P<params>[^)]*)\)",
        re.MULTILINE
    )
    
    # Model patterns
    MODEL_PATTERN = re.compile(
        r"class\s+(?P<name>\w+)\s+extends\s+(?:Model|Authenticatable|Pivot)",
        re.MULTILINE
    )
    
    FILLABLE_PATTERN = re.compile(
        r"protected\s+\$fillable\s*=\s*\[(?P<fields>[^\]]+)\]",
        re.MULTILINE
    )
    
    # Middleware class pattern
    MIDDLEWARE_CLASS_PATTERN = re.compile(
        r"class\s+(?P<name>\w+)\s*(?:extends\s+\w+)?\s*\{[^}]*"
        r"public\s+function\s+handle\s*\(",
        re.MULTILINE | re.DOTALL
    )
    
    def extract(
        self,
        file_path: str,
        content: str,
        framework_info: FrameworkInfo
    ) -> List[FrameworkSymbol]:
        """Extract Laravel symbols from a file."""
        symbols = []
        # Normalize path - ensure consistent format for matching
        path_lower = "/" + file_path.lower().replace("\\", "/").lstrip("/")
        
        if "/routes/" in path_lower or path_lower.startswith("/routes/"):
            symbols.extend(self._extract_routes(file_path, content))
        elif "/controllers/" in path_lower:
            symbols.extend(self._extract_controller(file_path, content))
        elif "/middleware/" in path_lower:
            symbols.extend(self._extract_middleware(file_path, content))
        elif "/models/" in path_lower:
            symbols.extend(self._extract_model(file_path, content))
        elif "/providers/" in path_lower:
            symbols.extend(self._extract_provider(file_path, content))
        elif "/policies/" in path_lower:
            symbols.extend(self._extract_policy(file_path, content))
        elif "/config/" in path_lower:
            symbols.extend(self._extract_config(file_path, content))
        
        return symbols
    
    def _extract_routes(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract route definitions and identify roles from middleware."""
        symbols = []
        
        # Extract individual routes
        for match in self.ROUTE_PATTERN.finditer(content):
            method = match.group(1).upper()
            url = match.group('url')
            
            # Determine handler
            controller = match.group('controller')
            action = match.group('action')
            handler_str = match.group('handler')
            
            if controller and action:
                handler = f"{controller}@{action}"
            elif handler_str:
                handler = handler_str
            else:
                handler = "Closure"
            
            name = match.group('name') or url
            middleware_str = match.group('middleware') or ''
            
            line_start = content[:match.start()].count('\n') + 1
            line_end = content[:match.end()].count('\n') + 1
            
            # Parse middleware list
            middleware = []
            roles = []
            if middleware_str:
                for mw_match in self.MIDDLEWARE_STRING_PATTERN.finditer(middleware_str):
                    mw = mw_match.group('middleware')
                    middleware.append(mw)
                    
                    # Extract roles from middleware like 'auth.role:admin,superadmin'
                    if ':' in mw:
                        parts = mw.split(':')
                        if 'role' in parts[0].lower() or 'permission' in parts[0].lower():
                            role_values = parts[1].split(',')
                            roles.extend(role_values)
            
            # Create route symbol
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.ROUTE,
                file_path=file_path,
                line_start=line_start,
                line_end=line_end,
                http_methods=[method],
                url_pattern=url,
                handler=handler,
                middleware=middleware,
                metadata={"route_name": name, "roles": roles}
            ))
            
            # Create role symbols for discovered roles
            for role in roles:
                symbols.append(self._create_symbol(
                    name=role.strip(),
                    symbol_type=FrameworkSymbolType.ROLE,
                    file_path=file_path,
                    line_start=line_start,
                    line_end=line_end,
                    metadata={"source": "middleware", "middleware": mw}
                ))
        
        # Extract route groups for context
        for match in self.ROUTE_GROUP_PATTERN.finditer(content):
            group_type = match.group(1)
            value = match.group('value')
            line_start = content[:match.start()].count('\n') + 1
            
            if group_type == "middleware":
                # Check for roles in group middleware
                if ':' in value and ('role' in value.lower() or 'permission' in value.lower()):
                    parts = value.split(':')
                    role_values = parts[1].split(',')
                    for role in role_values:
                        symbols.append(self._create_symbol(
                            name=role.strip(),
                            symbol_type=FrameworkSymbolType.ROLE,
                            file_path=file_path,
                            line_start=line_start,
                            line_end=line_start,
                            metadata={"source": "route_group", "middleware": value}
                        ))
        
        return symbols
    
    def _extract_controller(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract controller and action definitions."""
        symbols = []
        
        # Find controller class
        controller_match = self.CONTROLLER_PATTERN.search(content)
        if controller_match:
            class_name = controller_match.group('name')
            line_start = content[:controller_match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=class_name,
                symbol_type=FrameworkSymbolType.CONTROLLER,
                file_path=file_path,
                line_start=line_start,
                line_end=content.count('\n') + 1,
                metadata={"parent": controller_match.group('parent')}
            ))
            
            # Extract actions
            for action_match in self.ACTION_PATTERN.finditer(content):
                action_name = action_match.group('name')
                if action_name.startswith('__'):
                    continue
                
                action_line = content[:action_match.start()].count('\n') + 1
                
                symbols.append(self._create_symbol(
                    name=action_name,
                    symbol_type=FrameworkSymbolType.ACTION,
                    file_path=file_path,
                    line_start=action_line,
                    line_end=action_line,
                    parent=class_name,
                    handler=f"{class_name}@{action_name}",
                    metadata={"params": action_match.group('params')}
                ))
        
        return symbols
    
    def _extract_middleware(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract middleware definitions."""
        symbols = []
        
        for match in self.MIDDLEWARE_CLASS_PATTERN.finditer(content):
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
    
    def _extract_model(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract Eloquent model definitions."""
        symbols = []
        
        for match in self.MODEL_PATTERN.finditer(content):
            name = match.group('name')
            line_start = content[:match.start()].count('\n') + 1
            
            # Extract fillable fields
            fillable = []
            fillable_match = self.FILLABLE_PATTERN.search(content)
            if fillable_match:
                fields_str = fillable_match.group('fields')
                fillable = [f.strip().strip("'\"") for f in fields_str.split(',') if f.strip()]
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.MODEL,
                file_path=file_path,
                line_start=line_start,
                line_end=content.count('\n') + 1,
                metadata={"fillable": fillable}
            ))
        
        return symbols
    
    def _extract_provider(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract service provider definitions."""
        symbols = []
        
        provider_pattern = re.compile(
            r"class\s+(?P<name>\w+ServiceProvider)\s+extends\s+ServiceProvider",
            re.MULTILINE
        )
        
        for match in provider_pattern.finditer(content):
            name = match.group('name')
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.PROVIDER,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
            ))
        
        return symbols
    
    def _extract_policy(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract authorization policy definitions."""
        symbols = []
        
        policy_pattern = re.compile(r"class\s+(?P<name>\w+Policy)", re.MULTILINE)
        
        for match in policy_pattern.finditer(content):
            name = match.group('name')
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.POLICY,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
            ))
        
        return symbols
    
    def _extract_config(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract configuration keys."""
        symbols = []
        
        # Look for 'guards' in auth.php for role definitions
        if 'auth.php' in file_path.lower():
            guard_pattern = re.compile(
                r"['\"](?P<guard>\w+)['\"]\s*=>\s*\[",
                re.MULTILINE
            )
            for match in guard_pattern.finditer(content):
                guard = match.group('guard')
                line_start = content[:match.start()].count('\n') + 1
                
                symbols.append(self._create_symbol(
                    name=guard,
                    symbol_type=FrameworkSymbolType.GUARD,
                    file_path=file_path,
                    line_start=line_start,
                    line_end=line_start,
                    metadata={"config_file": "auth"}
                ))
        
        return symbols
    
    def post_process(
        self,
        symbols: List[FrameworkSymbol],
        all_files: Dict[str, str]
    ) -> List[FrameworkSymbol]:
        """Resolve route -> controller relationships."""
        # Build controller action lookup
        actions = {}
        for s in symbols:
            if s.symbol_type == FrameworkSymbolType.ACTION:
                actions[s.handler] = s
        
        # Link routes to controllers
        for s in symbols:
            if s.symbol_type == FrameworkSymbolType.ROUTE and s.handler:
                if s.handler in actions:
                    action = actions[s.handler]
                    s.metadata['resolved_controller'] = action.parent
                    s.metadata['resolved_action'] = action.name
                    s.metadata['action_file'] = action.file_path
                    s.metadata['action_line'] = action.line_start
        
        # Deduplicate role symbols
        seen_roles = set()
        deduped = []
        for s in symbols:
            if s.symbol_type == FrameworkSymbolType.ROLE:
                if s.name not in seen_roles:
                    seen_roles.add(s.name)
                    deduped.append(s)
            else:
                deduped.append(s)
        
        return deduped
