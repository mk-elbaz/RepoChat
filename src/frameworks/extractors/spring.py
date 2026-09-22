"""
Spring framework extractor.

Extracts controllers, endpoints, services, and other Spring-specific symbols.
"""

import re
from typing import List, Dict, Optional

from ..base import FrameworkExtractor
from ..symbols import FrameworkSymbol, FrameworkSymbolType, FrameworkInfo


class SpringExtractor(FrameworkExtractor):
    """Extracts Spring-specific symbols."""
    
    FRAMEWORK_NAME = "spring"
    FRAMEWORK_LANGUAGE = "java"
    
    FILE_PATTERNS = [
        "*.java",
        "*Controller.java",
        "*Service.java",
        "*Repository.java",
        "*Config.java",
    ]
    
    # Controller/RestController annotation
    CONTROLLER_PATTERN = re.compile(
        r"@(?:Rest)?Controller\s*(?:\([^)]*\))?\s*"
        r"(?:@RequestMapping\s*\(\s*(?:value\s*=\s*)?['\"](?P<base_path>[^'\"]+)['\"]\s*\))?\s*"
        r"public\s+(?:class|interface)\s+(?P<name>\w+)",
        re.MULTILINE | re.DOTALL
    )
    
    # Request mapping annotations
    REQUEST_MAPPING_PATTERN = re.compile(
        r"@(?P<method>GetMapping|PostMapping|PutMapping|DeleteMapping|PatchMapping|RequestMapping)"
        r"\s*\(\s*(?:value\s*=\s*)?(?:['\"](?P<path>[^'\"]*)['\"]|(?P<props>[^)]+))?\s*\)\s*"
        r"(?:@\w+\s*(?:\([^)]*\))?\s*)*"
        r"public\s+(?P<return_type>[\w<>,\s]+)\s+(?P<name>\w+)\s*\(",
        re.MULTILINE
    )
    
    # Service annotation
    SERVICE_PATTERN = re.compile(
        r"@Service\s*(?:\([^)]*\))?\s*"
        r"public\s+(?:class|interface)\s+(?P<name>\w+)",
        re.MULTILINE
    )
    
    # Repository annotation
    REPOSITORY_PATTERN = re.compile(
        r"@Repository\s*(?:\([^)]*\))?\s*"
        r"public\s+(?:interface|class)\s+(?P<name>\w+)"
        r"(?:\s+extends\s+(?P<extends>[\w<>,\s]+))?",
        re.MULTILINE
    )
    
    # Entity annotation
    ENTITY_PATTERN = re.compile(
        r"@Entity\s*(?:\([^)]*\))?\s*"
        r"(?:@Table\s*\(\s*name\s*=\s*['\"](?P<table>\w+)['\"]\s*\))?\s*"
        r"public\s+class\s+(?P<name>\w+)",
        re.MULTILINE | re.DOTALL
    )
    
    # Security role annotations
    ROLE_PATTERN = re.compile(
        r"@(?:PreAuthorize|PostAuthorize|RolesAllowed|Secured)\s*\(\s*"
        r"['\"]?(?:hasRole\s*\(\s*)?['\"]?(?P<roles>[^'\")\]]+)['\"]?\)?['\"]?\s*\)",
        re.MULTILINE
    )
    
    # Configuration class
    CONFIG_PATTERN = re.compile(
        r"@Configuration\s*(?:\([^)]*\))?\s*"
        r"public\s+class\s+(?P<name>\w+)",
        re.MULTILINE
    )
    
    # Bean definition
    BEAN_PATTERN = re.compile(
        r"@Bean\s*(?:\([^)]*\))?\s*"
        r"public\s+(?P<type>[\w<>,\s]+)\s+(?P<name>\w+)\s*\(",
        re.MULTILINE
    )
    
    def extract(
        self,
        file_path: str,
        content: str,
        framework_info: FrameworkInfo
    ) -> List[FrameworkSymbol]:
        """Extract Spring symbols from a file."""
        symbols = []
        
        # Extract controllers
        symbols.extend(self._extract_controllers(file_path, content))
        
        # Extract endpoints
        symbols.extend(self._extract_endpoints(file_path, content))
        
        # Extract services
        symbols.extend(self._extract_services(file_path, content))
        
        # Extract repositories
        symbols.extend(self._extract_repositories(file_path, content))
        
        # Extract entities
        symbols.extend(self._extract_entities(file_path, content))
        
        # Extract roles
        symbols.extend(self._extract_roles(file_path, content))
        
        # Extract configurations
        symbols.extend(self._extract_configs(file_path, content))
        
        return symbols
    
    def _extract_controllers(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract Spring controllers."""
        symbols = []
        
        for match in self.CONTROLLER_PATTERN.finditer(content):
            name = match.group('name')
            base_path = match.group('base_path') or ""
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.CONTROLLER,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
                metadata={'base_path': base_path},
            ))
        
        return symbols
    
    def _extract_endpoints(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract Spring endpoints (request mappings)."""
        symbols = []
        
        # First, find controller base path
        base_path = ""
        ctrl_match = self.CONTROLLER_PATTERN.search(content)
        if ctrl_match and ctrl_match.group('base_path'):
            base_path = ctrl_match.group('base_path')
        
        for match in self.REQUEST_MAPPING_PATTERN.finditer(content):
            method_annotation = match.group('method')
            path = match.group('path') or ""
            name = match.group('name')
            return_type = match.group('return_type').strip()
            
            line_start = content[:match.start()].count('\n') + 1
            line_end = content[:match.end()].count('\n') + 1
            
            # Map annotation to HTTP method
            method_map = {
                'GetMapping': 'GET',
                'PostMapping': 'POST',
                'PutMapping': 'PUT',
                'DeleteMapping': 'DELETE',
                'PatchMapping': 'PATCH',
                'RequestMapping': 'ANY',
            }
            http_method = method_map.get(method_annotation, 'ANY')
            
            # If RequestMapping, try to extract method from props
            if method_annotation == 'RequestMapping':
                props = match.group('props') or ""
                if 'GET' in props:
                    http_method = 'GET'
                elif 'POST' in props:
                    http_method = 'POST'
                # etc.
            
            full_path = f"{base_path}{path}"
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.ROUTE,
                file_path=file_path,
                line_start=line_start,
                line_end=line_end,
                http_methods=[http_method],
                url_pattern=full_path,
                handler=name,
                metadata={'return_type': return_type},
            ))
        
        return symbols
    
    def _extract_services(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract Spring services."""
        symbols = []
        
        for match in self.SERVICE_PATTERN.finditer(content):
            name = match.group('name')
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.SERVICE,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
            ))
        
        return symbols
    
    def _extract_repositories(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract Spring repositories."""
        symbols = []
        
        for match in self.REPOSITORY_PATTERN.finditer(content):
            name = match.group('name')
            extends = match.group('extends')
            line_start = content[:match.start()].count('\n') + 1
            
            # Try to extract entity type from generic
            entity_type = None
            if extends:
                entity_match = re.search(r'<(\w+)', extends)
                if entity_match:
                    entity_type = entity_match.group(1)
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.REPOSITORY,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
                metadata={'entity_type': entity_type},
            ))
        
        return symbols
    
    def _extract_entities(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract Spring/JPA entities."""
        symbols = []
        
        for match in self.ENTITY_PATTERN.finditer(content):
            name = match.group('name')
            table = match.group('table')
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.MODEL,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
                metadata={'table_name': table or name.lower()},
            ))
        
        return symbols
    
    def _extract_roles(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract security roles from annotations."""
        symbols = []
        seen_roles = set()
        
        for match in self.ROLE_PATTERN.finditer(content):
            roles_str = match.group('roles')
            line_start = content[:match.start()].count('\n') + 1
            
            # Parse role names
            role_names = re.findall(r"ROLE_(\w+)|['\"](\w+)['\"]", roles_str)
            for role_match in role_names:
                role = role_match[0] or role_match[1]
                if role and role not in seen_roles:
                    seen_roles.add(role)
                    symbols.append(self._create_symbol(
                        name=role,
                        symbol_type=FrameworkSymbolType.ROLE,
                        file_path=file_path,
                        line_start=line_start,
                        line_end=line_start,
                    ))
        
        return symbols
    
    def _extract_configs(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract Spring configurations."""
        symbols = []
        
        for match in self.CONFIG_PATTERN.finditer(content):
            name = match.group('name')
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.CONFIGURATION,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
            ))
        
        # Extract beans from config classes
        for match in self.BEAN_PATTERN.finditer(content):
            name = match.group('name')
            bean_type = match.group('type').strip()
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.PROVIDER,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
                metadata={'bean_type': bean_type},
            ))
        
        return symbols
