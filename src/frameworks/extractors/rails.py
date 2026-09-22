"""
Ruby on Rails framework extractor.

Extracts routes, controllers, models, and other Rails-specific symbols.
"""

import re
from typing import List, Dict, Set

from ..base import FrameworkExtractor
from ..symbols import FrameworkSymbol, FrameworkSymbolType, FrameworkInfo


class RailsExtractor(FrameworkExtractor):
    """Extracts Rails-specific symbols."""
    
    FRAMEWORK_NAME = "rails"
    FRAMEWORK_LANGUAGE = "ruby"
    
    FILE_PATTERNS = [
        "config/routes.rb",
        "app/controllers/*.rb",
        "app/models/*.rb",
        "app/policies/*.rb",
        "app/serializers/*.rb",
        "app/services/*.rb",
    ]
    
    # Route patterns (config/routes.rb)
    ROUTE_PATTERN = re.compile(
        r"(?P<method>get|post|put|patch|delete|match)\s+"
        r"['\"](?P<url>[^'\"]+)['\"]"
        r"(?:\s*,\s*to:\s*['\"](?P<handler>[^'\"]+)['\"])?"
        r"(?:\s*,\s*as:\s*['\"](?P<name>[^'\"]+)['\"])?",
        re.MULTILINE
    )
    
    # Resources/resource routes
    RESOURCES_PATTERN = re.compile(
        r"(?P<type>resources?)\s+:(?P<name>\w+)"
        r"(?:\s*,\s*(?P<options>[^do\n]+))?"
        r"(?:\s+do)?",
        re.MULTILINE
    )
    
    # Namespace/scope
    NAMESPACE_PATTERN = re.compile(
        r"(?P<type>namespace|scope)\s+:?(?P<name>\w+)\s+do",
        re.MULTILINE
    )
    
    # Controller class
    CONTROLLER_PATTERN = re.compile(
        r"class\s+(?P<name>\w+Controller)\s*<\s*(?P<parent>[\w:]+)",
        re.MULTILINE
    )
    
    # Controller action
    ACTION_PATTERN = re.compile(
        r"def\s+(?P<name>index|show|new|create|edit|update|destroy|\w+)",
        re.MULTILINE
    )
    
    # Before/after action
    CALLBACK_PATTERN = re.compile(
        r"(?P<type>before_action|after_action|around_action)\s+"
        r":(?P<method>\w+)"
        r"(?:\s*,\s*(?P<options>[^\n]+))?",
        re.MULTILINE
    )
    
    # Model class
    MODEL_PATTERN = re.compile(
        r"class\s+(?P<name>\w+)\s*<\s*(?:ApplicationRecord|ActiveRecord::Base)",
        re.MULTILINE
    )
    
    # Model associations
    ASSOCIATION_PATTERN = re.compile(
        r"(?P<type>has_many|has_one|belongs_to|has_and_belongs_to_many)\s+:(?P<name>\w+)",
        re.MULTILINE
    )
    
    # Scope
    SCOPE_PATTERN = re.compile(
        r"scope\s+:(?P<name>\w+)\s*,",
        re.MULTILINE
    )
    
    # Pundit/CanCanCan roles
    ROLE_PATTERN = re.compile(
        r"(?:role|roles?)\s*(?:==|\.include\?)\s*[:\'\"](?P<role>\w+)",
        re.MULTILINE
    )
    
    # Devise roles (from routes)
    DEVISE_PATTERN = re.compile(
        r"devise_for\s+:(?P<name>\w+)",
        re.MULTILINE
    )
    
    # Pundit policy
    POLICY_PATTERN = re.compile(
        r"class\s+(?P<name>\w+Policy)\s*<\s*(?P<parent>[\w:]+)",
        re.MULTILINE
    )
    
    # Enum for roles
    ENUM_PATTERN = re.compile(
        r"enum\s+(?:role|status|state)\s*:\s*(?:\{(?P<hash>[^}]+)\}|\[(?P<array>[^\]]+)\])",
        re.MULTILINE
    )
    
    def extract(
        self,
        file_path: str,
        content: str,
        framework_info: FrameworkInfo
    ) -> List[FrameworkSymbol]:
        """Extract Rails symbols from a file."""
        symbols = []
        path_lower = file_path.lower().replace("\\", "/")
        
        if "routes.rb" in path_lower:
            symbols.extend(self._extract_routes(file_path, content))
        elif "/controllers/" in path_lower:
            symbols.extend(self._extract_controllers(file_path, content))
        elif "/models/" in path_lower:
            symbols.extend(self._extract_models(file_path, content))
        elif "/policies/" in path_lower:
            symbols.extend(self._extract_policies(file_path, content))
        
        # Extract roles from any file
        symbols.extend(self._extract_roles(file_path, content))
        
        return symbols
    
    def _extract_routes(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract Rails routes."""
        symbols = []
        
        # Track current namespace stack
        namespace_stack = []
        
        # Extract namespaces for context
        for match in self.NAMESPACE_PATTERN.finditer(content):
            name = match.group('name')
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.ROUTE_GROUP,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
            ))
        
        # Extract individual routes
        for match in self.ROUTE_PATTERN.finditer(content):
            method = match.group('method').upper()
            url = match.group('url')
            handler = match.group('handler')
            route_name = match.group('name')
            
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=route_name or url,
                symbol_type=FrameworkSymbolType.ROUTE,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
                http_methods=[method],
                url_pattern=url,
                handler=handler,
            ))
        
        # Extract resourceful routes
        for match in self.RESOURCES_PATTERN.finditer(content):
            route_type = match.group('type')
            name = match.group('name')
            options = match.group('options') or ""
            
            line_start = content[:match.start()].count('\n') + 1
            
            # Determine actions from options
            actions = ["index", "show", "new", "create", "edit", "update", "destroy"]
            if "only:" in options:
                only_match = re.search(r"only:\s*\[([^\]]+)\]", options)
                if only_match:
                    actions = [a.strip().strip(":") for a in only_match.group(1).split(",")]
            elif "except:" in options:
                except_match = re.search(r"except:\s*\[([^\]]+)\]", options)
                if except_match:
                    excluded = [a.strip().strip(":") for a in except_match.group(1).split(",")]
                    actions = [a for a in actions if a not in excluded]
            
            # Single resource has different default actions
            if route_type == "resource":
                actions = ["show", "new", "create", "edit", "update", "destroy"]
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.RESOURCE,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
                metadata={'actions': actions},
            ))
        
        # Extract devise routes
        for match in self.DEVISE_PATTERN.finditer(content):
            name = match.group('name')
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.AUTH,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
                metadata={'framework_feature': 'devise'},
            ))
        
        return symbols
    
    def _extract_controllers(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract Rails controllers."""
        symbols = []
        
        # Extract controller class
        for match in self.CONTROLLER_PATTERN.finditer(content):
            name = match.group('name')
            parent = match.group('parent')
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.CONTROLLER,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
                metadata={'parent_class': parent},
            ))
        
        # Extract actions
        for match in self.ACTION_PATTERN.finditer(content):
            name = match.group('name')
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.HANDLER,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
            ))
        
        # Extract callbacks/filters
        for match in self.CALLBACK_PATTERN.finditer(content):
            callback_type = match.group('type')
            method = match.group('method')
            options = match.group('options') or ""
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=method,
                symbol_type=FrameworkSymbolType.MIDDLEWARE,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
                metadata={'callback_type': callback_type, 'options': options},
            ))
        
        return symbols
    
    def _extract_models(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract Rails models."""
        symbols = []
        
        # Extract model class
        for match in self.MODEL_PATTERN.finditer(content):
            name = match.group('name')
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.MODEL,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
            ))
        
        # Extract associations
        for match in self.ASSOCIATION_PATTERN.finditer(content):
            assoc_type = match.group('type')
            name = match.group('name')
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.RELATIONSHIP,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
                metadata={'relationship_type': assoc_type},
            ))
        
        # Extract scopes
        for match in self.SCOPE_PATTERN.finditer(content):
            name = match.group('name')
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.SCOPE,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
            ))
        
        return symbols
    
    def _extract_policies(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract Pundit policies."""
        symbols = []
        
        for match in self.POLICY_PATTERN.finditer(content):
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
    
    def _extract_roles(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract roles from various sources."""
        symbols = []
        seen_roles: Set[str] = set()
        
        # Extract from role checks
        for match in self.ROLE_PATTERN.finditer(content):
            role = match.group('role')
            if role and role not in seen_roles:
                seen_roles.add(role)
                line_start = content[:match.start()].count('\n') + 1
                
                symbols.append(self._create_symbol(
                    name=role,
                    symbol_type=FrameworkSymbolType.ROLE,
                    file_path=file_path,
                    line_start=line_start,
                    line_end=line_start,
                ))
        
        # Extract from enum definitions
        for match in self.ENUM_PATTERN.finditer(content):
            enum_content = match.group('hash') or match.group('array') or ""
            line_start = content[:match.start()].count('\n') + 1
            
            # Parse role names from enum
            role_names = re.findall(r":?(\w+)", enum_content)
            for role in role_names:
                if role and role not in seen_roles and not role.isdigit():
                    seen_roles.add(role)
                    symbols.append(self._create_symbol(
                        name=role,
                        symbol_type=FrameworkSymbolType.ROLE,
                        file_path=file_path,
                        line_start=line_start,
                        line_end=line_start,
                    ))
        
        return symbols
