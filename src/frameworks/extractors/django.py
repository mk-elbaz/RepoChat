"""
Django framework extractor.

Extracts URL patterns, views, models, middleware, and other Django-specific symbols.
"""

import re
from typing import List, Dict

from ..base import FrameworkExtractor
from ..symbols import FrameworkSymbol, FrameworkSymbolType, FrameworkInfo


class DjangoExtractor(FrameworkExtractor):
    """Extracts Django-specific symbols."""
    
    FRAMEWORK_NAME = "django"
    FRAMEWORK_LANGUAGE = "python"
    
    FILE_PATTERNS = [
        "*/urls.py",
        "*/views.py",
        "*/models.py",
        "*/admin.py",
        "*/forms.py",
        "*/serializers.py",
        "*/middleware.py",
        "*/settings.py",
        "*/permissions.py",
    ]
    
    # URL patterns
    PATH_PATTERN = re.compile(
        r"path\s*\(\s*"
        r"['\"](?P<url>[^'\"]*)['\"]"
        r"\s*,\s*(?P<view>[^,\)]+)"
        r"(?:\s*,\s*name\s*=\s*['\"](?P<name>[^'\"]+)['\"])?",
        re.MULTILINE
    )
    
    RE_PATH_PATTERN = re.compile(
        r"re_path\s*\(\s*"
        r"r?['\"](?P<url>[^'\"]+)['\"]"
        r"\s*,\s*(?P<view>[^,\)]+)"
        r"(?:\s*,\s*name\s*=\s*['\"](?P<name>[^'\"]+)['\"])?",
        re.MULTILINE
    )
    
    # View patterns
    CLASS_VIEW_PATTERN = re.compile(
        r"class\s+(?P<name>\w+)\s*\(\s*(?P<parents>[^)]+)\s*\)",
        re.MULTILINE
    )
    
    FUNCTION_VIEW_PATTERN = re.compile(
        r"def\s+(?P<name>\w+)\s*\(\s*request",
        re.MULTILINE
    )
    
    # Model patterns
    MODEL_PATTERN = re.compile(
        r"class\s+(?P<name>\w+)\s*\(\s*(?:models\.Model|AbstractUser|AbstractBaseUser)",
        re.MULTILINE
    )
    
    MODEL_FIELD_PATTERN = re.compile(
        r"(?P<name>\w+)\s*=\s*models\.(?P<type>\w+)\s*\(",
        re.MULTILINE
    )
    
    # Permission patterns  
    PERMISSION_CLASS_PATTERN = re.compile(
        r"permission_classes\s*=\s*\[(?P<perms>[^\]]+)\]",
        re.MULTILINE
    )
    
    def extract(
        self,
        file_path: str,
        content: str,
        framework_info: FrameworkInfo
    ) -> List[FrameworkSymbol]:
        """Extract Django symbols from a file."""
        symbols = []
        path_lower = file_path.lower().replace("\\", "/")
        
        if path_lower.endswith("urls.py"):
            symbols.extend(self._extract_urls(file_path, content))
        elif path_lower.endswith("views.py"):
            symbols.extend(self._extract_views(file_path, content))
        elif path_lower.endswith("models.py"):
            symbols.extend(self._extract_models(file_path, content))
        elif path_lower.endswith("permissions.py"):
            symbols.extend(self._extract_permissions(file_path, content))
        elif path_lower.endswith("middleware.py"):
            symbols.extend(self._extract_middleware(file_path, content))
        elif path_lower.endswith("serializers.py"):
            symbols.extend(self._extract_serializers(file_path, content))
        
        return symbols
    
    def _extract_urls(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract URL patterns."""
        symbols = []
        
        for pattern in [self.PATH_PATTERN, self.RE_PATH_PATTERN]:
            for match in pattern.finditer(content):
                url = match.group('url')
                view = match.group('view').strip()
                name = match.group('name') or url
                
                line_start = content[:match.start()].count('\n') + 1
                line_end = content[:match.end()].count('\n') + 1
                
                # Determine HTTP methods (Django path doesn't specify, view does)
                methods = ["ANY"]
                
                symbols.append(self._create_symbol(
                    name=name,
                    symbol_type=FrameworkSymbolType.ROUTE,
                    file_path=file_path,
                    line_start=line_start,
                    line_end=line_end,
                    http_methods=methods,
                    url_pattern=url,
                    handler=view,
                    metadata={"url_name": name}
                ))
        
        return symbols
    
    def _extract_views(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract view classes and functions."""
        symbols = []
        
        # Class-based views
        for match in self.CLASS_VIEW_PATTERN.finditer(content):
            name = match.group('name')
            parents = match.group('parents')
            line_start = content[:match.start()].count('\n') + 1
            
            # Check if it's a view class
            view_parents = ['View', 'APIView', 'ViewSet', 'GenericAPIView', 
                          'CreateView', 'UpdateView', 'DeleteView', 'ListView', 'DetailView']
            if any(p in parents for p in view_parents):
                symbols.append(self._create_symbol(
                    name=name,
                    symbol_type=FrameworkSymbolType.VIEW,
                    file_path=file_path,
                    line_start=line_start,
                    line_end=line_start,
                    metadata={"parents": parents, "class_based": True}
                ))
        
        # Function-based views
        for match in self.FUNCTION_VIEW_PATTERN.finditer(content):
            name = match.group('name')
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.VIEW,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
                handler=name,
                metadata={"class_based": False}
            ))
        
        # Extract permission classes from views
        for match in self.PERMISSION_CLASS_PATTERN.finditer(content):
            perms = match.group('perms')
            line_start = content[:match.start()].count('\n') + 1
            
            for perm in re.findall(r'\w+', perms):
                if 'Permission' in perm or perm.startswith('Is'):
                    symbols.append(self._create_symbol(
                        name=perm,
                        symbol_type=FrameworkSymbolType.PERMISSION,
                        file_path=file_path,
                        line_start=line_start,
                        line_end=line_start,
                    ))
        
        return symbols
    
    def _extract_models(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract Django models."""
        symbols = []
        
        for match in self.MODEL_PATTERN.finditer(content):
            name = match.group('name')
            line_start = content[:match.start()].count('\n') + 1
            
            # Find model fields
            fields = []
            for field_match in self.MODEL_FIELD_PATTERN.finditer(content):
                field_line = content[:field_match.start()].count('\n') + 1
                if field_line > line_start:
                    fields.append({
                        "name": field_match.group('name'),
                        "type": field_match.group('type')
                    })
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.MODEL,
                file_path=file_path,
                line_start=line_start,
                line_end=content.count('\n') + 1,
                metadata={"fields": fields[:20]}  # Limit fields
            ))
        
        return symbols
    
    def _extract_permissions(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract custom permission classes."""
        symbols = []
        
        perm_pattern = re.compile(
            r"class\s+(?P<name>\w+)\s*\(\s*(?:permissions\.)?BasePermission\s*\)",
            re.MULTILINE
        )
        
        for match in perm_pattern.finditer(content):
            name = match.group('name')
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.PERMISSION,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
            ))
        
        return symbols
    
    def _extract_middleware(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract middleware classes."""
        symbols = []
        
        middleware_pattern = re.compile(
            r"class\s+(?P<name>\w+(?:Middleware)?)\s*(?:\([^)]*\))?\s*:",
            re.MULTILINE
        )
        
        for match in middleware_pattern.finditer(content):
            name = match.group('name')
            line_start = content[:match.start()].count('\n') + 1
            
            # Check if it has middleware methods
            if '__init__' in content or '__call__' in content or 'process_request' in content:
                symbols.append(self._create_symbol(
                    name=name,
                    symbol_type=FrameworkSymbolType.MIDDLEWARE,
                    file_path=file_path,
                    line_start=line_start,
                    line_end=line_start,
                ))
        
        return symbols
    
    def _extract_serializers(self, file_path: str, content: str) -> List[FrameworkSymbol]:
        """Extract DRF serializers."""
        symbols = []
        
        serializer_pattern = re.compile(
            r"class\s+(?P<name>\w+Serializer)\s*\(\s*(?:serializers\.)?(?:Model)?Serializer\s*\)",
            re.MULTILINE
        )
        
        for match in serializer_pattern.finditer(content):
            name = match.group('name')
            line_start = content[:match.start()].count('\n') + 1
            
            symbols.append(self._create_symbol(
                name=name,
                symbol_type=FrameworkSymbolType.SERIALIZER,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
            ))
        
        return symbols
