"""
Framework detection from file patterns, dependencies, and code signatures.

Detects frameworks used in a repository to enable framework-specific extraction.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set, Tuple
import re
import logging
import fnmatch

from .symbols import FrameworkInfo

logger = logging.getLogger(__name__)


@dataclass
class FrameworkSignature:
    """Signature for detecting a framework."""
    name: str
    language: str
    
    # File-based detection
    required_files: List[str] = field(default_factory=list)  # Must exist
    indicator_files: List[str] = field(default_factory=list)  # Strong indicators
    file_patterns: List[str] = field(default_factory=list)  # Glob patterns
    
    # Content-based detection (in specific files)
    dependency_file: Optional[str] = None  # "composer.json", "package.json", etc.
    dependency_patterns: List[str] = field(default_factory=list)  # Regex patterns
    
    # Code pattern detection
    code_patterns: List[Tuple[str, str]] = field(default_factory=list)  # (file_pattern, regex)
    
    # Framework-specific paths
    conventional_paths: Dict[str, List[str]] = field(default_factory=dict)


# ============================================================================
# FRAMEWORK SIGNATURES DATABASE
# ============================================================================

FRAMEWORK_SIGNATURES: Dict[str, FrameworkSignature] = {
    # ======================== PHP FRAMEWORKS ========================
    "laravel": FrameworkSignature(
        name="laravel",
        language="php",
        required_files=["artisan"],
        indicator_files=["composer.json", "app/Http/Kernel.php", "bootstrap/app.php"],
        file_patterns=["app/Http/Controllers/*.php", "routes/*.php"],
        dependency_file="composer.json",
        dependency_patterns=[r'"laravel/framework"', r'"laravel/laravel"'],
        code_patterns=[
            ("routes/*.php", r"Route::(get|post|put|delete|patch|any|match)"),
            ("app/Http/Controllers/*.php", r"extends\s+Controller"),
        ],
        conventional_paths={
            "routes": ["routes/web.php", "routes/api.php"],
            "controllers": ["app/Http/Controllers"],
            "models": ["app/Models", "app"],
            "middleware": ["app/Http/Middleware"],
            "config": ["config"],
            "views": ["resources/views"],
        }
    ),
    
    "symfony": FrameworkSignature(
        name="symfony",
        language="php",
        indicator_files=["symfony.lock", "bin/console", "config/bundles.php"],
        dependency_file="composer.json",
        dependency_patterns=[r'"symfony/framework-bundle"', r'"symfony/symfony"'],
        conventional_paths={
            "routes": ["config/routes.yaml", "config/routes"],
            "controllers": ["src/Controller"],
            "config": ["config"],
        }
    ),
    
    # ======================== PYTHON FRAMEWORKS ========================
    "django": FrameworkSignature(
        name="django",
        language="python",
        indicator_files=["manage.py"],
        file_patterns=["*/urls.py", "*/views.py", "*/models.py"],
        dependency_file="requirements.txt",
        dependency_patterns=[r"^django[=<>~!]", r"^Django[=<>~!]"],
        code_patterns=[
            ("*/settings.py", r"INSTALLED_APPS\s*="),
            ("*/urls.py", r"urlpatterns\s*="),
            ("manage.py", r"django\.core\.management"),
        ],
        conventional_paths={
            "routes": ["*/urls.py"],
            "controllers": ["*/views.py"],
            "models": ["*/models.py"],
            "config": ["*/settings.py", "*/settings/*.py"],
        }
    ),
    
    "flask": FrameworkSignature(
        name="flask",
        language="python",
        dependency_file="requirements.txt",
        dependency_patterns=[r"^flask[=<>~!]", r"^Flask[=<>~!]"],
        code_patterns=[
            ("*.py", r"from\s+flask\s+import"),
            ("*.py", r"Flask\s*\(__name__\)"),
            ("*.py", r"@\w+\.route\s*\("),
        ],
        conventional_paths={
            "routes": ["app.py", "routes.py", "*/routes.py", "*/views.py"],
            "models": ["models.py", "*/models.py"],
        }
    ),
    
    "fastapi": FrameworkSignature(
        name="fastapi",
        language="python",
        dependency_file="requirements.txt",
        dependency_patterns=[r"^fastapi[=<>~!]"],
        code_patterns=[
            ("*.py", r"from\s+fastapi\s+import"),
            ("*.py", r"FastAPI\s*\("),
            ("*.py", r"@\w+\.(get|post|put|delete|patch)\s*\("),
        ],
        conventional_paths={
            "routes": ["main.py", "app.py", "*/routers/*.py", "*/routes/*.py"],
        }
    ),
    
    # ======================== JAVASCRIPT FRAMEWORKS ========================
    "express": FrameworkSignature(
        name="express",
        language="javascript",
        dependency_file="package.json",
        dependency_patterns=[r'"express"\s*:'],
        code_patterns=[
            ("*.js", r"require\s*\(\s*['\"]express['\"]\s*\)"),
            ("*.js", r"from\s+['\"]express['\"]"),
            ("*.js", r"(app|router)\.(get|post|put|delete|patch|use)\s*\("),
        ],
        conventional_paths={
            "routes": ["routes/*.js", "src/routes/*.js"],
            "controllers": ["controllers/*.js", "src/controllers/*.js"],
            "middleware": ["middleware/*.js", "src/middleware/*.js"],
        }
    ),
    
    "nestjs": FrameworkSignature(
        name="nestjs",
        language="typescript",
        dependency_file="package.json",
        dependency_patterns=[r'"@nestjs/core"\s*:', r'"@nestjs/common"\s*:'],
        code_patterns=[
            ("*.ts", r"@Controller\s*\("),
            ("*.ts", r"@(Get|Post|Put|Delete|Patch)\s*\("),
            ("*.ts", r"@Injectable\s*\("),
        ],
        conventional_paths={
            "controllers": ["src/**/*.controller.ts"],
            "services": ["src/**/*.service.ts"],
            "modules": ["src/**/*.module.ts"],
        }
    ),
    
    "nextjs": FrameworkSignature(
        name="nextjs",
        language="typescript",
        indicator_files=["next.config.js", "next.config.mjs", "next.config.ts"],
        dependency_file="package.json",
        dependency_patterns=[r'"next"\s*:'],
        file_patterns=["pages/**/*.tsx", "pages/**/*.ts", "app/**/*.tsx", "app/**/*.ts"],
        conventional_paths={
            "routes": ["pages", "app"],
            "api": ["pages/api", "app/api"],
        }
    ),
    
    # ======================== JAVA FRAMEWORKS ========================
    "spring": FrameworkSignature(
        name="spring",
        language="java",
        indicator_files=["pom.xml", "build.gradle", "build.gradle.kts"],
        dependency_file="pom.xml",
        dependency_patterns=[
            r"spring-boot-starter",
            r"org\.springframework\.boot",
            r"org\.springframework",
        ],
        code_patterns=[
            ("*.java", r"@SpringBootApplication"),
            ("*.java", r"@RestController"),
            ("*.java", r"@(GetMapping|PostMapping|PutMapping|DeleteMapping|RequestMapping)"),
        ],
        conventional_paths={
            "controllers": ["src/main/java/**/controller/*.java"],
            "services": ["src/main/java/**/service/*.java"],
            "models": ["src/main/java/**/model/*.java", "src/main/java/**/entity/*.java"],
            "config": ["src/main/resources/application.yml", "src/main/resources/application.properties"],
        }
    ),
    
    # ======================== RUBY FRAMEWORKS ========================
    "rails": FrameworkSignature(
        name="rails",
        language="ruby",
        indicator_files=["Gemfile", "Rakefile", "config.ru", "bin/rails"],
        file_patterns=["config/routes.rb", "app/controllers/*_controller.rb"],
        dependency_file="Gemfile",
        dependency_patterns=[r"gem\s+['\"]rails['\"]"],
        code_patterns=[
            ("config/routes.rb", r"Rails\.application\.routes\.draw"),
            ("app/controllers/*.rb", r"class\s+\w+Controller\s*<\s*ApplicationController"),
        ],
        conventional_paths={
            "routes": ["config/routes.rb"],
            "controllers": ["app/controllers"],
            "models": ["app/models"],
            "views": ["app/views"],
            "config": ["config"],
        }
    ),
    
    # ======================== GO FRAMEWORKS ========================
    "gin": FrameworkSignature(
        name="gin",
        language="go",
        dependency_file="go.mod",
        dependency_patterns=[r"github\.com/gin-gonic/gin"],
        code_patterns=[
            ("*.go", r'gin\.(Default|New)\s*\(\)'),
            ("*.go", r'\.(GET|POST|PUT|DELETE|PATCH|Handle)\s*\('),
        ],
    ),
    
    "echo": FrameworkSignature(
        name="echo",
        language="go",
        dependency_file="go.mod",
        dependency_patterns=[r"github\.com/labstack/echo"],
        code_patterns=[
            ("*.go", r'echo\.New\s*\(\)'),
        ],
    ),
}


class FrameworkDetector:
    """
    Detects frameworks used in a repository based on file patterns and content.
    """
    
    def __init__(self, signatures: Dict[str, FrameworkSignature] = None):
        self.signatures = signatures or FRAMEWORK_SIGNATURES
    
    def detect(
        self,
        file_paths: List[str],
        file_contents: Dict[str, str] = None
    ) -> List[FrameworkInfo]:
        """
        Detect frameworks from file paths and optionally content.
        
        Args:
            file_paths: List of all file paths in the repository
            file_contents: Optional dict of {path: content} for deeper analysis
        
        Returns:
            List of detected FrameworkInfo, sorted by confidence
        """
        file_contents = file_contents or {}
        detected = []
        path_set = set(file_paths)
        
        for name, sig in self.signatures.items():
            confidence, sources = self._check_signature(sig, path_set, file_contents, file_paths)
            
            if confidence > 0:
                info = FrameworkInfo(
                    name=name,
                    language=sig.language,
                    confidence=confidence,
                    detection_sources=sources,
                )
                
                # Add conventional paths that exist
                for path_type, patterns in sig.conventional_paths.items():
                    matching = self._find_matching_paths(patterns, file_paths)
                    setattr(info, f"{path_type}_paths", matching)
                
                detected.append(info)
        
        # Sort by confidence descending
        detected.sort(key=lambda f: f.confidence, reverse=True)
        
        return detected
    
    def _check_signature(
        self,
        sig: FrameworkSignature,
        path_set: Set[str],
        file_contents: Dict[str, str],
        file_paths: List[str]
    ) -> Tuple[float, List[str]]:
        """Check a single framework signature and return confidence + sources."""
        confidence = 0.0
        sources = []
        
        # Check required files (high weight)
        for req_file in sig.required_files:
            if self._path_exists(req_file, path_set):
                confidence += 0.4
                sources.append(f"required:{req_file}")
        
        # Check indicator files (medium weight)
        indicator_matches = 0
        for ind_file in sig.indicator_files:
            if self._path_exists(ind_file, path_set):
                indicator_matches += 1
                sources.append(f"indicator:{ind_file}")
        if indicator_matches > 0:
            confidence += min(0.3, indicator_matches * 0.15)
        
        # Check file patterns (low-medium weight)
        for pattern in sig.file_patterns:
            matching = self._glob_match(pattern, file_paths)
            if matching:
                confidence += 0.1
                sources.append(f"pattern:{pattern}")
        
        # Check dependency file content (high weight)
        if sig.dependency_file and sig.dependency_patterns:
            dep_content = self._get_file_content(sig.dependency_file, file_contents, path_set)
            if dep_content:
                for pattern in sig.dependency_patterns:
                    if re.search(pattern, dep_content, re.IGNORECASE | re.MULTILINE):
                        confidence += 0.3
                        sources.append(f"dependency:{pattern}")
                        break
        
        # Check code patterns (medium weight)
        for file_pattern, code_pattern in sig.code_patterns:
            matching_files = self._glob_match(file_pattern, file_paths)
            for file_path in matching_files[:5]:  # Limit checks
                content = file_contents.get(file_path, "")
                if content and re.search(code_pattern, content):
                    confidence += 0.15
                    sources.append(f"code:{file_path}")
                    break
        
        # Cap confidence at 1.0
        return min(1.0, confidence), sources
    
    def _path_exists(self, target: str, path_set: Set[str]) -> bool:
        """Check if a path exists (case-insensitive, normalized)."""
        target_lower = target.lower().replace("\\", "/")
        return any(
            p.lower().replace("\\", "/").endswith(target_lower) or
            p.lower().replace("\\", "/") == target_lower
            for p in path_set
        )
    
    def _glob_match(self, pattern: str, file_paths: List[str]) -> List[str]:
        """Simple glob matching for file patterns."""
        pattern = pattern.replace("\\", "/")
        matched = []
        for p in file_paths:
            norm_path = p.replace("\\", "/")
            if fnmatch.fnmatch(norm_path, pattern) or fnmatch.fnmatch(norm_path, f"*/{pattern}"):
                matched.append(p)
        return matched
    
    def _get_file_content(
        self,
        filename: str,
        file_contents: Dict[str, str],
        path_set: Set[str]
    ) -> Optional[str]:
        """Get content of a file by name."""
        for path in path_set:
            norm_path = path.replace("\\", "/")
            if norm_path.endswith(filename) or norm_path.endswith("/" + filename):
                return file_contents.get(path)
        return None
    
    def _find_matching_paths(self, patterns: List[str], file_paths: List[str]) -> List[str]:
        """Find all paths matching any of the patterns."""
        matched = []
        for pattern in patterns:
            pattern = pattern.replace("\\", "/")
            for path in file_paths:
                norm_path = path.replace("\\", "/")
                if fnmatch.fnmatch(norm_path, pattern) or norm_path.endswith(pattern):
                    matched.append(path)
        return list(set(matched))
    
    def register_framework(self, signature: FrameworkSignature) -> None:
        """Register a new framework signature."""
        self.signatures[signature.name] = signature
