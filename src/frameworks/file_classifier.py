"""
File Category Classifier.

Classifies files into semantic categories (controller, view, model, etc.)
based on framework conventions and file paths.

This classification is used during retrieval to boost/demote results
based on query intent (e.g., demote templates for "how is X handled?" questions).
"""

from enum import Enum
from typing import Optional, List, Dict
from dataclasses import dataclass
import re
import fnmatch


class FileCategory(Enum):
    """Semantic categories for code files.
    
    Priority ordering (higher = more likely to contain implementation logic):
    - CONTROLLER, SERVICE, MODEL = high priority for "how" questions
    - ROUTE = high priority for "where is endpoint" questions
    - VIEW, TEMPLATE, ASSET = low priority for logic questions
    """
    # Core logic (highest priority for "how does X work" questions)
    CONTROLLER = "controller"
    SERVICE = "service"
    REPOSITORY = "repository"
    MODEL = "model"
    
    # Routing/API
    ROUTE = "route"
    MIDDLEWARE = "middleware"
    
    # Auth/Security
    AUTH = "auth"
    POLICY = "policy"
    
    # Configuration
    CONFIG = "config"
    MIGRATION = "migration"
    
    # Presentation (lower priority for logic questions)
    VIEW = "view"
    TEMPLATE = "template"
    COMPONENT = "component"
    ASSET = "asset"  # CSS, JS assets
    
    # Jobs/Events
    JOB = "job"
    EVENT = "event"
    LISTENER = "listener"
    
    # Testing
    TEST = "test"
    
    # Documentation
    DOC = "doc"
    
    # Unknown/Other
    OTHER = "other"


# Priority scores for categories (used in retrieval boosting)
# Higher = more likely to contain implementation logic
CATEGORY_PRIORITY = {
    FileCategory.CONTROLLER: 1.0,
    FileCategory.SERVICE: 1.0,
    FileCategory.REPOSITORY: 1.0,
    FileCategory.AUTH: 1.0,
    FileCategory.MIDDLEWARE: 0.95,
    FileCategory.MODEL: 0.9,
    FileCategory.POLICY: 0.9,
    FileCategory.ROUTE: 0.85,
    FileCategory.JOB: 0.8,
    FileCategory.EVENT: 0.8,
    FileCategory.LISTENER: 0.8,
    FileCategory.MIGRATION: 0.7,
    FileCategory.CONFIG: 0.6,
    FileCategory.COMPONENT: 0.5,
    FileCategory.TEST: 0.4,
    FileCategory.DOC: 0.3,
    FileCategory.VIEW: 0.25,      # Views/templates get lower priority
    FileCategory.TEMPLATE: 0.25,  # for "how does X work" questions
    FileCategory.ASSET: 0.1,
    FileCategory.OTHER: 0.5,
}


@dataclass
class FrameworkPaths:
    """Framework-specific path patterns for file classification."""
    name: str
    patterns: Dict[FileCategory, List[str]]  # category -> list of glob patterns


# Framework-specific path patterns
FRAMEWORK_PATTERNS: Dict[str, FrameworkPaths] = {
    "laravel": FrameworkPaths(
        name="laravel",
        patterns={
            FileCategory.CONTROLLER: [
                "app/Http/Controllers/**/*.php",
                "app/Http/Controllers/*.php",
            ],
            FileCategory.MODEL: [
                "app/Models/**/*.php",
                "app/Models/*.php",
            ],
            FileCategory.MIDDLEWARE: [
                "app/Http/Middleware/**/*.php",
                "app/Http/Middleware/*.php",
            ],
            FileCategory.SERVICE: [
                "app/Services/**/*.php",
                "app/Services/*.php",
            ],
            FileCategory.REPOSITORY: [
                "app/Repositories/**/*.php",
                "app/Repositories/*.php",
            ],
            FileCategory.ROUTE: [
                "routes/*.php",
            ],
            FileCategory.VIEW: [
                "resources/views/**/*.blade.php",
                "resources/views/**/*.php",
            ],
            FileCategory.TEMPLATE: [
                "resources/views/emails/**/*.blade.php",  # Email templates
                "resources/views/mail/**/*.blade.php",
                "resources/views/components/**/*.blade.php",
            ],
            FileCategory.CONFIG: [
                "config/*.php",
            ],
            FileCategory.MIGRATION: [
                "database/migrations/*.php",
            ],
            FileCategory.JOB: [
                "app/Jobs/**/*.php",
                "app/Jobs/*.php",
            ],
            FileCategory.EVENT: [
                "app/Events/**/*.php",
                "app/Events/*.php",
            ],
            FileCategory.LISTENER: [
                "app/Listeners/**/*.php",
                "app/Listeners/*.php",
            ],
            FileCategory.POLICY: [
                "app/Policies/**/*.php",
                "app/Policies/*.php",
            ],
            FileCategory.AUTH: [
                "app/Http/Controllers/Auth/**/*.php",
                "app/Http/Controllers/Auth/*.php",
            ],
            FileCategory.TEST: [
                "tests/**/*.php",
            ],
            FileCategory.ASSET: [
                "resources/js/**/*",
                "resources/css/**/*",
                "public/**/*",
            ],
        }
    ),
    "django": FrameworkPaths(
        name="django",
        patterns={
            FileCategory.CONTROLLER: [
                "*/views.py",
                "*/api/views.py",
            ],
            FileCategory.MODEL: [
                "*/models.py",
                "*/models/*.py",
            ],
            FileCategory.ROUTE: [
                "*/urls.py",
            ],
            FileCategory.SERVICE: [
                "*/services.py",
                "*/services/*.py",
            ],
            FileCategory.MIDDLEWARE: [
                "*/middleware.py",
                "*/middleware/*.py",
            ],
            FileCategory.TEMPLATE: [
                "*/templates/**/*.html",
                "templates/**/*.html",
            ],
            FileCategory.CONFIG: [
                "*/settings.py",
                "*/settings/*.py",
            ],
            FileCategory.MIGRATION: [
                "*/migrations/*.py",
            ],
            FileCategory.TEST: [
                "*/tests.py",
                "*/tests/*.py",
                "tests/**/*.py",
            ],
            FileCategory.AUTH: [
                "*/auth.py",
                "*/authentication.py",
            ],
        }
    ),
    "fastapi": FrameworkPaths(
        name="fastapi",
        patterns={
            FileCategory.ROUTE: [
                "*/routers/*.py",
                "*/routes/*.py",
                "*/api/*.py",
            ],
            FileCategory.MODEL: [
                "*/models/*.py",
                "*/schemas/*.py",
            ],
            FileCategory.SERVICE: [
                "*/services/*.py",
            ],
            FileCategory.MIDDLEWARE: [
                "*/middleware/*.py",
            ],
            FileCategory.CONFIG: [
                "*/config.py",
                "*/settings.py",
            ],
            FileCategory.TEST: [
                "tests/**/*.py",
            ],
            FileCategory.AUTH: [
                "*/auth/*.py",
                "*/dependencies/auth.py",
            ],
        }
    ),
    "spring": FrameworkPaths(
        name="spring",
        patterns={
            FileCategory.CONTROLLER: [
                "**/controller/**/*.java",
                "**/controllers/**/*.java",
                "**/*Controller.java",
            ],
            FileCategory.SERVICE: [
                "**/service/**/*.java",
                "**/services/**/*.java",
                "**/*Service.java",
                "**/*ServiceImpl.java",
            ],
            FileCategory.REPOSITORY: [
                "**/repository/**/*.java",
                "**/repositories/**/*.java",
                "**/*Repository.java",
            ],
            FileCategory.MODEL: [
                "**/model/**/*.java",
                "**/models/**/*.java",
                "**/entity/**/*.java",
                "**/entities/**/*.java",
            ],
            FileCategory.CONFIG: [
                "**/config/**/*.java",
                "**/*Config.java",
                "**/*Configuration.java",
            ],
            FileCategory.TEST: [
                "**/test/**/*.java",
                "**/*Test.java",
                "**/*Tests.java",
            ],
            FileCategory.AUTH: [
                "**/security/**/*.java",
                "**/auth/**/*.java",
            ],
        }
    ),
    "rails": FrameworkPaths(
        name="rails",
        patterns={
            FileCategory.CONTROLLER: [
                "app/controllers/**/*.rb",
            ],
            FileCategory.MODEL: [
                "app/models/**/*.rb",
            ],
            FileCategory.VIEW: [
                "app/views/**/*.erb",
                "app/views/**/*.html.erb",
            ],
            FileCategory.TEMPLATE: [
                "app/views/**/mailer/**/*.erb",
                "app/views/layouts/**/*.erb",
            ],
            FileCategory.ROUTE: [
                "config/routes.rb",
            ],
            FileCategory.SERVICE: [
                "app/services/**/*.rb",
            ],
            FileCategory.JOB: [
                "app/jobs/**/*.rb",
            ],
            FileCategory.MIDDLEWARE: [
                "app/middleware/**/*.rb",
            ],
            FileCategory.CONFIG: [
                "config/**/*.rb",
            ],
            FileCategory.MIGRATION: [
                "db/migrate/**/*.rb",
            ],
            FileCategory.TEST: [
                "test/**/*.rb",
                "spec/**/*.rb",
            ],
            FileCategory.POLICY: [
                "app/policies/**/*.rb",
            ],
        }
    ),
    "express": FrameworkPaths(
        name="express",
        patterns={
            FileCategory.ROUTE: [
                "**/routes/**/*.js",
                "**/routes/**/*.ts",
            ],
            FileCategory.CONTROLLER: [
                "**/controllers/**/*.js",
                "**/controllers/**/*.ts",
            ],
            FileCategory.MODEL: [
                "**/models/**/*.js",
                "**/models/**/*.ts",
            ],
            FileCategory.SERVICE: [
                "**/services/**/*.js",
                "**/services/**/*.ts",
            ],
            FileCategory.MIDDLEWARE: [
                "**/middleware/**/*.js",
                "**/middleware/**/*.ts",
            ],
            FileCategory.CONFIG: [
                "**/config/**/*.js",
                "**/config/**/*.ts",
            ],
            FileCategory.TEST: [
                "**/test/**/*.js",
                "**/tests/**/*.js",
                "**/*.test.js",
                "**/*.spec.js",
            ],
            FileCategory.AUTH: [
                "**/auth/**/*.js",
                "**/auth/**/*.ts",
            ],
        }
    ),
}

# Generic patterns (fallback when no framework detected)
GENERIC_PATTERNS: Dict[FileCategory, List[str]] = {
    FileCategory.CONTROLLER: [
        "**/controllers/**/*",
        "**/*Controller.*",
        "**/*controller.*",
    ],
    FileCategory.SERVICE: [
        "**/services/**/*",
        "**/*Service.*",
        "**/*service.*",
    ],
    FileCategory.MODEL: [
        "**/models/**/*",
        "**/*Model.*",
        "**/*model.*",
    ],
    FileCategory.REPOSITORY: [
        "**/repositories/**/*",
        "**/*Repository.*",
        "**/*repository.*",
    ],
    FileCategory.ROUTE: [
        "**/routes/**/*",
        "**/routing/**/*",
        "**/*routes.*",
    ],
    FileCategory.VIEW: [
        "**/views/**/*",
        "**/templates/**/*",
    ],
    FileCategory.TEMPLATE: [
        "**/*.blade.php",
        "**/*.ejs",
        "**/*.jinja2",
        "**/*.hbs",
        "**/emails/**/*",
        "**/mail/**/*",
    ],
    FileCategory.CONFIG: [
        "**/config/**/*",
        "**/*config.*",
        "**/*.config.*",
    ],
    FileCategory.MIGRATION: [
        "**/migrations/**/*",
        "**/migrate/**/*",
    ],
    FileCategory.TEST: [
        "**/test/**/*",
        "**/tests/**/*",
        "**/*_test.*",
        "**/*Test.*",
        "**/*.test.*",
        "**/*.spec.*",
    ],
    FileCategory.MIDDLEWARE: [
        "**/middleware/**/*",
        "**/*Middleware.*",
    ],
    FileCategory.AUTH: [
        "**/auth/**/*",
        "**/Auth/**/*",
        "**/authentication/**/*",
    ],
    FileCategory.DOC: [
        "**/*.md",
        "**/docs/**/*",
        "**/documentation/**/*",
        "**/README*",
    ],
    FileCategory.ASSET: [
        "**/*.css",
        "**/*.scss",
        "**/*.less",
        "**/public/**/*",
        "**/static/**/*",
        "**/assets/**/*",
    ],
}


class FileClassifier:
    """
    Classifies files into semantic categories based on path patterns.
    
    Used to apply retrieval score adjustments based on file type.
    """
    
    def __init__(self, detected_frameworks: Optional[List[str]] = None):
        """
        Initialize classifier with optional framework hints.
        
        Args:
            detected_frameworks: List of detected framework names (e.g., ["laravel"])
        """
        self.detected_frameworks = detected_frameworks or []
    
    def classify(self, file_path: str) -> FileCategory:
        """
        Classify a file into a semantic category.
        
        Args:
            file_path: Path to the file (relative or absolute)
            
        Returns:
            FileCategory enum value
        """
        # Normalize path for matching
        normalized = file_path.replace("\\", "/").lower()
        
        # Try framework-specific patterns first
        for framework in self.detected_frameworks:
            if framework in FRAMEWORK_PATTERNS:
                category = self._match_patterns(
                    normalized, 
                    FRAMEWORK_PATTERNS[framework].patterns
                )
                if category != FileCategory.OTHER:
                    return category
        
        # Fall back to generic patterns
        return self._match_patterns(normalized, GENERIC_PATTERNS)
    
    def _match_patterns(
        self, 
        file_path: str, 
        patterns: Dict[FileCategory, List[str]]
    ) -> FileCategory:
        """Match file path against pattern dictionary."""
        for category, category_patterns in patterns.items():
            for pattern in category_patterns:
                pattern = pattern.lower()
                if fnmatch.fnmatch(file_path, pattern):
                    return category
        return FileCategory.OTHER
    
    def get_priority(self, file_path: str) -> float:
        """
        Get retrieval priority score for a file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Priority score (0.0 to 1.0)
        """
        category = self.classify(file_path)
        return CATEGORY_PRIORITY.get(category, 0.5)
    
    def get_category_and_priority(self, file_path: str) -> tuple[FileCategory, float]:
        """
        Get both category and priority for a file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Tuple of (FileCategory, priority_score)
        """
        category = self.classify(file_path)
        priority = CATEGORY_PRIORITY.get(category, 0.5)
        return category, priority


def classify_file(file_path: str, frameworks: Optional[List[str]] = None) -> FileCategory:
    """
    Convenience function to classify a single file.
    
    Args:
        file_path: Path to the file
        frameworks: Optional list of detected framework names
        
    Returns:
        FileCategory enum value
    """
    classifier = FileClassifier(frameworks)
    return classifier.classify(file_path)


def get_file_priority(file_path: str, frameworks: Optional[List[str]] = None) -> float:
    """
    Convenience function to get priority score for a file.
    
    Args:
        file_path: Path to the file
        frameworks: Optional list of detected framework names
        
    Returns:
        Priority score (0.0 to 1.0)
    """
    classifier = FileClassifier(frameworks)
    return classifier.get_priority(file_path)
