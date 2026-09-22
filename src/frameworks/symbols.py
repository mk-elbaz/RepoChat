"""
Framework-agnostic symbol types that work across all frameworks.

Defines universal types for routes, controllers, middleware, models,
services, and other framework-specific constructs.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from enum import Enum


class FrameworkSymbolType(Enum):
    """Types of framework-specific symbols."""
    # Routing
    ROUTE = "route"
    ROUTE_GROUP = "route_group"
    RESOURCE = "resource"  # RESTful resource routes (Rails)
    
    # Controllers/Handlers
    CONTROLLER = "controller"
    ACTION = "action"  # Controller method
    HANDLER = "handler"  # Function-based handler
    VIEW = "view"  # Django/Rails view
    
    # Middleware
    MIDDLEWARE = "middleware"
    MIDDLEWARE_GROUP = "middleware_group"
    GUARD = "guard"  # Auth guards
    FILTER = "filter"  # Request filters
    
    # Models/Data
    MODEL = "model"
    ENTITY = "entity"
    SCHEMA = "schema"
    MIGRATION = "migration"
    SERIALIZER = "serializer"
    RELATIONSHIP = "relationship"  # Model associations
    SCOPE = "scope"  # Rails/Eloquent scopes
    
    # Services/DI
    SERVICE = "service"
    PROVIDER = "provider"
    REPOSITORY = "repository"
    FACTORY = "factory"
    INJECTABLE = "injectable"
    
    # Auth/Security
    POLICY = "policy"
    GATE = "gate"
    PERMISSION = "permission"
    ROLE = "role"
    AUTH = "auth"  # Auth configuration (Devise, etc.)
    
    # Configuration
    CONFIG = "config"
    CONFIGURATION = "configuration"  # Spring @Configuration
    ENV_VAR = "env_var"
    SETTING = "setting"
    
    # Events
    EVENT = "event"
    LISTENER = "listener"
    SUBSCRIBER = "subscriber"
    SIGNAL = "signal"  # Django signals
    
    # Jobs/Tasks
    JOB = "job"
    COMMAND = "command"
    TASK = "task"
    QUEUE = "queue"
    
    # Validation
    VALIDATOR = "validator"
    FORM_REQUEST = "form_request"
    FORM = "form"
    
    # Templates
    TEMPLATE = "template"
    COMPONENT = "component"
    
    # Testing
    TEST = "test"
    FIXTURE = "fixture"


class HttpMethod(Enum):
    """HTTP methods for routes."""
    GET = "GET"
    POST = "POST"
    PUT = "PUT"
    PATCH = "PATCH"
    DELETE = "DELETE"
    OPTIONS = "OPTIONS"
    HEAD = "HEAD"
    ANY = "ANY"


@dataclass
class FrameworkSymbol:
    """
    A framework-specific symbol extracted from code.
    
    This is the universal output format for all framework extractors.
    """
    # Identity
    name: str
    symbol_type: FrameworkSymbolType
    framework: str  # "laravel", "django", "express", etc.
    
    # Location
    file_path: str
    line_start: int
    line_end: int
    
    # Common metadata (all optional, depends on symbol type)
    http_methods: List[str] = field(default_factory=list)  # For routes
    url_pattern: Optional[str] = None  # For routes
    handler: Optional[str] = None  # "UserController@index" or "users.views.list"
    middleware: List[str] = field(default_factory=list)
    
    # Relationships
    parent: Optional[str] = None  # Parent class/group
    dependencies: List[str] = field(default_factory=list)  # Injected services
    
    # Documentation
    docstring: Optional[str] = None
    decorators: List[str] = field(default_factory=list)
    
    # Raw data for framework-specific details
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "name": self.name,
            "type": self.symbol_type.value,
            "framework": self.framework,
            "file_path": self.file_path,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "http_methods": self.http_methods,
            "url_pattern": self.url_pattern,
            "handler": self.handler,
            "middleware": self.middleware,
            "parent": self.parent,
            "dependencies": self.dependencies,
            "decorators": self.decorators,
            "metadata": self.metadata,
        }
    
    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "FrameworkSymbol":
        """Deserialize from dictionary."""
        return FrameworkSymbol(
            name=data["name"],
            symbol_type=FrameworkSymbolType(data["type"]),
            framework=data["framework"],
            file_path=data["file_path"],
            line_start=data["line_start"],
            line_end=data["line_end"],
            http_methods=data.get("http_methods", []),
            url_pattern=data.get("url_pattern"),
            handler=data.get("handler"),
            middleware=data.get("middleware", []),
            parent=data.get("parent"),
            dependencies=data.get("dependencies", []),
            decorators=data.get("decorators", []),
            metadata=data.get("metadata", {}),
        )
    
    def generate_node_id(self) -> str:
        """Generate a unique node ID for the knowledge graph."""
        return f"FRAMEWORK:{self.framework.upper()}:{self.symbol_type.value.upper()}:{self.file_path}:{self.name}"


@dataclass 
class FrameworkInfo:
    """Information about a detected framework."""
    name: str  # "laravel", "django", etc.
    version: Optional[str] = None
    language: str = ""  # "php", "python", etc.
    confidence: float = 0.0  # 0.0 - 1.0
    detection_sources: List[str] = field(default_factory=list)
    
    # Framework-specific paths
    routes_paths: List[str] = field(default_factory=list)
    controllers_paths: List[str] = field(default_factory=list)
    models_paths: List[str] = field(default_factory=list)
    config_paths: List[str] = field(default_factory=list)
    views_paths: List[str] = field(default_factory=list)
    middleware_paths: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "language": self.language,
            "confidence": self.confidence,
            "detection_sources": self.detection_sources,
            "routes_paths": self.routes_paths,
            "controllers_paths": self.controllers_paths,
            "models_paths": self.models_paths,
            "config_paths": self.config_paths,
            "views_paths": self.views_paths,
            "middleware_paths": self.middleware_paths,
        }


@dataclass
class FrameworkAnalysis:
    """Complete framework analysis result for a repository."""
    frameworks: List[FrameworkInfo] = field(default_factory=list)
    symbols: List[FrameworkSymbol] = field(default_factory=list)
    
    def get_by_type(self, symbol_type: FrameworkSymbolType) -> List[FrameworkSymbol]:
        """Get all symbols of a specific type."""
        return [s for s in self.symbols if s.symbol_type == symbol_type]
    
    def get_by_framework(self, framework: str) -> List[FrameworkSymbol]:
        """Get all symbols for a specific framework."""
        return [s for s in self.symbols if s.framework == framework]
    
    @property
    def routes(self) -> List[FrameworkSymbol]:
        """Get all route symbols."""
        return self.get_by_type(FrameworkSymbolType.ROUTE)
    
    @property
    def controllers(self) -> List[FrameworkSymbol]:
        """Get all controller symbols."""
        return [s for s in self.symbols if s.symbol_type in (
            FrameworkSymbolType.CONTROLLER, FrameworkSymbolType.ACTION
        )]
    
    @property
    def middleware(self) -> List[FrameworkSymbol]:
        """Get all middleware symbols."""
        return [s for s in self.symbols if s.symbol_type in (
            FrameworkSymbolType.MIDDLEWARE, FrameworkSymbolType.MIDDLEWARE_GROUP
        )]
    
    @property
    def models(self) -> List[FrameworkSymbol]:
        """Get all model symbols."""
        return [s for s in self.symbols if s.symbol_type in (
            FrameworkSymbolType.MODEL, FrameworkSymbolType.ENTITY
        )]
    
    @property
    def services(self) -> List[FrameworkSymbol]:
        """Get all service symbols."""
        return [s for s in self.symbols if s.symbol_type in (
            FrameworkSymbolType.SERVICE, FrameworkSymbolType.PROVIDER, FrameworkSymbolType.REPOSITORY
        )]
    
    @property
    def roles(self) -> List[FrameworkSymbol]:
        """Get all role/permission symbols."""
        return [s for s in self.symbols if s.symbol_type in (
            FrameworkSymbolType.ROLE, FrameworkSymbolType.PERMISSION, FrameworkSymbolType.GATE
        )]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "frameworks": [f.to_dict() for f in self.frameworks],
            "symbols": [s.to_dict() for s in self.symbols],
        }
    
    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "FrameworkAnalysis":
        return FrameworkAnalysis(
            frameworks=[
                FrameworkInfo(**f) for f in data.get("frameworks", [])
            ],
            symbols=[
                FrameworkSymbol.from_dict(s) for s in data.get("symbols", [])
            ],
        )
