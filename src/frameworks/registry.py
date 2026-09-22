"""
Registry for framework extractors.

Handles registration, detection, and orchestration of framework extractors.
"""

from typing import Dict, List, Type, Optional
import logging

from .base import FrameworkExtractor
from .symbols import FrameworkInfo, FrameworkSymbol, FrameworkAnalysis
from .detector import FrameworkDetector

logger = logging.getLogger(__name__)


class FrameworkRegistry:
    """
    Central registry for framework extractors.
    
    Handles:
    - Registering extractors for each framework
    - Auto-detecting frameworks in a repository
    - Orchestrating extraction across all detected frameworks
    """
    
    _instance: Optional['FrameworkRegistry'] = None
    
    def __init__(self):
        self._extractors: Dict[str, Type[FrameworkExtractor]] = {}
        self._detector = FrameworkDetector()
        self._parser = None
    
    @classmethod
    def get_instance(cls) -> 'FrameworkRegistry':
        """Get singleton instance."""
        if cls._instance is None:
            cls._instance = cls()
            cls._instance._register_defaults()
        return cls._instance
    
    def _register_defaults(self):
        """Register all built-in extractors."""
        # Import extractors here to avoid circular imports
        try:
            from .extractors.laravel import LaravelExtractor
            self.register("laravel", LaravelExtractor)
        except ImportError as e:
            logger.debug(f"Laravel extractor not available: {e}")
        
        try:
            from .extractors.django import DjangoExtractor
            self.register("django", DjangoExtractor)
        except ImportError as e:
            logger.debug(f"Django extractor not available: {e}")
        
        try:
            from .extractors.flask import FlaskExtractor
            self.register("flask", FlaskExtractor)
        except ImportError as e:
            logger.debug(f"Flask extractor not available: {e}")
        
        try:
            from .extractors.fastapi import FastAPIExtractor
            self.register("fastapi", FastAPIExtractor)
        except ImportError as e:
            logger.debug(f"FastAPI extractor not available: {e}")
        
        try:
            from .extractors.express import ExpressExtractor
            self.register("express", ExpressExtractor)
        except ImportError as e:
            logger.debug(f"Express extractor not available: {e}")
        
        try:
            from .extractors.spring import SpringExtractor
            self.register("spring", SpringExtractor)
        except ImportError as e:
            logger.debug(f"Spring extractor not available: {e}")
        
        try:
            from .extractors.rails import RailsExtractor
            self.register("rails", RailsExtractor)
        except ImportError as e:
            logger.debug(f"Rails extractor not available: {e}")
    
    def set_parser(self, parser) -> None:
        """Set the tree-sitter parser to use for extraction."""
        self._parser = parser
    
    def register(
        self,
        framework_name: str,
        extractor_class: Type[FrameworkExtractor]
    ) -> None:
        """
        Register an extractor for a framework.
        
        Args:
            framework_name: Name of the framework (e.g., "laravel", "django")
            extractor_class: FrameworkExtractor subclass
        """
        self._extractors[framework_name.lower()] = extractor_class
        logger.debug(f"Registered extractor for framework: {framework_name}")
    
    def get_extractor(self, framework_name: str) -> Optional[FrameworkExtractor]:
        """Get an extractor instance for a framework."""
        extractor_class = self._extractors.get(framework_name.lower())
        if extractor_class:
            return extractor_class(tree_sitter_parser=self._parser)
        return None
    
    def detect_frameworks(
        self,
        file_paths: List[str],
        file_contents: Dict[str, str] = None
    ) -> List[FrameworkInfo]:
        """Detect frameworks in a repository."""
        return self._detector.detect(file_paths, file_contents or {})
    
    def analyze(
        self,
        file_paths: List[str],
        file_contents: Dict[str, str],
        frameworks: List[FrameworkInfo] = None
    ) -> FrameworkAnalysis:
        """
        Perform complete framework analysis on a repository.
        
        Args:
            file_paths: All file paths in the repository
            file_contents: Dict of {path: content} for all files
            frameworks: Optional pre-detected frameworks
        
        Returns:
            FrameworkAnalysis with all extracted symbols
        """
        # Detect frameworks if not provided
        if frameworks is None:
            frameworks = self.detect_frameworks(file_paths, file_contents)
        
        analysis = FrameworkAnalysis(frameworks=frameworks)
        
        # Process each detected framework
        for framework_info in frameworks:
            extractor = self.get_extractor(framework_info.name)
            if not extractor:
                logger.debug(f"No extractor for framework: {framework_info.name}")
                continue
            
            logger.info(f"Extracting {framework_info.name} symbols...")
            framework_symbols = []
            
            # Process relevant files
            for file_path in file_paths:
                if not extractor.should_process_file(file_path):
                    continue
                
                content = file_contents.get(file_path, "")
                if not content:
                    continue
                
                try:
                    symbols = extractor.extract(file_path, content, framework_info)
                    framework_symbols.extend(symbols)
                except Exception as e:
                    logger.warning(f"Error extracting from {file_path}: {e}")
            
            # Post-process for relationships
            framework_symbols = extractor.post_process(framework_symbols, file_contents)
            
            # Add to analysis
            analysis.symbols.extend(framework_symbols)
        
        logger.info(
            f"Framework analysis complete: {len(analysis.symbols)} symbols from "
            f"{len(frameworks)} frameworks"
        )
        
        return analysis
    
    @property
    def supported_frameworks(self) -> List[str]:
        """List all supported frameworks."""
        return list(self._extractors.keys())
