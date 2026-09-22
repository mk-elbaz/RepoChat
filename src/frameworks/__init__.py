"""
Framework extraction system.

Provides pluggable framework detection and symbol extraction for
web frameworks like Laravel, Django, Flask, Express, Spring, etc.
"""

from .symbols import FrameworkSymbol, FrameworkSymbolType, FrameworkInfo, FrameworkAnalysis
from .detector import FrameworkDetector, FRAMEWORK_SIGNATURES
from .registry import FrameworkRegistry
from .base import FrameworkExtractor
from .file_classifier import FileClassifier, FileCategory, classify_file, get_file_priority

__all__ = [
    "FrameworkSymbol",
    "FrameworkSymbolType", 
    "FrameworkInfo",
    "FrameworkAnalysis",
    "FrameworkDetector",
    "FrameworkRegistry",
    "FrameworkExtractor",
    "FRAMEWORK_SIGNATURES",
    "FileClassifier",
    "FileCategory",
    "classify_file",
    "get_file_priority",
]
