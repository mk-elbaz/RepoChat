"""
Framework extractors for various web frameworks.
"""

from .laravel import LaravelExtractor
from .django import DjangoExtractor
from .flask import FlaskExtractor
from .fastapi import FastAPIExtractor
from .express import ExpressExtractor
from .spring import SpringExtractor
from .rails import RailsExtractor

__all__ = [
    "LaravelExtractor",
    "DjangoExtractor",
    "FlaskExtractor",
    "FastAPIExtractor",
    "ExpressExtractor",
    "SpringExtractor",
    "RailsExtractor",
]
