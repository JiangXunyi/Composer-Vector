"""
Composerito: Standardized NotaGen steering and activation analysis package.

This package provides:
1. Standardized paths for consistent file organization
2. Clean Producer/Consumer architecture for generation 
3. Last-patch activation extraction per layer
4. Cross-run composer-wise analysis with dimensionality reduction

Usage:
    from composerito.steer.steering_notagen import run_steering_experiment
    from composerito.analysis import run_analysis_pipeline
"""

from .utils import paths
from .scripts import generation
from .steer import activation_collector
from .utils import metadata
from .scripts import analysis

__version__ = "1.0.0"
__all__ = [
    "paths", 
    "generation", 
    "activation_collector", 
    "metadata", 
    "analysis"
]
