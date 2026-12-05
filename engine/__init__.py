"""Subparts measurement engine: pure vision + measurement logic.

Depends only on numpy and OpenCV - no UI, camera, or database code - so it can be
dropped into the parent project on its own.
"""
from .core import (
    LineMeasureEngine,
    MeasurementEngine,
    MeasurementResult,
    TeachResult,
    average_frames,
)
from .models import BackgroundModel, JigConfig, Recipe, Status
from .vision.calibration import Calibration

__version__ = "0.1.0"

__all__ = [
    "BackgroundModel",
    "Calibration",
    "JigConfig",
    "LineMeasureEngine",
    "MeasurementEngine",
    "MeasurementResult",
    "Recipe",
    "Status",
    "TeachResult",
    "average_frames",
]
