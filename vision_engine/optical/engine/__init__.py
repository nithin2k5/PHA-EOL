"""
vision_engine/optical/engine
============================
The optical measurement engine, taken from the OpticalMeasurement project
(its core/ package, at commit 60f83f8) with only its imports made relative
to this package. It depends on numpy and OpenCV alone: no UI, camera or
database code.

It finds three points along the cable, P1 the cap's tip, P2 where the foam
starts and P3 where it ends, and measures A = P1-P2 (the cap) and B = P2-P3
(the foam) in millimetres, each judged against its limits. The cap is found
by its taught appearance, and the foam as the thick, textured part after it.

It has since been changed here (a cap turned at its sleeve, the foam found by
its look, the scale from two points only), so don't copy core/ over it.
Its settings file and calibration store (config.py,
calibration.py) are not used: vision_engine/optical/optical_check.py keeps
each camera's scale and each part's settings in vision_models/.
"""
from .annotator import annotate
from .calibration import CalibrationData, CalibrationError, scale_from_points, with_scale
from .cap_reference import CONTEXT_PX, cut_reference, library_entry
from .config import AppSettings, DetectionSettings, ToleranceSettings
from .measurement_engine import InspectionResult, MeasurementEngine, Status

__all__ = [
    "AppSettings",
    "CONTEXT_PX",
    "CalibrationData",
    "CalibrationError",
    "DetectionSettings",
    "InspectionResult",
    "MeasurementEngine",
    "Status",
    "ToleranceSettings",
    "annotate",
    "cut_reference",
    "library_entry",
    "scale_from_points",
    "with_scale",
]
