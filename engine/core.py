"""MeasurementEngine - the single entry point for the app and, later, the parent project."""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Sequence

import cv2
import numpy as np

from .models import BackgroundModel, JigConfig, Recipe, Status
from .vision import fiducials, overlay
from .vision.axis import Axis
from .vision.calibration import Calibration
from .vision.line_profile import CONDUIT_MM, detect_on_line
from .vision.pipeline import Detection, detect
from .vision.segmentation import part_score

PAPER_FRACTION = 0.3        # share of background-paper pixels around the guide line to use the paper method


@dataclass
class MeasurementResult:
    status: Status
    a_mm: float | None = None
    b_mm: float | None = None
    a_ok: bool | None = None
    b_ok: bool | None = None
    message: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    cycle_ms: float = 0.0
    calibrated: bool = True
    unit: str = "mm"                       # "px" when measured without any scale (test mode)
    detection: Detection | None = None
    image: np.ndarray | None = None        # averaged, undistorted
    overlay: np.ndarray | None = None


@dataclass
class TeachResult:
    recipe: Recipe          # proposed recipe with learnt widths / fitting position
    result: MeasurementResult


def average_frames(frames: Sequence[np.ndarray]) -> np.ndarray:
    if not frames:
        raise ValueError("No frames")
    if len(frames) == 1:
        return frames[0]
    acc = np.zeros(frames[0].shape, np.uint16)
    for f in frames:
        np.add(acc, f, out=acc, casting="unsafe")
    return cv2.convertScaleAbs(acc, alpha=1.0 / len(frames))


class MeasurementEngine:
    def __init__(self, jig: JigConfig, calibration: Calibration):
        self.jig = jig
        self.calibration = calibration

    def measure_frames(self, frames: Sequence[np.ndarray], recipe: Recipe) -> MeasurementResult:
        t0 = time.perf_counter()
        try:
            image = self.calibration.undistort(average_frames(frames))
        except ValueError as exc:
            return MeasurementResult(Status.ERROR, message=str(exc))
        result = self._measure(image, recipe)
        result.cycle_ms = (time.perf_counter() - t0) * 1000.0
        return result

    def measure_image(self, image: np.ndarray, recipe: Recipe) -> MeasurementResult:
        return self.measure_frames([image], recipe)

    def _measure(self, image: np.ndarray, recipe: Recipe) -> MeasurementResult:
        cal = self.calibration
        calibrated = cal.method != "manual"
        ok, _, msg = fiducials.check(image, cal.fiducials)
        if not ok:
            return MeasurementResult(Status.ERROR, message=msg, image=image, overlay=image, calibrated=calibrated)

        det = detect(image, self.jig, recipe, cal.mm_per_px)
        if not det.ok:
            res = MeasurementResult(Status.ERROR, message=det.error or "Detection failed", detection=det,
                                    image=image, calibrated=calibrated)
            res.overlay = overlay.draw(image, det, cal.mm_per_px, None, None, None, None)
            return res

        a = cal.distance_mm(det.fitting.point, det.foam_near.point)
        b = cal.distance_mm(det.foam_near.point, det.foam_far.point)
        a_lo, a_hi = recipe.a_limits()
        b_lo, b_hi = recipe.b_limits()
        a_ok = a_lo <= a <= a_hi
        b_ok = b_lo <= b <= b_hi
        status = Status.OK if (a_ok and b_ok) else Status.NG
        parts = []
        if not a_ok:
            parts.append(f"A {'low' if a < a_lo else 'high'}")
        if not b_ok:
            parts.append(f"B {'low' if b < b_lo else 'high'}")
        res = MeasurementResult(status, a, b, a_ok, b_ok, ", ".join(parts), detection=det, image=image,
                                calibrated=calibrated)
        res.overlay = overlay.draw(image, det, cal.mm_per_px, a, b, a_ok, b_ok)
        return res

    def teach(self, frames: Sequence[np.ndarray], recipe: Recipe) -> TeachResult:
        """Measure a known good part with generic settings and learn its widths and fitting position."""
        generic = replace(recipe, fitting_expected_px=None, fitting_width_mm=Recipe.fitting_width_mm,
                          conduit_width_mm=Recipe.conduit_width_mm, foam_width_mm=Recipe.foam_width_mm)
        result = self.measure_frames(frames, generic)
        det = result.detection
        if det is None or not det.ok:
            return TeachResult(recipe, result)
        learnt = replace(
            recipe,
            fitting_expected_px=det.fitting.point,
            fitting_width_mm=round(det.fitting.high_mm, 2),
            conduit_width_mm=round(det.foam_near.low_mm, 2),
            foam_width_mm=round(det.foam_near.high_mm, 2),
        )
        return TeachResult(learnt, result)


class LineMeasureEngine:
    """Test-mode engine for arbitrary photos: no calibration, jig setup or part number required.

    Uses a guide line drawn along the cable. If the cable lies on the coloured background paper, the
    production (thickness against paper) method runs inside the area around the line; otherwise the
    background-independent profile method (vision/line_profile.py). Results are in mm when a scale is
    given, otherwise in pixels. OK/NG is only decided when a recipe and a scale are given.
    """

    def __init__(self, line: tuple[float, float, float, float], mm_per_px: float | None = None):
        self.line = line
        self.mm_per_px = mm_per_px
        self.jig = JigConfig(frames_to_average=1)

    def measure_image(self, image: np.ndarray, recipe: Recipe | None = None) -> MeasurementResult:
        return self.measure_frames([image], recipe)

    def measure_frames(self, frames: Sequence[np.ndarray], recipe: Recipe | None = None) -> MeasurementResult:
        t0 = time.perf_counter()
        image = average_frames(frames)
        det, internal_scale = self._detect_on_paper(image, recipe) or detect_on_line(
            image, self.line, recipe.foam_index if recipe else 1, self.mm_per_px)
        unit = "mm" if self.mm_per_px else "px"
        res = MeasurementResult(Status.ERROR, detection=det, image=image, calibrated=False, unit=unit)
        if not det.ok:
            res.message = det.error or "Detection failed"
            res.overlay = overlay.draw(image, det, internal_scale, None, None, None, None)
        else:
            k = self.mm_per_px or 1.0
            res.a_mm = float(np.linalg.norm(np.subtract(det.foam_near.point, det.fitting.point))) * k
            res.b_mm = float(np.linalg.norm(np.subtract(det.foam_far.point, det.foam_near.point))) * k
            res.status = Status.OK
            if recipe is not None and self.mm_per_px:
                a_lo, a_hi = recipe.a_limits()
                b_lo, b_hi = recipe.b_limits()
                res.a_ok = a_lo <= res.a_mm <= a_hi
                res.b_ok = b_lo <= res.b_mm <= b_hi
                res.status = Status.OK if (res.a_ok and res.b_ok) else Status.NG
                parts = []
                if not res.a_ok:
                    parts.append(f"A {'low' if res.a_mm < a_lo else 'high'}")
                if not res.b_ok:
                    parts.append(f"B {'low' if res.b_mm < b_lo else 'high'}")
                res.message = ", ".join(parts)
            res.overlay = overlay.draw(image, det, internal_scale, res.a_mm, res.b_mm, res.a_ok, res.b_ok, unit)
        res.cycle_ms = (time.perf_counter() - t0) * 1000.0
        return res

    def _detect_on_paper(self, image: np.ndarray, recipe: Recipe | None) -> tuple[Detection, float] | None:
        """Production method around the guide line, if the cable lies on background paper; else None."""
        x0, y0, x1, y1 = self.line
        length = float(np.hypot(x1 - x0, y1 - y0))
        h, w = image.shape[:2]
        margin = max(20.0, 0.06 * length)
        rx0, ry0 = int(max(min(x0, x1) - margin, 0)), int(max(min(y0, y1) - margin, 0))
        rx1, ry1 = int(min(max(x0, x1) + margin, w)), int(min(max(y0, y1) + margin, h))
        if rx1 - rx0 < 20 or ry1 - ry0 < 20:
            return None
        background = BackgroundModel()
        score = part_score(image[ry0:ry1, rx0:rx1], background)
        if float(np.mean(score < 0.5)) < PAPER_FRACTION:
            return None

        scale = self.mm_per_px
        if scale is None:
            # The conduit is the thinnest long part of the cable (foam and fitting are thicker).
            full = np.zeros((h, w), np.float32)
            full[ry0:ry1, rx0:rx1] = score
            d = np.array([x1 - x0, y1 - y0]) / length
            strip = Axis(np.array([x0, y0], float), d, length, int(margin)).warp(full)
            widths = (strip > 0.5).sum(axis=0)
            widths = widths[(widths > 2) & (widths < strip.shape[0] - 2)]
            if len(widths) < 20:
                return None
            scale = CONDUIT_MM / float(np.percentile(widths, 15))

        dx, dy = x1 - x0, y1 - y0
        side = ("left" if dx > 0 else "right") if abs(dx) >= abs(dy) else ("top" if dy > 0 else "bottom")
        jig = JigConfig(roi=(rx0, ry0, rx1 - rx0, ry1 - ry0), fitting_side=side, background=background)
        det = detect(image, jig, recipe or Recipe("TEST"), scale)
        return (det, scale) if det.ok else None
