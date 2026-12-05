"""Locate the fitting start and the foam pad edges in one (undistorted) image."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..models import JigConfig, Recipe
from .axis import Axis, fit_axis
from .edges import Edge, EdgeError, find_rising_step, refine_edge, thick_segments
from .profiles import nan_median_filter, width_profile
from .segmentation import part_score, zones_mask

SMOOTH_MM = 0.5         # median filter length on the width profile
EDGE_INNER_MM = 1.0     # level estimation regions either side of an edge
EDGE_OUTER_MM = 4.0
FITTING_INNER_MM = 0.4
FITTING_OUTER_MM = 2.5
MAX_GAP_MM = 1.0


@dataclass
class EdgePoint:
    name: str
    u: float                    # strip position (px)
    point: tuple[float, float]  # image coordinates (undistorted)
    low_mm: float
    high_mm: float


@dataclass
class Detection:
    ok: bool
    error: str | None = None
    axis: Axis | None = None
    widths_mm: np.ndarray | None = None     # smoothed thickness profile (debug / teach)
    fitting: EdgePoint | None = None
    foam_near: EdgePoint | None = None
    foam_far: EdgePoint | None = None
    foam_count: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def edges(self) -> list[EdgePoint]:
        return [e for e in (self.fitting, self.foam_near, self.foam_far) if e is not None]


def _edge_point(name: str, edge: Edge, axis: Axis) -> EdgePoint:
    p = axis.to_image(edge.u)
    return EdgePoint(name, edge.u, (float(p[0]), float(p[1])), edge.low_mm, edge.high_mm)


def _roi_score(image: np.ndarray, roi: tuple[int, int, int, int], jig: JigConfig) -> np.ndarray:
    """Part score computed only around the ROI (the rest of the frame is irrelevant and costly)."""
    h, w = image.shape[:2]
    x, y, rw, rh = roi
    m = 64      # margin for the local background normalisation and the strip ends
    x0, y0, x1, y1 = max(x - m, 0), max(y - m, 0), min(x + rw + m, w), min(y + rh + m, h)
    score = np.zeros((h, w), np.float32)
    score[y0:y1, x0:x1] = part_score(image[y0:y1, x0:x1], jig.background)
    return score


def detect(image: np.ndarray, jig: JigConfig, recipe: Recipe, mm_per_px: float) -> Detection:
    """Run segmentation -> axis -> thickness profile -> edges. Never raises for vision failures."""
    det = Detection(ok=False)
    px = 1.0 / mm_per_px
    h, w = image.shape[:2]
    roi = jig.roi or (0, 0, w, h)
    try:
        score = _roi_score(image, roi, jig)
        ignore = zones_mask(image.shape, jig.ignore_zones) if jig.ignore_zones else None
        half = int(round(jig.strip_half_width_mm * px))
        axis = fit_axis(score, roi, jig.fitting_side, ignore, half)
        det.axis = axis

        strip = axis.warp(score)
        strip_ign = axis.warp(ignore, interpolation=0) > 0 if ignore is not None else np.zeros(strip.shape, bool)
        centre_tol = max(2, int(round(1.5 * px)))
        widths = width_profile(strip, strip_ign, centre_tol) * mm_per_px
        ws = nan_median_filter(widths, int(round(SMOOTH_MM * px)))
        det.widths_mm = ws

        # --- fitting start -----------------------------------------------------------
        expected = None
        window = (0, len(ws))
        if recipe.fitting_expected_px is not None:
            expected = axis.to_axis(recipe.fitting_expected_px)[0]
            margin = recipe.fitting_search_mm * px
            window = (int(expected - margin), int(expected + margin) + 1)
        fw = recipe.fitting_width_mm
        u_fit = find_rising_step(
            ws, threshold=0.5 * fw, sustain_level=0.6 * fw,
            sustain_len=int(recipe.min_fitting_length_mm * px),
            before_level=0.45 * fw, before_len=int(2.0 * px),
            window=window, expected=expected,
        )
        fit_edge = refine_edge(ws, u_fit, True, FITTING_INNER_MM * px, FITTING_OUTER_MM * px, "Fitting")
        det.fitting = _edge_point("fitting", fit_edge, axis)

        # --- foam pads -----------------------------------------------------------------
        thr = 0.5 * (recipe.conduit_width_mm + recipe.foam_width_mm)
        segs = thick_segments(ws, thr, int(recipe.min_foam_length_mm * px), int(MAX_GAP_MM * px))
        # The fitting itself can be as thick as foam: drop the run that starts at the fitting.
        segs = [s for s in segs if s.start > fit_edge.u + 2.0 * px]
        det.foam_count = len(segs)
        if len(segs) < recipe.foam_index:
            raise EdgeError(f"Foam pad {recipe.foam_index} not found ({len(segs)} pad(s) visible)")
        seg = segs[recipe.foam_index - 1]
        if seg.end >= len(ws) - EDGE_OUTER_MM * px:
            raise EdgeError("Foam pad runs out of the measurement area")
        near = refine_edge(ws, seg.start, True, EDGE_INNER_MM * px, EDGE_OUTER_MM * px, "Foam start")
        far = refine_edge(ws, seg.end + 1, False, EDGE_INNER_MM * px, EDGE_OUTER_MM * px, "Foam end")
        min_step = 0.4 * (recipe.foam_width_mm - recipe.conduit_width_mm)
        for name, e in (("Foam start", near), ("Foam end", far)):
            if e.step_mm < min_step:
                raise EdgeError(f"{name}: thickness step too small ({e.step_mm:.1f} mm)")
        det.foam_near = _edge_point("foam_near", near, axis)
        det.foam_far = _edge_point("foam_far", far, axis)
        det.ok = True
    except (EdgeError, ValueError) as exc:
        det.error = str(exc)
    return det
