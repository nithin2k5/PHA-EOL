"""Image-quality checks and validation of detected boundaries."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import DetectionSettings

MIN_IMAGE_SIDE = 64


@dataclass
class QualityReport:
    edge_width_px: float  # 10-90 % width of the component's silhouette edges
    saturated_fraction: float
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def check_image_size(image: np.ndarray) -> str | None:
    h, w = image.shape[:2]
    if min(h, w) < MIN_IMAGE_SIDE:
        return f"Image is too small ({w}x{h} px)."
    return None


def silhouette_edge_width(prof) -> float:
    """Median width of the silhouette edges, in px (step height / peak slope).

    For a Gaussian-blurred step the 10-90 % width is about 2.5 sigma; it grows
    with defocus and motion blur and does not depend on contrast or noise.
    """
    strip = prof.strip_linear.astype(np.float32)
    gy = np.abs(cv2.Sobel(strip, cv2.CV_32F, 0, 1, ksize=3) / 8.0)
    ok = np.nonzero(prof.valid & ~np.isnan(prof.half_width))[0]
    if len(ok) == 0:
        return float("nan")
    cols = ok[:: max(1, len(ok) // 200)]
    hw, off = prof.half_width[cols], prof.offset[cols]
    k = int(max(6, 0.8 * np.median(hw)))
    rows_n = strip.shape[0]
    widths = []
    for sign in (-1, 1):
        e = np.round(prof.half_height + off + sign * hw).astype(int)
        win = np.clip(e[:, None] + np.arange(-k, k + 1)[None, :], 0, rows_n - 1)
        vals = strip[win, cols[:, None]]
        gwin = np.clip(e[:, None] + np.arange(-2, 3)[None, :], 0, rows_n - 1)
        g = gy[gwin, cols[:, None]].max(axis=1)
        step = np.percentile(vals, 95, axis=1) - np.percentile(vals, 5, axis=1)
        good = g > 1e-3
        widths.append(0.8 * step[good] / g[good])
    w = np.concatenate(widths)
    return float(np.median(w)) if w.size else float("nan")


# Over- or under-exposed share allowed where the taught cap was found
TAUGHT_SATURATED_FRACTION = 0.5


def check_quality(prof, cfg: DetectionSettings, taught: bool = False) -> QualityReport:
    """Focus and exposure around the component axis. ``taught``: the taught
    cap was found in the picture, so the light is good enough to see the part
    by; what is over-exposed may well be the fixture beside it."""
    g = prof.strip_gray
    sat = float(np.mean((g >= 250) | (g <= 5)))
    ew = silhouette_edge_width(prof)
    rep = QualityReport(ew, sat)
    if np.isfinite(ew) and ew > cfg.max_edge_width_px:
        rep.errors.append(f"Image is too blurry around the component (edges {ew:.1f} px wide, "
                          f"limit {cfg.max_edge_width_px:.1f} px). Check focus and part movement.")
    elif np.isfinite(ew) and ew > 0.75 * cfg.max_edge_width_px:
        rep.warnings.append(f"Image is slightly soft (edges {ew:.1f} px wide).")
    if sat > (TAUGHT_SATURATED_FRACTION if taught else cfg.max_saturated_fraction):
        rep.errors.append(f"{sat:.0%} of the component area is over- or under-exposed. "
                          "Adjust exposure or lighting.")
    elif sat > cfg.max_saturated_fraction / 2:
        rep.warnings.append(f"{sat:.0%} of the component area is saturated.")
    return rep


def validate_boundaries(s1: float, s2: float, s3: float, length: float, cfg: DetectionSettings) -> list[str]:
    """Order, overlap, visibility and minimum-size rules for P1, P2, P3."""
    errors = []
    if any(v is None or not np.isfinite(v) for v in (s1, s2, s3)):
        return ["Not all boundaries (P1, P2, P3) were detected."]
    if not s1 < s2 < s3:
        errors.append("Boundaries are out of order: expected P1 < P2 < P3 along the component axis.")
    if s2 - s1 < cfg.min_segment_px:
        errors.append(f"Cap section is shorter than {cfg.min_segment_px} px.")
    if s3 - s2 < cfg.min_segment_px:
        errors.append(f"Foam section is shorter than {cfg.min_segment_px} px.")
    m = cfg.edge_margin_px
    if s1 < m or s3 > length - m:
        errors.append("The component reaches the edge of the region of interest: part of it is not visible.")
    return errors
