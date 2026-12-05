"""Separate the cable from the coloured background paper.

The part (black, white, grey, beige, red...) is everything that is NOT the saturated background colour.
The result is a soft "part score" in 0..1 so widths can be measured with sub-pixel precision.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..models import BackgroundModel

HUE_SOFT = 8.0      # width of the soft transitions
SAT_SOFT = 30.0
VAL_SOFT = 30.0


def _ramp(x: np.ndarray, edge: float, width: float) -> np.ndarray:
    return np.clip((x - (edge - width / 2.0)) / width, 0.0, 1.0)


def _chroma_axis(hue: float) -> np.ndarray:
    """Unit vector (BGR, grey removed) pointing towards the background colour."""
    bgr = cv2.cvtColor(np.uint8([[[int(round(hue)) % 180, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)
    chroma = bgr - bgr.mean()
    return chroma / np.linalg.norm(chroma)


def part_score(image_bgr: np.ndarray, bg: BackgroundModel, local_px: int = 41) -> np.ndarray:
    """Per-pixel score that the pixel belongs to the part (float32, 0..1).

    1. HSV test finds pixels that are surely background paper.
    2. For every pixel, the background "amount" is its colour component along the background hue,
       divided by the local level of nearby sure-background pixels. This is linear in the mix of
       part and paper inside edge pixels (sub-pixel accurate widths) and follows shadows/gradients.
    """
    img = image_bgr.astype(np.float32)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    dh = np.abs(h - bg.hue)
    dh = np.minimum(dh, 180.0 - dh)
    sure_bg = ((1.0 - _ramp(dh, bg.hue_tol, HUE_SOFT)) * _ramp(s, bg.sat_min, SAT_SOFT)
               * _ramp(v, bg.val_min, VAL_SOFT)) > 0.95
    sure_bg = cv2.erode(sure_bg.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)

    chroma = (img - img.mean(axis=2, keepdims=True)) @ _chroma_axis(bg.hue)
    k = (local_px, local_px)
    weight = cv2.boxFilter(sure_bg, -1, k, normalize=True)
    level = cv2.boxFilter(chroma * sure_bg, -1, k, normalize=True)
    global_level = float(np.median(chroma[sure_bg > 0])) if sure_bg.any() else 1.0
    ref = np.where(weight > 0.02, level / np.maximum(weight, 1e-6), global_level)
    ref = np.maximum(ref, 1.0)
    frac = np.clip(chroma / ref, 0.0, 1.0)
    return (1.0 - frac).astype(np.float32)


def fit_background(image_bgr: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> BackgroundModel:
    """Learn the background colour from an image of the empty jig (or an area showing only paper)."""
    img = image_bgr
    if roi is not None:
        x, y, w, h = roi
        img = img[y:y + h, x:x + w]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float64)
    coloured = hsv[(hsv[:, 1] > 60) & (hsv[:, 2] > 40)]
    if len(coloured) < 0.2 * len(hsv):
        raise ValueError("Not enough coloured background visible - is the background paper in view?")
    ang = coloured[:, 0] * (2 * np.pi / 180.0)
    mean_ang = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
    hue = (mean_ang * 180.0 / (2 * np.pi)) % 180.0
    dh = np.abs(coloured[:, 0] - hue)
    dh = np.minimum(dh, 180.0 - dh)
    return BackgroundModel(
        hue=float(round(hue, 1)),
        hue_tol=float(round(max(10.0, np.percentile(dh, 99) + 4.0), 1)),
        sat_min=float(round(max(40.0, 0.5 * np.percentile(coloured[:, 1], 5)), 1)),
        val_min=float(round(max(25.0, 0.5 * np.percentile(coloured[:, 2], 5)), 1)),
    )


def zones_mask(shape: tuple[int, ...], zones: list[tuple[int, int, int, int]]) -> np.ndarray:
    mask = np.zeros(shape[:2], np.uint8)
    for x, y, w, h in zones:
        mask[max(y, 0):y + h, max(x, 0):x + w] = 255
    return mask
