"""Find the straight cable axis and resample the image into a strip aligned with it."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

_SIDE_VECTORS = {"left": (1, 0), "right": (-1, 0), "top": (0, 1), "bottom": (0, -1)}


@dataclass
class Axis:
    origin: np.ndarray      # image point at u = 0 (fitting side end of the strip)
    direction: np.ndarray   # unit vector, pointing away from the fitting side
    length: float           # strip length in px
    half_width: int         # strip half height in px

    @property
    def normal(self) -> np.ndarray:
        return np.array([-self.direction[1], self.direction[0]])

    def to_image(self, u: float, v: float = 0.0) -> np.ndarray:
        """Axis coordinates (u along, v across) -> image point."""
        return self.origin + u * self.direction + v * self.normal

    def to_axis(self, point) -> tuple[float, float]:
        d = np.asarray(point, np.float64) - self.origin
        return float(d @ self.direction), float(d @ self.normal)

    def warp(self, image: np.ndarray, interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
        """Resample `image` into a strip: column = u, row = v + half_width."""
        dx, dy = self.direction
        nx, ny = self.normal
        hw = self.half_width
        ox, oy = self.origin - hw * self.normal
        m = np.array([[dx, nx, ox], [dy, ny, oy]], np.float64)
        size = (int(np.ceil(self.length)), 2 * hw + 1)
        return cv2.warpAffine(image, m, size, flags=interpolation | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def fit_axis(
    score: np.ndarray,
    roi: tuple[int, int, int, int],
    fitting_side: str,
    ignore: np.ndarray | None,
    half_width: int,
) -> Axis:
    """Fit a line through the largest part blob inside the ROI."""
    x, y, w, h = roi
    mask = (score[y:y + h, x:x + w] > 0.5).astype(np.uint8)
    if ignore is not None:
        mask[ignore[y:y + h, x:x + w] > 0] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        raise ValueError("No cable found in the measurement area")
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(labels == biggest)
    pts = np.column_stack([xs + x, ys + y]).astype(np.float32)
    if len(pts) < 50:
        raise ValueError("Cable blob too small")
    pts = pts[:: max(1, len(pts) // 5000)]     # plenty for a line fit, keeps it fast

    vx, vy, cx, cy = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    # Second pass: only pixels close to the first line (drops attached clutter).
    d = np.array([vx, vy], np.float64)
    nrm = np.array([-vy, vx], np.float64)
    dist = np.abs((pts - [cx, cy]) @ nrm)
    near = pts[dist < half_width * 0.8]
    if len(near) > 50:
        vx, vy, cx, cy = cv2.fitLine(near, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        d = np.array([vx, vy], np.float64)

    want = np.array(_SIDE_VECTORS.get(fitting_side, (1, 0)), np.float64)
    if d @ want < 0:
        d = -d
    centre = np.array([cx, cy], np.float64)
    corners = np.array([[x, y], [x + w, y], [x, y + h], [x + w, y + h]], np.float64)
    proj = (corners - centre) @ d
    u0, u1 = proj.min(), proj.max()
    return Axis(origin=centre + u0 * d, direction=d, length=float(u1 - u0), half_width=half_width)
