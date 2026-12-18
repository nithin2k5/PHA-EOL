"""Pixel-to-millimetre calibration.

Three ways to obtain the scale of the measurement plane:

* ``two_point``  - operator marks two points a known distance apart.
* ``ruler``      - operator marks a span along a ruler; graduation ticks are
                   detected and their spacing gives the scale.
* ``chessboard_plane`` - a chessboard lying on the measurement plane gives a
                   full plane homography, which also corrects perspective.

Lens distortion (camera matrix + distortion coefficients) is calibrated
separately from several chessboard views and applied before everything else.
Scales are only valid for the image resolution they were made at and for the
plane they were made on: a reference that is nearer to or farther from the
camera than the part has a different mm-per-pixel.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .config import CALIBRATION_PATH, atomic_write_json

MIN_REFERENCE_PX = 20.0  # shorter reference spans give too coarse a scale
HISTORY_LIMIT = 50


class CalibrationError(Exception):
    pass


Point = Sequence[float]


@dataclass
class CalibrationData:
    calibration_id: str | None = None
    created_at: str | None = None
    method: str | None = None  # two_point | ruler | chessboard_plane
    mm_per_pixel: float | None = None
    reference_mm: float | None = None
    reference_px: float | None = None
    points: list[list[float]] | None = None
    homography: list[list[float]] | None = None  # undistorted image px -> plane mm
    image_size: list[int] | None = None  # [w, h] the scale was made at
    camera_matrix: list[list[float]] | None = None
    dist_coeffs: list[float] | None = None
    lens_image_size: list[int] | None = None
    lens_rms_px: float | None = None
    lens_calibrated_at: str | None = None
    notes: str = ""

    # ----------------------------------------------------------------- state
    @property
    def has_scale(self) -> bool:
        return (self.mm_per_pixel is not None and self.mm_per_pixel > 0) or self.homography is not None

    @property
    def has_lens(self) -> bool:
        return self.camera_matrix is not None and self.dist_coeffs is not None

    def summary(self) -> str:
        if not self.has_scale:
            return "Not calibrated"
        scale = f"{self.mm_per_pixel:.5f} mm/px" if self.mm_per_pixel else "homography"
        lens = ", lens corrected" if self.has_lens else ""
        return f"{scale} ({self.method}{lens})"

    def check_image(self, width: int, height: int) -> str | None:
        """Return an error message if the scale cannot be used for this image."""
        if not self.has_scale:
            return "No pixel-to-mm calibration. Calibrate before measuring."
        if self.image_size and list(self.image_size) != [width, height]:
            w, h = self.image_size
            return (f"Calibration was made at {w}x{h} px but the image is {width}x{height} px. "
                    "Recalibrate at the inspection resolution.")
        return None

    # ----------------------------------------------------------- conversion
    def to_plane_mm(self, p: Point) -> np.ndarray:
        if self.homography is None:
            raise CalibrationError("No homography in this calibration.")
        H = np.asarray(self.homography, dtype=np.float64)
        v = H @ np.array([p[0], p[1], 1.0])
        return v[:2] / v[2]

    def distance_mm(self, p: Point, q: Point) -> float:
        """Physical distance between two undistorted image points."""
        if self.homography is not None:
            return float(np.linalg.norm(self.to_plane_mm(p) - self.to_plane_mm(q)))
        if self.mm_per_pixel:
            return float(math.dist(p, q) * self.mm_per_pixel)
        raise CalibrationError("No pixel-to-mm calibration.")

    # --------------------------------------------------------- persistence
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "CalibrationData":
        data = data or {}
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


def new_calibration_id(now: datetime | None = None) -> str:
    return "CAL-" + (now or datetime.now()).strftime("%Y%m%d-%H%M%S")


class CalibrationStore:
    """Loads/saves the current calibration plus a short history in one JSON file."""

    def __init__(self, path: Path = CALIBRATION_PATH):
        self.path = Path(path)

    def _read(self) -> dict:
        if not self.path.exists():
            return {"current": {}, "history": []}
        with open(self.path, encoding="utf-8") as fh:
            data = json.load(fh)
        data.setdefault("current", {})
        data.setdefault("history", [])
        return data

    def load(self) -> CalibrationData:
        return CalibrationData.from_dict(self._read()["current"])

    def history(self) -> list[CalibrationData]:
        return [CalibrationData.from_dict(d) for d in self._read()["history"]]

    def save(self, calib: CalibrationData) -> None:
        data = self._read()
        if data["current"]:
            data["history"].insert(0, data["current"])
            data["history"] = data["history"][:HISTORY_LIMIT]
        data["current"] = calib.to_dict()
        atomic_write_json(self.path, data)


# ------------------------------------------------------------------ scale
def with_scale(base: CalibrationData, *, method: str, mm_per_pixel: float | None,
               image_size: tuple[int, int], reference_mm: float | None = None,
               reference_px: float | None = None, points=None, homography=None,
               notes: str = "") -> CalibrationData:
    """New calibration record keeping ``base``'s lens parameters."""
    now = datetime.now()
    return CalibrationData(
        calibration_id=new_calibration_id(now),
        created_at=now.isoformat(timespec="seconds"),
        method=method,
        mm_per_pixel=mm_per_pixel,
        reference_mm=reference_mm,
        reference_px=reference_px,
        points=[list(map(float, p)) for p in points] if points is not None else None,
        homography=np.asarray(homography).tolist() if homography is not None else None,
        image_size=[int(image_size[0]), int(image_size[1])],
        camera_matrix=base.camera_matrix,
        dist_coeffs=base.dist_coeffs,
        lens_image_size=base.lens_image_size,
        lens_rms_px=base.lens_rms_px,
        lens_calibrated_at=base.lens_calibrated_at,
        notes=notes,
    )


def scale_from_points(p1: Point, p2: Point, known_mm: float) -> tuple[float, float]:
    """mm_per_pixel = known distance / pixel distance. Returns (mm_per_px, px)."""
    if known_mm is None or known_mm <= 0:
        raise CalibrationError("The known distance must be a positive number of millimetres.")
    px = math.dist(p1, p2)
    if px < MIN_REFERENCE_PX:
        raise CalibrationError(
            f"The two points are only {px:.1f} px apart; pick points at least "
            f"{MIN_REFERENCE_PX:.0f} px apart (longer is more accurate).")
    return known_mm / px, px


# ------------------------------------------------------------------ ruler
@dataclass
class RulerResult:
    period_px: float
    mm_per_pixel: float
    tick_positions: list[float]  # distances along the segment, px
    tick_points: list[list[float]]  # image coordinates of the ticks
    residual_px: float  # RMS deviation of ticks from a perfectly regular spacing
    span_px: float


def _sample_along(gray: np.ndarray, p_a: Point, p_b: Point, band_px: int) -> np.ndarray:
    a, b = np.asarray(p_a, float), np.asarray(p_b, float)
    length = float(np.linalg.norm(b - a))
    u = (b - a) / length
    n = np.array([-u[1], u[0]])
    s = np.arange(0.0, length, 1.0)
    t = np.arange(-band_px, band_px + 1.0)
    S, T = np.meshgrid(s, t)
    mx = (a[0] + S * u[0] + T * n[0]).astype(np.float32)
    my = (a[1] + S * u[1] + T * n[1]).astype(np.float32)
    strip = cv2.remap(gray.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return strip.mean(axis=0)


def _parabolic(y_m1: float, y0: float, y_p1: float) -> float:
    denom = y_m1 - 2 * y0 + y_p1
    if abs(denom) < 1e-12:
        return 0.0
    return float(np.clip(0.5 * (y_m1 - y_p1) / denom, -0.5, 0.5))


def detect_ruler_ticks(image: np.ndarray, p_a: Point, p_b: Point, tick_spacing_mm: float,
                       band_px: int = 3, min_period_px: float = 3.0) -> RulerResult:
    """Find evenly spaced graduation marks between two points on a ruler.

    The operator places the two points along the graduations (perpendicular
    to the tick marks). The tick period is estimated by autocorrelation and
    refined by a straight-line fit through the individual tick positions.
    """
    if tick_spacing_mm <= 0:
        raise CalibrationError("Tick spacing must be a positive number of millimetres.")
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    span = math.dist(p_a, p_b)
    if span < MIN_REFERENCE_PX * 2:
        raise CalibrationError("Mark a longer span along the ruler (at least 40 px).")
    prof = _sample_along(gray, p_a, p_b, band_px)
    # Remove illumination trend, keep the periodic structure.
    win = max(9, int(span // 8) | 1)
    trend = np.convolve(np.pad(prof, win // 2, mode="edge"), np.ones(win) / win, mode="valid")
    x = prof - trend
    x = x - x.mean()
    if np.std(x) < 1e-6:
        raise CalibrationError("No graduation contrast found along the marked line.")
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    ac /= ac[0]
    lo = int(math.ceil(min_period_px))
    hi = len(ac) // 3
    if hi <= lo + 2:
        raise CalibrationError("Marked span is too short for the tick spacing.")
    seg = ac[lo:hi]
    peaks = [i for i in range(1, len(seg) - 1) if seg[i] >= seg[i - 1] and seg[i] > seg[i + 1] and seg[i] > 0.2]
    if not peaks:
        raise CalibrationError("Graduation marks are not regular enough to detect. "
                               "Use the two-point method or adjust the points.")
    # First strong peak = the finest graduation period.
    best = max(seg[p] for p in peaks)
    first = next(p for p in peaks if seg[p] >= 0.6 * best)
    k = first + lo
    period0 = k + _parabolic(ac[k - 1], ac[k], ac[k + 1])

    # Ticks are dark or bright: choose the polarity with the stronger extrema.
    sig = -x if abs(x.min()) > abs(x.max()) else x
    positions = []
    start = int(np.argmax(sig[: int(period0) + 1]))
    pos = float(start)
    while pos < len(sig) - 1:
        c = int(round(pos))
        lo_i, hi_i = max(1, c - int(period0 // 3)), min(len(sig) - 2, c + int(period0 // 3))
        if hi_i <= lo_i:
            break
        j = lo_i + int(np.argmax(sig[lo_i:hi_i + 1]))
        positions.append(j + _parabolic(sig[j - 1], sig[j], sig[j + 1]))
        pos = positions[-1] + period0
    if len(positions) < 4:
        raise CalibrationError("Fewer than four graduation marks found along the line.")
    idx = np.arange(len(positions))
    slope, intercept = np.polyfit(idx, positions, 1)
    resid = np.asarray(positions) - (slope * idx + intercept)
    a, b = np.asarray(p_a, float), np.asarray(p_b, float)
    u = (b - a) / span
    tick_points = [(a + p * u).tolist() for p in positions]
    return RulerResult(
        period_px=float(slope),
        mm_per_pixel=float(tick_spacing_mm / slope),
        tick_positions=[float(p) for p in positions],
        tick_points=tick_points,
        residual_px=float(np.sqrt(np.mean(resid ** 2))),
        span_px=float(span),
    )


# ------------------------------------------------------------- chessboards
def _find_chessboard(gray: np.ndarray, pattern: tuple[int, int]) -> np.ndarray | None:
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, pattern, flags)
    if not found:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    return cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), crit)


def _object_points(pattern: tuple[int, int], square_mm: float) -> np.ndarray:
    cols, rows = pattern
    grid = np.zeros((rows * cols, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    return grid


@dataclass
class PlaneResult:
    homography: np.ndarray
    mm_per_pixel: float  # average scale, for display
    rms_mm: float
    corners: np.ndarray


def calibrate_plane_chessboard(image: np.ndarray, pattern: tuple[int, int], square_mm: float) -> PlaneResult:
    """Homography from an (already undistorted) image of a chessboard lying on
    the measurement plane. ``pattern`` counts inner corners (cols, rows)."""
    if square_mm <= 0:
        raise CalibrationError("Square size must be positive.")
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners = _find_chessboard(gray, pattern)
    if corners is None:
        raise CalibrationError(f"No {pattern[0]}x{pattern[1]} chessboard found in the image.")
    obj = _object_points(pattern, square_mm)[:, :2]
    img = corners.reshape(-1, 2)
    H, _ = cv2.findHomography(img, obj, 0)
    if H is None:
        raise CalibrationError("Could not compute the plane homography.")
    proj = cv2.perspectiveTransform(img.reshape(-1, 1, 2), H).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((proj - obj) ** 2, axis=1))))
    # Average scale: neighbouring corners are square_mm apart.
    cols = pattern[0]
    grid = img.reshape(pattern[1], cols, 2)
    d = np.concatenate([np.linalg.norm(np.diff(grid, axis=1), axis=2).ravel(),
                        np.linalg.norm(np.diff(grid, axis=0), axis=2).ravel()])
    return PlaneResult(H, float(square_mm / d.mean()), rms, corners)


@dataclass
class LensResult:
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    rms_px: float
    image_size: tuple[int, int]
    used_images: int


def calibrate_lens(images: list[np.ndarray], pattern: tuple[int, int], square_mm: float) -> LensResult:
    """Camera intrinsics from several chessboard views (different poses)."""
    obj_pts, img_pts, size = [], [], None
    for im in images:
        gray = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if size is None:
            size = gray.shape[::-1]
        elif gray.shape[::-1] != size:
            raise CalibrationError("All lens-calibration images must have the same resolution.")
        corners = _find_chessboard(gray, pattern)
        if corners is not None:
            obj_pts.append(_object_points(pattern, square_mm))
            img_pts.append(corners)
    if len(obj_pts) < 5:
        raise CalibrationError(f"Chessboard found in {len(obj_pts)} image(s); at least 5 views are needed.")
    # k3 is fixed: with views that do not fill the frame corners it overfits
    # and makes the correction worse at the image edges.
    rms, K, D, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None, flags=cv2.CALIB_FIX_K3)
    return LensResult(K, D.ravel(), float(rms), (int(size[0]), int(size[1])), len(obj_pts))


def with_lens(base: CalibrationData, lens: LensResult) -> CalibrationData:
    """New record with new lens parameters. The previous scale is dropped:
    it was measured on differently corrected images and is no longer valid."""
    now = datetime.now()
    return CalibrationData(
        calibration_id=new_calibration_id(now),
        created_at=now.isoformat(timespec="seconds"),
        camera_matrix=lens.camera_matrix.tolist(),
        dist_coeffs=lens.dist_coeffs.tolist(),
        lens_image_size=list(lens.image_size),
        lens_rms_px=lens.rms_px,
        lens_calibrated_at=now.isoformat(timespec="seconds"),
        notes="Lens calibrated; pixel-to-mm scale must be recalibrated.",
    )


class Undistorter:
    """Caches the undistortion maps for one calibration and image size."""

    def __init__(self, calib: CalibrationData):
        self.calib = calib
        self._maps = None
        self._size = None

    def __call__(self, image: np.ndarray) -> np.ndarray:
        c = self.calib
        if not c.has_lens:
            return image
        h, w = image.shape[:2]
        if c.lens_image_size and list(c.lens_image_size) != [w, h]:
            raise CalibrationError(
                f"Lens calibration was made at {c.lens_image_size[0]}x{c.lens_image_size[1]} px; "
                f"image is {w}x{h} px.")
        if self._size != (w, h):
            K = np.asarray(c.camera_matrix, np.float64)
            D = np.asarray(c.dist_coeffs, np.float64)
            self._maps = cv2.initUndistortRectifyMap(K, D, None, K, (w, h), cv2.CV_16SC2)
            self._size = (w, h)
        return cv2.remap(image, self._maps[0], self._maps[1], cv2.INTER_LINEAR)
