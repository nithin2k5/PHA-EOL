"""Image loading and preprocessing shared by camera and upload paths."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .calibration import CalibrationData, Undistorter
from .config import DetectionSettings

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


class ImageLoadError(Exception):
    pass


def load_image(path: str | Path) -> np.ndarray:
    """Read a BGR image; works with non-ASCII paths on Windows."""
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ImageLoadError(f"Unsupported file type '{path.suffix}'. Use JPG, JPEG, PNG or BMP.")
    if not path.is_file():
        raise ImageLoadError(f"File not found: {path}")
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise ImageLoadError(f"File is empty: {path.name}")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ImageLoadError(f"File is corrupted or not a readable image: {path.name}")
    return image


def save_image(path: str | Path, image: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise IOError(f"Could not encode image for {path}")
    buf.tofile(str(path))
    return path


def to_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


@dataclass
class PreparedImage:
    original: np.ndarray  # as acquired (BGR)
    corrected: np.ndarray  # lens-distortion corrected (BGR); all coordinates refer to this
    gray: np.ndarray  # corrected greyscale
    enhanced: np.ndarray  # denoised / contrast-normalised greyscale used for detection
    lab: np.ndarray
    hsv: np.ndarray

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.corrected.shape[:2]
        return w, h


class ImageProcessor:
    def __init__(self, detection: DetectionSettings, calibration: CalibrationData):
        self.detection = detection
        self.undistort = Undistorter(calibration)

    def prepare(self, image: np.ndarray) -> PreparedImage:
        bgr = to_bgr(image)
        corrected = self.undistort(bgr)
        gray = cv2.cvtColor(corrected, cv2.COLOR_BGR2GRAY)
        enhanced = gray
        if self.detection.denoise:
            # Light smoothing only: the foam's texture is itself a feature.
            enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0)
        if self.detection.normalize_lighting:
            sigma = max(enhanced.shape) / 30.0
            background = cv2.GaussianBlur(enhanced.astype(np.float32), (0, 0), sigma)
            norm = enhanced.astype(np.float32) / np.maximum(background, 1.0) * float(background.mean())
            enhanced = np.clip(norm, 0, 255).astype(np.uint8)
        if self.detection.clahe:
            tiles = max(2, min(8, min(enhanced.shape) // 64))
            enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(tiles, tiles)).apply(enhanced)
        lab = cv2.cvtColor(corrected, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(corrected, cv2.COLOR_BGR2HSV)
        return PreparedImage(bgr, corrected, gray, enhanced, lab, hsv)


def roi_to_pixels(roi: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = roi
    return (int(round(x0 * width)), int(round(y0 * height)),
            int(round(x1 * width)), int(round(y1 * height)))
