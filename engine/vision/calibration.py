"""Camera calibration: lens distortion + mapping from image pixels to millimetres on the cable plane."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import cv2
import numpy as np


@dataclass
class Calibration:
    image_size: tuple[int, int]                 # (width, height) the calibration was made for
    mm_per_px: float                            # average scale on the cable plane
    camera_matrix: list[list[float]] | None = None
    dist_coeffs: list[float] | None = None
    homography: list[list[float]] | None = None  # undistorted pixel -> plane mm
    rms_error: float = 0.0
    method: str = "manual"
    fiducials: list[dict[str, Any]] = field(default_factory=list)
    id: int | None = None

    def __post_init__(self) -> None:
        self._maps = None

    # ---- serialisation ---------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("id", None)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any], calib_id: int | None = None) -> "Calibration":
        data = dict(data)
        data["image_size"] = tuple(data["image_size"])
        return cls(id=calib_id, **data)

    @classmethod
    def manual(cls, mm_per_px: float, image_size: tuple[int, int]) -> "Calibration":
        """Scale-only calibration (no distortion correction) - for development or quick setup."""
        return cls(image_size=image_size, mm_per_px=mm_per_px, method="manual")

    # ---- use -------------------------------------------------------------------------
    def undistort(self, image: np.ndarray) -> np.ndarray:
        if self.camera_matrix is None or self.dist_coeffs is None:
            return image
        h, w = image.shape[:2]
        if (w, h) != tuple(self.image_size):
            raise ValueError(f"Image size {w}x{h} does not match calibration {self.image_size}")
        if self._maps is None:
            k = np.asarray(self.camera_matrix, np.float64)
            d = np.asarray(self.dist_coeffs, np.float64)
            self._maps = cv2.initUndistortRectifyMap(k, d, None, k, (w, h), cv2.CV_32FC1)
        return cv2.remap(image, self._maps[0], self._maps[1], cv2.INTER_LINEAR)

    def to_mm(self, points_px: np.ndarray) -> np.ndarray:
        """Map undistorted image points (N x 2) to plane coordinates in mm."""
        pts = np.asarray(points_px, np.float64).reshape(-1, 2)
        if self.homography is None:
            return pts * self.mm_per_px
        h = np.asarray(self.homography, np.float64)
        return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), h).reshape(-1, 2)

    def distance_mm(self, p: Sequence[float], q: Sequence[float]) -> float:
        a, b = self.to_mm(np.array([p, q]))
        return float(np.linalg.norm(a - b))


def find_checkerboard(image: np.ndarray, pattern: tuple[int, int]) -> np.ndarray | None:
    """Return inner corners (N x 2) of a checkerboard with `pattern` = (cols, rows) inner corners."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    found, corners = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        return None
    return corners.reshape(-1, 2).astype(np.float64)


def calibrate_checkerboard(
    images: Sequence[np.ndarray],
    pattern: tuple[int, int],
    square_mm: float,
    reference_index: int = -1,
) -> Calibration:
    """Calibrate from checkerboard images.

    All images are used for lens distortion. The reference image (default: the last one) must show
    the board lying flat at cable-axis height; it defines the pixel -> mm mapping.
    With a single image, distortion is not estimated (homography only).
    """
    if not images:
        raise ValueError("No calibration images")
    h, w = images[0].shape[:2]
    cols, rows = pattern
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm

    detected: list[np.ndarray] = []
    for i, img in enumerate(images):
        if img.shape[:2] != (h, w):
            raise ValueError("All calibration images must have the same size")
        corners = find_checkerboard(img, pattern)
        if corners is None:
            raise ValueError(f"Checkerboard not found in image {i + 1}")
        detected.append(corners)

    ref = detected[reference_index]
    camera_matrix = dist = None
    rms = 0.0
    ref_px = ref
    if len(images) >= 3:
        rms, k, d, _, _ = cv2.calibrateCamera(
            [obj] * len(detected), [c.astype(np.float32).reshape(-1, 1, 2) for c in detected],
            (w, h), None, None,
        )
        camera_matrix, dist = k, d.ravel()
        ref_px = cv2.undistortPoints(ref.reshape(-1, 1, 2), k, d, P=k).reshape(-1, 2)

    homography, _ = cv2.findHomography(ref_px, obj[:, :2].astype(np.float64))
    if homography is None:
        raise ValueError("Could not compute the plane mapping from the reference image")

    # Average scale from neighbouring corner spacing in the reference image.
    grid = ref_px.reshape(rows, cols, 2)
    spacing = np.concatenate([
        np.linalg.norm(np.diff(grid, axis=1), axis=2).ravel(),
        np.linalg.norm(np.diff(grid, axis=0), axis=2).ravel(),
    ])
    mm_per_px = square_mm / float(np.mean(spacing))

    # Residual of the plane mapping, reported in mm when no distortion fit was made.
    mapped = cv2.perspectiveTransform(ref_px.reshape(-1, 1, 2), homography).reshape(-1, 2)
    plane_rms = float(np.sqrt(np.mean(np.sum((mapped - obj[:, :2]) ** 2, axis=1))))

    return Calibration(
        image_size=(w, h),
        mm_per_px=mm_per_px,
        camera_matrix=None if camera_matrix is None else camera_matrix.tolist(),
        dist_coeffs=None if dist is None else dist.tolist(),
        homography=homography.tolist(),
        rms_error=float(rms) if camera_matrix is not None else plane_rms,
        method=f"checkerboard x{len(images)}",
    )
