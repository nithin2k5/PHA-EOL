"""Application settings: typed sections persisted to ``config/settings.json``.

Every tunable value of the system lives here so nothing in the pipeline is
hardcoded. Unknown keys in the JSON file are ignored and missing keys fall
back to defaults, so older settings files keep working after upgrades.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
SETTINGS_PATH = CONFIG_DIR / "settings.json"
CALIBRATION_PATH = CONFIG_DIR / "calibration.json"

TRIGGER_MODES = ("manual", "interval", "motion")


def _from_dict(cls, data: dict | None):
    """Build dataclass ``cls`` from ``data``, ignoring unknown keys."""
    data = data or {}
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in names})


@dataclass
class ToleranceSettings:
    """Accept limits in millimetres. ``None`` means "not configured yet":
    the result is then INVALID, never a silent PASS."""

    cap_min_mm: float | None = None
    cap_max_mm: float | None = None
    foam_min_mm: float | None = None
    foam_max_mm: float | None = None

    def is_configured(self) -> bool:
        return None not in (self.cap_min_mm, self.cap_max_mm, self.foam_min_mm, self.foam_max_mm)

    def validate(self) -> list[str]:
        errors = []
        for name in ("cap", "foam"):
            lo, hi = getattr(self, f"{name}_min_mm"), getattr(self, f"{name}_max_mm")
            if lo is None or hi is None:
                continue
            if lo < 0 or hi < 0:
                errors.append(f"{name.title()} limits must not be negative.")
            if lo >= hi:
                errors.append(f"{name.title()} minimum must be smaller than its maximum.")
        return errors


@dataclass
class CameraSettings:
    index: int = 0
    backend: str = "auto"  # auto | dshow | msmf | avfoundation | v4l2 | any
    width: int = 1920
    height: int = 1080
    fps: int = 30
    auto_exposure: bool = True
    exposure: float | None = None  # driver units; used when auto_exposure is False
    brightness: float | None = None  # None = leave the driver default
    contrast: float | None = None


@dataclass
class DetectionSettings:
    # Region of interest as fractions of the image: [x0, y0, x1, y1].
    roi: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])
    # Direction from the cap towards the foam, in image degrees
    # (0 = cap on the left, foam to its right; 90 = cap at top; 180 = cap on the right).
    expected_angle_deg: float = 0.0
    max_tilt_deg: float = 8.0
    sensitivity: float = 0.5  # 0 = strict, 1 = permissive
    min_confidence: float = 0.6
    # Half-width (radius) range of the component's sections in pixels.
    min_half_width_px: int = 2
    max_half_width_px: int = 40
    max_center_offset_px: int = 3  # tolerated sag of the cable around the fitted axis
    max_bend_px: int = 30  # how far the traced centre line may leave the straight axis (0 = straight only)
    body_width_ratio: float = 0.7  # min width (x conduit width) that counts as component body
    cap_width_ratio: float = 1.3  # cap thickness relative to the conduit
    foam_width_ratio: float = 1.4  # foam thickness relative to the conduit
    foam_texture_ratio: float = 1.8  # foam surface texture relative to smooth parts
    max_gap_px: int = 30  # longest stretch of hidden/low-contrast body bridged
    min_segment_px: int = 8  # shortest cap or foam accepted
    edge_margin_px: int = 4  # boundaries closer than this to the ROI end are rejected
    max_occlusion_fraction: float = 0.35
    max_edge_width_px: float = 6.0  # blur limit: width of the silhouette edges
    max_saturated_fraction: float = 0.25
    denoise: bool = True
    clahe: bool = True
    normalize_lighting: bool = False
    # Taught cap (Calibration > Cap): PNG, base64, of the box drawn tightly from
    # the cap tip plus ``cap_reference_pad`` px of context; empty = locate the
    # cap from the width profile. Matched by outline, so any cap colour works.
    cap_reference: str = ""
    cap_reference_width: int = 0  # width of the image the reference was cut from
    cap_reference_pad: int = 0  # context around the taught box in the reference, px
    # Taught caps, one per cap design (and zoom) in use: dicts with "image"
    # (PNG, base64, as above), "width" and "pad". Each inspection matches all of
    # them and keeps the best match that a cap and foam can be measured from.
    cap_library: list = field(default_factory=list)
    cap_match_min: float = 0.6  # minimum similarity (0..1) to accept a cap match
    cap_scale_range: float = 0.10  # +- relative size change searched (part height, zoom)
    # +- turn of the cap searched, relative to how it was taught: the cap's end
    # can bend at its sleeve, on top of the cable's own tilt
    cap_max_turn_deg: float = 15.0

    def validate(self) -> list[str]:
        errors = []
        x0, y0, x1, y1 = self.roi
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            errors.append("ROI must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1.")
        if not 0 <= self.sensitivity <= 1:
            errors.append("Sensitivity must be between 0 and 1.")
        if not 0 <= self.min_confidence <= 1:
            errors.append("Minimum confidence must be between 0 and 1.")
        if not 1 <= self.min_half_width_px < self.max_half_width_px:
            errors.append("Half-width range must satisfy 1 <= min < max.")
        if not 0 < self.max_tilt_deg <= 45:
            errors.append("Maximum tilt must be between 0 and 45 degrees.")
        if self.foam_width_ratio <= 1 or self.foam_texture_ratio <= 1:
            errors.append("Foam width and texture ratios must be greater than 1.")
        return errors


@dataclass
class InspectionSettings:
    trigger: str = "manual"  # manual | interval | motion
    interval_s: float = 3.0
    motion_threshold: float = 8.0  # mean abs grey-level change that counts as motion
    stable_frames: int = 8  # still frames required before a motion trigger fires
    save_images: bool = True
    auto_process_upload: bool = True


@dataclass
class AppSettings:
    tolerances: ToleranceSettings = field(default_factory=ToleranceSettings)
    camera: CameraSettings = field(default_factory=CameraSettings)
    detection: DetectionSettings = field(default_factory=DetectionSettings)
    inspection: InspectionSettings = field(default_factory=InspectionSettings)
    images_dir: str = "images"
    database_path: str = "data/inspections.db"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppSettings":
        return cls(
            tolerances=_from_dict(ToleranceSettings, data.get("tolerances")),
            camera=_from_dict(CameraSettings, data.get("camera")),
            detection=_from_dict(DetectionSettings, data.get("detection")),
            inspection=_from_dict(InspectionSettings, data.get("inspection")),
            images_dir=data.get("images_dir", "images"),
            database_path=data.get("database_path", "data/inspections.db"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> list[str]:
        errors = self.tolerances.validate() + self.detection.validate()
        if self.inspection.trigger not in TRIGGER_MODES:
            errors.append(f"Trigger must be one of {', '.join(TRIGGER_MODES)}.")
        if self.inspection.interval_s <= 0:
            errors.append("Trigger interval must be positive.")
        if self.camera.width <= 0 or self.camera.height <= 0:
            errors.append("Camera resolution must be positive.")
        return errors

    def resolve_path(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def images_path(self) -> Path:
        return self.resolve_path(self.images_dir)

    @property
    def db_path(self) -> Path:
        return self.resolve_path(self.database_path)


def atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON so a crash mid-write never leaves a truncated file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def load_settings(path: Path = SETTINGS_PATH) -> AppSettings:
    if not path.exists():
        settings = AppSettings()
        save_settings(settings, path)
        return settings
    with open(path, encoding="utf-8") as fh:
        return AppSettings.from_dict(json.load(fh))


def save_settings(settings: AppSettings, path: Path = SETTINGS_PATH) -> None:
    atomic_write_json(path, settings.to_dict())
