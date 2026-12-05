"""Plain data models shared by the core library, the database layer and the UI."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from enum import Enum
from typing import Any


class Status(str, Enum):
    OK = "OK"
    NG = "NG"
    ERROR = "ERROR"


@dataclass
class Recipe:
    """Nominals/tolerances for one part number, plus vision hints learnt by Teach."""

    part_number: str
    description: str = ""
    a_nominal: float = 100.0
    a_tol_minus: float = 0.5
    a_tol_plus: float = 0.5
    b_nominal: float = 50.0
    b_tol_minus: float = 0.5
    b_tol_plus: float = 0.5
    foam_index: int = 1                 # 1 = first foam pad counted from the fitting
    fitting_width_mm: float = 7.0       # widths are learnt by Teach; these are generic defaults
    conduit_width_mm: float = 5.0
    foam_width_mm: float = 12.0
    min_foam_length_mm: float = 15.0
    min_fitting_length_mm: float = 8.0
    fitting_expected_px: tuple[float, float] | None = None   # learnt by Teach (image coordinates)
    fitting_search_mm: float = 25.0
    active: bool = True
    id: int | None = None

    def a_limits(self) -> tuple[float, float]:
        return self.a_nominal - self.a_tol_minus, self.a_nominal + self.a_tol_plus

    def b_limits(self) -> tuple[float, float]:
        return self.b_nominal - self.b_tol_minus, self.b_nominal + self.b_tol_plus

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Recipe":
        names = {f.name for f in fields(cls)}
        clean = {k: v for k, v in data.items() if k in names}
        if clean.get("fitting_expected_px") is not None:
            clean["fitting_expected_px"] = tuple(clean["fitting_expected_px"])
        return cls(**clean)


@dataclass
class BackgroundModel:
    """Colour of the matte background paper (OpenCV HSV: hue 0..179, sat/val 0..255)."""

    hue: float = 110.0          # royal blue
    hue_tol: float = 18.0
    sat_min: float = 70.0
    val_min: float = 40.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class JigConfig:
    """Station-level setup: where the cable lies in the image and how to read it."""

    roi: tuple[int, int, int, int] | None = None            # x, y, w, h in image pixels
    ignore_zones: list[tuple[int, int, int, int]] = field(default_factory=list)
    fiducial_zones: list[tuple[int, int, int, int]] = field(default_factory=list)
    fitting_side: str = "left"          # left | right | top | bottom
    strip_half_width_mm: float = 12.0
    frames_to_average: int = 5
    background: BackgroundModel = field(default_factory=BackgroundModel)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JigConfig":
        data = dict(data)
        bg = BackgroundModel(**data.pop("background", {}))
        names = {f.name for f in fields(cls)}
        clean = {k: v for k, v in data.items() if k in names}
        if clean.get("roi") is not None:
            clean["roi"] = tuple(clean["roi"])
        for key in ("ignore_zones", "fiducial_zones"):
            clean[key] = [tuple(z) for z in clean.get(key, [])]
        return cls(background=bg, **clean)
