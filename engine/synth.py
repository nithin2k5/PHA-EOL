"""Synthetic jig images with known dimensions - for tests, demos and development without hardware."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

BLUE_BGR = (175, 95, 35)
STEEL_BGR = (150, 150, 145)

COLOURS = {
    "white": (225, 228, 230),
    "lightgrey": (185, 185, 182),
    "grey": (120, 120, 118),
    "black": (32, 32, 34),
    "beige": (165, 190, 205),
    "brown": (40, 48, 60),
    "red": (70, 40, 215),
    "yellow": (30, 210, 235),
}


@dataclass
class SynthCable:
    """Cable layout in mm, measured along the axis from the fitting start."""

    fitting_colour: str = "white"
    fitting_width: float = 7.0
    fitting_length: float = 25.0
    has_eyelet: bool = True
    wire_length: float = 20.0
    conduit_width: float = 5.0
    foam_colour: str = "grey"
    foam_width: float = 12.0
    a: float = 115.0                    # fitting start -> foam start
    b: float = 50.0                     # foam length
    second_foam: tuple[float, float] | None = None   # (start offset after first foam end, length)
    bands: list[str] = field(default_factory=lambda: ["yellow", "yellow", "yellow"])
    text: str = "VH2"


@dataclass
class SynthScene:
    mm_per_px: float = 0.15
    size: tuple[int, int] = (3000, 900)     # w, h in px
    angle_deg: float = 0.6
    fitting_start: tuple[float, float] = (60.0, 67.0)  # mm from image top-left
    noise: float = 4.0
    lighting_gradient: float = 0.15
    seed: int = 0
    supersample: int = 3
    background_bgr: tuple[int, int, int] = BLUE_BGR      # paper colour behind the cable


def _poly(origin, d, n, u0, u1, half, s):
    pts = [origin + u0 * d + half * n, origin + u1 * d + half * n,
           origin + u1 * d - half * n, origin + u0 * d - half * n]
    return np.round(np.array(pts) * s).astype(np.int32)


def render(cable: SynthCable, scene: SynthScene = SynthScene()) -> tuple[np.ndarray, dict]:
    """Return (BGR image, truth) where truth holds A, B in mm and the fitting start pixel."""
    rng = np.random.default_rng(scene.seed)
    s = scene.supersample
    w, h = scene.size
    W, H = w * s, h * s
    img = np.empty((H, W, 3), np.uint8)
    img[:] = scene.background_bgr
    # Steel jig visible above and below the paper strip.
    band = int(H * 0.22)
    img[:band] = STEEL_BGR
    img[-band:] = STEEL_BGR

    k = 1.0 / scene.mm_per_px          # px per mm (output scale)
    ang = np.deg2rad(scene.angle_deg)
    d = np.array([np.cos(ang), np.sin(ang)])
    n = np.array([-d[1], d[0]])
    o = np.array(scene.fitting_start) * k   # fitting start, output px

    def seg(u0, u1, width, colour):
        cv2.fillPoly(img, [_poly(o, d, n, u0 * k, u1 * k, width / 2 * k, s)], colour, lineType=cv2.LINE_AA)

    total = cable.a + cable.b + 120
    # conduit along everything after the fitting
    seg(cable.fitting_length - 1, total, cable.conduit_width, COLOURS["black"])
    if cable.has_eyelet:
        seg(-cable.wire_length, 0.5, 1.5, (170, 170, 175))          # steel inner wire
        c = (o - (cable.wire_length + 4) * k * d) * s
        cv2.circle(img, tuple(np.round(c).astype(int)), int(4.5 * k * s), (190, 190, 195), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(np.round(c).astype(int)), int(2.0 * k * s), scene.background_bgr, -1, cv2.LINE_AA)
    seg(0, cable.fitting_length, cable.fitting_width, COLOURS[cable.fitting_colour])
    seg(cable.fitting_length * 0.6, cable.fitting_length * 0.6 + 1.2, cable.fitting_width * 0.8,
        tuple(int(c * 0.8) for c in COLOURS[cable.fitting_colour]))      # groove
    for i, colour in enumerate(cable.bands):
        u = cable.fitting_length + 8 + i * 3
        seg(u, u + 1.5, cable.conduit_width, COLOURS[colour])

    def foam(u0, length):
        mask = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mask, [_poly(o, d, n, u0 * k, (u0 + length) * k, cable.foam_width / 2 * k, s)], 255,
                     lineType=cv2.LINE_AA)
        base = np.array(COLOURS[cable.foam_colour], np.float32)
        tex = rng.normal(0, 12, (H // s + 1, W // s + 1)).astype(np.float32)
        tex = cv2.resize(tex, (W, H), interpolation=cv2.INTER_NEAREST)
        foam_img = np.clip(base[None, None, :] + tex[..., None], 0, 255)
        alpha = (mask.astype(np.float32) / 255.0)[..., None]
        img[:] = (img * (1 - alpha) + foam_img * alpha).astype(np.uint8)

    foam(cable.a, cable.b)
    if cable.second_foam:
        off, length = cable.second_foam
        foam(cable.a + cable.b + off, length)

    if cable.text:
        p = (o + (cable.a - 30) * k * d - 1.5 * k * n) * s
        cv2.putText(img, cable.text, tuple(np.round(p).astype(int)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.09 * k * s / 10, (220, 220, 220), max(1, s), cv2.LINE_AA)

    out = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    if scene.lighting_gradient:
        ramp = np.linspace(1 - scene.lighting_gradient, 1 + scene.lighting_gradient / 2, w, dtype=np.float32)
        out *= ramp[None, :, None]
    out += rng.normal(0, scene.noise, out.shape).astype(np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)
    truth = {"a": cable.a, "b": cable.b, "fitting_px": (float(o[0]), float(o[1])), "mm_per_px": scene.mm_per_px}
    return out, truth


def render_checkerboard(scene: SynthScene = SynthScene(), pattern=(9, 6), square_mm: float = 20.0) -> np.ndarray:
    """Flat checkerboard on the cable plane, same scale as `render` - for calibration tests."""
    w, h = scene.size
    k = 1.0 / scene.mm_per_px
    s = scene.supersample
    img = np.full((h * s, w * s), 200, np.uint8)
    cols, rows = pattern[0] + 1, pattern[1] + 1
    x0 = (w - cols * square_mm * k) / 2
    y0 = (h - rows * square_mm * k) / 2
    for r in range(rows):
        for c in range(cols):
            colour = 30 if (r + c) % 2 == 0 else 230
            p0 = np.array([x0 + c * square_mm * k, y0 + r * square_mm * k]) * s
            p1 = p0 + square_mm * k * s
            cv2.rectangle(img, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int) - 1), colour, -1)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
