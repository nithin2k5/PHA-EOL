"""Draw measurement results onto the image."""
from __future__ import annotations

import cv2
import numpy as np

from .pipeline import Detection

GREEN = (60, 200, 60)
RED = (40, 40, 230)
AMBER = (0, 170, 255)
WHITE = (255, 255, 255)


def _pt(p) -> tuple[int, int]:
    return int(round(p[0])), int(round(p[1]))


def draw(image: np.ndarray, det: Detection, mm_per_px: float, a_mm: float | None, b_mm: float | None,
         a_ok: bool | None, b_ok: bool | None, unit: str = "mm") -> np.ndarray:
    out = image.copy()
    scale = max(image.shape[1] / 2000.0, 0.5)
    thick = max(1, int(round(2 * scale)))
    font = 1.4 * scale
    if det.axis is None:
        return out
    ax = det.axis
    px = 1.0 / mm_per_px
    tick = 10 * px          # half length of the edge markers
    offset = 16 * px        # dimension lines drawn beside the cable

    def edge_line(e, colour):
        cv2.line(out, _pt(ax.to_image(e.u, -tick)), _pt(ax.to_image(e.u, tick)), colour, thick, cv2.LINE_AA)

    def dim(label, e0, e1, value, ok, side):
        colour = AMBER if ok is None else (GREEN if ok else RED)
        v = side * offset
        p0, p1 = ax.to_image(e0.u, v), ax.to_image(e1.u, v)
        cv2.arrowedLine(out, _pt(p0), _pt(p1), colour, thick, cv2.LINE_AA, tipLength=0.02)
        cv2.arrowedLine(out, _pt(p1), _pt(p0), colour, thick, cv2.LINE_AA, tipLength=0.02)
        if value is not None:
            mid = ax.to_image(0.5 * (e0.u + e1.u), v + side * 4 * px)
            text = f"{label} = {value:.2f} {unit}" if unit == "mm" else f"{label} = {value:.1f} px"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, thick)
            org = (int(mid[0] - tw / 2), int(mid[1] + (th if side > 0 else 0)))
            cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, font, (0, 0, 0), thick + 3, cv2.LINE_AA)
            cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, font, colour, thick, cv2.LINE_AA)

    for e in det.edges:
        edge_line(e, WHITE)
    if det.fitting and det.foam_near:
        dim("A", det.fitting, det.foam_near, a_mm, a_ok, -1)
    if det.foam_near and det.foam_far:
        dim("B", det.foam_near, det.foam_far, b_mm, b_ok, 1)
    if det.error:
        cv2.putText(out, det.error, (int(20 * scale), int(50 * scale)), cv2.FONT_HERSHEY_SIMPLEX, font,
                    AMBER, thick, cv2.LINE_AA)
    return out
