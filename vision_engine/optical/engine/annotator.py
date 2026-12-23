"""Draw measurement annotations over the inspected image."""
from __future__ import annotations

import cv2
import numpy as np

from .measurement_engine import InspectionResult, Status

YELLOW = (0, 255, 255)
RED = (0, 0, 255)
GREEN = (0, 220, 0)
ORANGE = (0, 165, 255)
CYAN = (255, 200, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
STATUS_COLOURS = {Status.PASS: (40, 170, 40), Status.FAIL: (30, 30, 220), Status.INVALID: (0, 140, 255)}


def _pt(p) -> tuple[int, int]:
    return int(round(p[0])), int(round(p[1]))


def _label(img, text, org, scale, colour, thick):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = int(org[0] - tw / 2), int(org[1])
    x = int(np.clip(x, 2, img.shape[1] - tw - 2))
    y = int(np.clip(y, th + 4, img.shape[0] - base - 2))
    cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + base + 2), BLACK, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def _fmt(mm, px):
    if mm is not None:
        return f"{mm:.2f} mm"
    if px is not None:
        return f"{px:.1f} px"
    return "--"


def annotate(result: InspectionResult, show_roi: bool = True) -> np.ndarray:
    if result.image is None:
        return np.zeros((240, 320, 3), np.uint8)
    img = result.image.copy()
    h, w = img.shape[:2]
    unit = max(1.0, min(w, h) / 600.0)
    thick = max(1, int(round(unit * 1.5)))
    fscale = 0.45 * unit

    if show_roi and result.roi_px:
        x0, y0, x1, y1 = result.roi_px
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), CYAN, max(1, thick // 2))

    corners = result.details.get("cap_match_corners")
    if corners is not None:
        cv2.polylines(img, [np.round(np.asarray(corners)).astype(np.int32)], True, CYAN, max(1, thick // 2),
                      cv2.LINE_AA)

    if result.points:
        axis = result.axis
        n = axis.n if axis is not None else np.array([0.0, 1.0])
        L = result.marker_half_px
        P = {k: np.asarray(v, float) for k, v in result.points.items()}
        marker = GREEN if result.accepted else ORANGE
        if result.accepted:
            off = -n * (L + 6 * unit)
            for a, b, col, name, mm, px in (("P1", "P2", YELLOW, "A", result.cap_mm, result.cap_px),
                                            ("P2", "P3", RED, "B", result.foam_mm, result.foam_px)):
                pa, pb = P[a] + off, P[b] + off
                cv2.arrowedLine(img, _pt(pa), _pt(pb), col, thick, cv2.LINE_AA, tipLength=min(0.3, 12 * unit / max(1, np.linalg.norm(pb - pa))))
                cv2.arrowedLine(img, _pt(pb), _pt(pa), col, thick, cv2.LINE_AA, tipLength=min(0.3, 12 * unit / max(1, np.linalg.norm(pb - pa))))
                mid = (pa + pb) / 2 - n * 10 * unit
                _label(img, f"{name} = {_fmt(mm, px)}", mid, fscale, col, max(1, thick - 1))
        for k, p in P.items():
            # Square to the part there: a cap may be turned from its cable
            m = n if axis is None else axis.normal(axis.project(p)[0])
            a, b = p - m * L, p + m * L
            cv2.line(img, _pt(a), _pt(b), marker, thick, cv2.LINE_AA)
            cv2.circle(img, _pt(p), max(3, int(3 * unit)), marker, -1, cv2.LINE_AA)
            _label(img, k, b + n * 14 * unit, fscale * 0.9, marker, max(1, thick - 1))

    # verdict banner
    col = STATUS_COLOURS[result.overall]
    text = result.overall.value + (" (manual)" if result.manual else "")
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fscale * 1.6, thick + 1)
    cv2.rectangle(img, (0, 0), (tw + 20, th + 20), col, -1)
    cv2.putText(img, text, (10, th + 10), cv2.FONT_HERSHEY_SIMPLEX, fscale * 1.6, WHITE, thick + 1, cv2.LINE_AA)
    if result.errors:
        _label(img, result.errors[0][:110], (w / 2, h - 12 * unit), fscale * 0.9, ORANGE, max(1, thick - 1))
    return img
