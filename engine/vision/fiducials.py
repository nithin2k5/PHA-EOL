"""Camera-movement check using small reference marks fixed on the jig."""
from __future__ import annotations

import base64

import cv2
import numpy as np

SEARCH_MARGIN_PX = 40


def capture(image: np.ndarray, zones: list[tuple[int, int, int, int]]) -> list[dict]:
    """Store a reference patch for every fiducial zone (done at calibration time)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    refs = []
    for x, y, w, h in zones:
        ok, png = cv2.imencode(".png", gray[y:y + h, x:x + w])
        if not ok:
            raise ValueError("Could not encode fiducial patch")
        refs.append({"rect": [x, y, w, h], "template": base64.b64encode(png.tobytes()).decode("ascii")})
    return refs


def check(image: np.ndarray, refs: list[dict], max_shift_px: float = 3.0) -> tuple[bool, float, str]:
    """Return (ok, worst shift in px, message)."""
    if not refs:
        return True, 0.0, "no fiducials configured"
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    worst = 0.0
    for i, ref in enumerate(refs):
        x, y, w, h = ref["rect"]
        tpl = cv2.imdecode(np.frombuffer(base64.b64decode(ref["template"]), np.uint8), cv2.IMREAD_GRAYSCALE)
        x0, y0 = max(x - SEARCH_MARGIN_PX, 0), max(y - SEARCH_MARGIN_PX, 0)
        area = gray[y0:y + h + SEARCH_MARGIN_PX, x0:x + w + SEARCH_MARGIN_PX]
        if area.shape[0] < h or area.shape[1] < w:
            return False, float("inf"), f"Fiducial {i + 1} outside the image"
        res = cv2.matchTemplate(area, tpl, cv2.TM_CCOEFF_NORMED)
        _, best, _, loc = cv2.minMaxLoc(res)
        if best < 0.6:
            return False, float("inf"), f"Fiducial {i + 1} not found (dirty or covered?)"
        shift = float(np.hypot(x0 + loc[0] - x, y0 + loc[1] - y))
        worst = max(worst, shift)
    if worst > max_shift_px:
        return False, worst, f"Camera moved by {worst:.1f} px - recalibration required"
    return True, worst, "ok"
