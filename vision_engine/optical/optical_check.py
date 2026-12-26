"""
vision_engine/optical/optical_check.py
======================================
The optical measurement: measures a cable's cap and foam with either camera,
and judges each length against its part's tolerances:

  A   the cap: from its tip (P1) to where the foam starts (P2)
  B   the foam: from where it starts (P2) to where it ends (P3)

The measuring itself is done by the optical measurement engine (engine/, taken
from the OpticalMeasurement project); this module keeps each camera's
calibration and each part's settings, and turns the engine's results into the
OK / NG / ERROR the test console shows. It is a check of its own, next to the
stripe and object checks, and shares nothing with them but the cameras and the pictures kept.

Methodology:
  - Calibration: by two points, and nothing else. Once per camera the
    operator clicks two points at the cable's height whose distance apart is
    known (two holes of the fixture, two marks of a ruler laid there) and
    types that distance. This gives millimetres per pixel at the camera's
    frame size, until the camera is moved, refocused or resized. A scale
    kept from a box or from ruler marks, as earlier versions made them, isn't
    used: the camera has to be calibrated again.
  - Teach: on a good part the operator draws the inspection area (the whole
    cable, from before the cap to past the foam), a box tightly around the
    cap starting exactly at its tip, says which end the cap is at, and types
    A's and B's limits from the drawing. The cap's picture is kept with the
    part: on the line the cap is found by its shape, so the same cap design
    in another colour is found and measured too, and is then ERROR for its
    colour, which is compared with that picture's (see cap_colour). It may be turned at its sleeve: A is then
    measured along the cap and on along the cable. A box drawn round the foam is kept too,
    as distances from the cap's tip, with how the foam's surface and the
    cable's looked.
  - Inspect: a few camera frames are averaged and measured in the inspection
    area. The cable is followed from the cap on, and the foam is the stretch
    of it that looks like the taught foam, with cable on both sides, wherever
    it lies: not by its width, which a dark slot behind the cable can make look
    as thick as the foam well past its ends. OK when A and B are both within
    their limits, NG when either is out, ERROR when the cap isn't the colour
    it was taught with, when the cap or the foam can't
    be found or measured reliably, or nothing along the cable looks like
    the taught foam.
"""
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .. import camera, captures
from . import cap_colour
from ..config import ROOT_DIR, load_camera_config
from .engine import (AppSettings, CalibrationData, CalibrationError, InspectionResult,
                     MeasurementEngine, Status, annotate, cut_reference, library_entry,
                     scale_from_points, with_scale)

_MODELS_ROOT = os.path.join(ROOT_DIR, "vision_models")

# Saved in every model, so a model from a later, different engine is told apart
ENGINE = "optical_measure"

# Frames averaged for each measurement, evening out sensor noise
FRAMES = 3

# Which end of the inspection area the cap is at, and the engine's direction
# from the cap towards the foam for it, in image degrees (y points down)
SIDES = ("left", "right", "top", "bottom")
# One measurement at a time, in every OpticalCheck: the teach dialog starts a
# measurement on each change while Save measures again, and the engine is not
# known to be safe to run twice at once
_ENGINE_LOCK = threading.RLock()
_ANGLE = {"left": 0.0, "top": 90.0, "right": 180.0, "bottom": 270.0}

# The one calibration method, as saved with a scale
METHOD = "points"

# Points nearer than this, in pixels, give too coarse a scale: each is placed to
# about a pixel, which is then 1 % of every length measured
MIN_SCALE_PX = 100

# The limits each part keeps, in mm
LIMIT_KEYS = ("a_min", "a_max", "b_min", "b_max")

# Overlay colours (BGR)
_GREEN = (40, 170, 40)
_RED = (30, 30, 220)
_ORANGE = (0, 140, 255)
_CYAN = (255, 200, 0)


@dataclass
class OpticalResult:
    """Outcome of one optical measurement."""
    ok: bool
    judgement: str                  # "OK", "NG", "ERROR"
    part_number: str = ""
    a_mm: Optional[float] = None
    b_mm: Optional[float] = None
    a_ok: Optional[bool] = None
    b_ok: Optional[bool] = None
    a_limits: Optional[Tuple[float, float]] = None
    b_limits: Optional[Tuple[float, float]] = None
    colour_ok: Optional[bool] = None        # None when it wasn't compared
    colour: str = ""                # the cap's colour, by name, e.g. "green"
    colour_taught: str = ""
    seen: str = ""                  # e.g. "cap 12.04 mm, foam 30.05 mm"
    processing_time_ms: int = 0
    error: Optional[str] = None
    frame: Optional[np.ndarray] = None      # the averaged frame that was measured
    inspection: Optional[InspectionResult] = None   # the engine's result, for drawing

    def draw(self, img: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """A copy of `img`, by default the measured frame, with P1, P2 and P3
        and A and B drawn on it, each length in its verdict's colour."""
        img = self.frame if img is None else img
        if img is None:
            return None
        out = img.copy()
        ins = self.inspection
        if ins is None or not ins.points or ins.axis is None or out.shape != ins.image.shape:
            return out
        h, w = out.shape[:2]
        unit = max(1.0, min(w, h) / 600.0)
        thick = max(1, int(round(unit * 1.5)))
        font = 0.45 * unit
        n = ins.axis.n
        half = ins.marker_half_px
        pts = {k: np.asarray(v, float) for k, v in ins.points.items()}
        corners = ins.details.get("cap_match_corners")
        if corners is not None:
            cv2.polylines(out, [np.round(np.asarray(corners)).astype(np.int32)], True,
                          _RED if self.colour_ok is False else _CYAN,
                          thick if self.colour_ok is False else max(1, thick // 2), cv2.LINE_AA)
        if ins.accepted:
            off = -n * (half + 6 * unit)
            for a, b, name, mm, ok in (("P1", "P2", "A", self.a_mm, self.a_ok),
                                       ("P2", "P3", "B", self.b_mm, self.b_ok)):
                colour = _ORANGE if ok is None else _GREEN if ok else _RED
                pa, pb = pts[a] + off, pts[b] + off
                cv2.line(out, _pt(pa), _pt(pb), colour, thick, cv2.LINE_AA)
                for p in (pa, pb):
                    cv2.line(out, _pt(p - n * 5 * unit), _pt(p + n * 5 * unit), colour, thick,
                             cv2.LINE_AA)
                label = "%s %s" % (name, "--" if mm is None else "%.2f mm" % mm)
                _label(out, label, (pa + pb) / 2 - n * 10 * unit, font, colour, max(1, thick - 1))
        marker = _GREEN if ins.accepted else _ORANGE
        for p in pts.values():
            # Square to the part there: a cap may be turned from its cable
            m = ins.axis.normal(ins.axis.project(p)[0])
            cv2.line(out, _pt(p - m * half), _pt(p + m * half), marker, thick, cv2.LINE_AA)
        return out

    def draw_full(self) -> Optional[np.ndarray]:
        """The measured frame with everything the engine found drawn on it:
        the inspection area, the cap it matched, the points, the lengths and
        the verdict, as the OpticalMeasurement application shows them."""
        if self.inspection is None or self.inspection.image is None:
            return None if self.frame is None else self.frame.copy()
        out = annotate(self.inspection)
        corners = self.inspection.details.get("cap_match_corners")
        if self.colour_ok is False and corners is not None:
            corners = np.asarray(corners, float)
            unit = max(1.0, min(out.shape[:2]) / 600.0)
            cv2.polylines(out, [np.round(corners).astype(np.int32)], True, _RED,
                          max(2, int(round(unit * 1.5))), cv2.LINE_AA)
            _label(out, "%s cap" % self.colour,
                   (corners[:, 0].mean(), corners[:, 1].max() + 20 * unit), 0.45 * unit, _RED,
                   max(1, int(round(unit))))
        return out


def _pt(p) -> Tuple[int, int]:
    return int(round(p[0])), int(round(p[1]))


def _label(img, text, org, scale, colour, thick):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x = int(np.clip(org[0] - tw / 2, 2, img.shape[1] - tw - 2))
    y = int(np.clip(org[1], th + 4, img.shape[0] - base - 2))
    cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + base + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


# The engine's messages name the OpticalMeasurement application's controls;
# here the same things are called by this page's names
_WORDING = (
    ("teach this cap (Calibration > Cap) if it is a new cap design or the camera or zoom "
     "changed", "re-teach the part in Vision Settings if it is a new cap design or the "
                "camera or zoom changed"),
    ("teach the cap again (Calibration > Cap)", "re-teach the part in Vision Settings"),
    (" Use manual correction or improve the image.", " Check the light and the focus, "
                                                     "or re-teach the part."),
    (" and the foam detection settings", ""),
    ("region of interest", "inspection area"),
    ("the ROI", "the inspection area"),
    ("of the ROI", "of the inspection area"),
)


def _reworded(message: str) -> str:
    for old, new in _WORDING:
        message = message.replace(old, new)
    return message


def seen_text(a_mm, b_mm) -> str:
    if a_mm is None or b_mm is None:
        return ""
    return "cap %.2f mm, foam %.2f mm" % (a_mm, b_mm)


def colour_text(colour) -> str:
    """Why a cap of another colour (a cap_colour.CapColour) is an ERROR."""
    if colour.seen == colour.taught:
        return "Cap is another shade of %s than taught" % colour.taught
    return "Cap colour is %s, taught %s" % (colour.seen, colour.taught)


def describe(model: dict) -> Tuple[str, str]:
    """A part's A and B limits as "11.50 - 12.50"."""
    lim = model["limits"]
    return ("%.2f - %.2f" % (lim["a_min"], lim["a_max"]),
            "%.2f - %.2f" % (lim["b_min"], lim["b_max"]))


def check_limits(limits) -> Optional[str]:
    """Why these limits can't be used, or None when they can."""
    if limits is None or any(limits.get(k) is None for k in LIMIT_KEYS):
        return "Type A's and B's minimum and maximum."
    for name in ("a", "b"):
        lo, hi = limits[name + "_min"], limits[name + "_max"]
        if lo < 0 or hi < 0:
            return "%s's limits must not be negative." % name.upper()
        if lo >= hi:
            return "%s's minimum must be smaller than its maximum." % name.upper()
    return None


def box_inside(inner: dict, outer: dict) -> bool:
    return (inner["x"] >= outer["x"] and inner["y"] >= outer["y"]
            and inner["x"] + inner["width"] <= outer["x"] + outer["width"]
            and inner["y"] + inner["height"] <= outer["y"] + outer["height"])


def average_frames(frames) -> np.ndarray:
    if len(frames) == 1:
        return frames[0]
    acc = np.zeros(frames[0].shape, np.uint16)
    for f in frames:
        np.add(acc, f, out=acc, casting="unsafe")
    return cv2.convertScaleAbs(acc, alpha=1.0 / len(frames))


def compute_scale(points, value_mm: float) -> dict:
    """The scale from two `points` ((x, y) each, in image pixels, in any
    direction) that are `value_mm` apart: {"mm_per_px", "length_px",
    "points", "mm_per_100"}, the last being how many millimetres wrong a
    length of 100 mm is for each pixel a point is misplaced. Raises
    ValueError when no scale can be had from them.
    """
    if points is None or len(points) != 2:
        raise ValueError("Click the two points.")
    if value_mm is None or not value_mm > 0:
        raise ValueError("The distance must be more than 0 mm.")
    p1, p2 = (tuple(map(float, p)) for p in points)
    length_px = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    if length_px < MIN_SCALE_PX:
        raise ValueError("The points are only %d pixels apart. Choose two farther apart, at "
                         "least %d pixels." % (length_px, MIN_SCALE_PX))
    try:
        mm_per_px, _ = scale_from_points(p1, p2, value_mm)
    except CalibrationError as e:
        raise ValueError(str(e))
    return {"mm_per_px": mm_per_px, "length_px": length_px, "points": [list(p1), list(p2)],
            "mm_per_100": 100.0 / length_px}


class OpticalCheck:
    """The optical measurement on one camera: its calibration and its taught
    parts. `source` names the camera in camera_cfg.ini. Get one with
    for_camera()."""

    def __init__(self, source: str):
        self.source = source
        self.name = "Camera " + source[-1]
        self.capture_name = source.upper()
        self.models_dir = os.path.join(_MODELS_ROOT, f"{source}_optical")
        self.scale_file = os.path.join(self.models_dir, "calibration.json")

    # ── Calibration ─────────────────────────────────────────────────────────

    def _saved_scale(self) -> Optional[dict]:
        try:
            with open(self.scale_file, "r") as f:
                scale = json.load(f)
        except (OSError, ValueError):
            return None
        return scale if scale.get("mm_per_px") and scale.get("calibration") else None

    def load_scale(self) -> Optional[dict]:
        """{"calibration" (the engine's CalibrationData as a dict), "points",
        "method", "value_mm", "length_px", "frame_size", "mm_per_px",
        "created"}, or None when the camera isn't calibrated by two points."""
        scale = self._saved_scale()
        return scale if scale and scale.get("method") == METHOD else None

    def scale_outdated(self) -> bool:
        """True if the camera's only scale was not made from two points."""
        return self._saved_scale() is not None and self.load_scale() is None

    def save_scale(self, frame: np.ndarray, points, value_mm: float) -> dict:
        """Calibrate from two points clicked in `frame`, `value_mm` apart
        (see compute_scale), and save it."""
        found = compute_scale(points, value_mm)
        h, w = frame.shape[:2]
        for x, y in found["points"]:
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError("Both points must lie in the picture.")
        cal = with_scale(CalibrationData(), method="two_point",
                         mm_per_pixel=found["mm_per_px"], image_size=(w, h),
                         reference_mm=value_mm, reference_px=found["length_px"],
                         points=found["points"])
        scale = {"calibration": cal.to_dict(), "mm_per_px": found["mm_per_px"],
                 "frame_size": [w, h], "points": found["points"], "method": METHOD,
                 "value_mm": value_mm, "length_px": found["length_px"],
                 "created": cal.created_at}
        os.makedirs(self.models_dir, exist_ok=True)
        _write_json(self.scale_file, scale)
        return scale

    def calibration_for(self, frame_size) -> Tuple[Optional[CalibrationData], Optional[str]]:
        """(the calibration, None) for frames of `frame_size` (w, h), or
        (None, why there is none)."""
        scale = self.load_scale()
        if scale is None and self.scale_outdated():
            return None, f"{self.name}'s scale was not made from two points. " \
                         f"Calibrate it again in Vision Settings."
        if scale is None:
            return None, f"{self.name} is not calibrated for the optical measurement. " \
                         f"Calibrate it in Vision Settings."
        if tuple(scale["frame_size"]) != tuple(frame_size):
            return None, ("%s was calibrated at %d x %d, but the picture is %d x %d. "
                          "Calibrate it again." % ((self.name,) + tuple(scale["frame_size"])
                                                   + tuple(frame_size)))
        return CalibrationData.from_dict(scale["calibration"]), None

    # ── Model storage ───────────────────────────────────────────────────────

    def _model_path(self, part_number: str) -> str:
        safe = re.sub(r'[^A-Za-z0-9._-]', '_', part_number)
        return os.path.join(self.models_dir, f"{safe}.json")

    def load_model(self, part_number: str) -> Optional[dict]:
        try:
            with open(self._model_path(part_number), "r") as f:
                model = json.load(f)
        except (OSError, ValueError):
            return None
        if model.get("engine") != ENGINE or model.get("part_number") != part_number:
            return None
        return model

    def has_model(self, part_number: str) -> bool:
        return self.load_model(part_number) is not None

    def taught_parts(self) -> List[str]:
        """Part numbers with an optical measurement, as stored inside the
        files (a file name has had characters not allowed in it replaced)."""
        if not os.path.isdir(self.models_dir):
            return []
        parts = []
        for name in sorted(os.listdir(self.models_dir)):
            if not name.endswith(".json") or name == "calibration.json":
                continue
            try:
                with open(os.path.join(self.models_dir, name), "r") as f:
                    model = json.load(f)
            except (OSError, ValueError):
                continue
            if model.get("engine") == ENGINE and model.get("part_number"):
                parts.append(model["part_number"])
        return parts

    def save_model(self, model: dict):
        os.makedirs(self.models_dir, exist_ok=True)
        _write_json(self._model_path(model["part_number"]), model)

    def delete_model(self, part_number: str):
        path = self._model_path(part_number)
        if os.path.exists(path):
            os.remove(path)

    # ── Camera ──────────────────────────────────────────────────────────────

    def camera_settings(self) -> Tuple[int, int, int]:
        """(index, width, height) of the camera; index -1 when none is chosen."""
        return load_camera_config(self.source)

    # ── Measuring ───────────────────────────────────────────────────────────

    def measure(self, frames, roi: dict, side: str, cap: dict, limits: Optional[dict] = None,
                part_number: str = "", foam: Optional[dict] = None,
                cap_place: Optional[dict] = None) -> OpticalResult:
        """Measure `frames` (averaged) in the inspection area `roi` with the
        taught cap `cap` (a library entry), judged against `limits`; without
        limits the lengths are measured but not judged. `cap_place`: the
        box the cap was taught in, for a part on the line."""
        with _ENGINE_LOCK:
            return self._measure(frames, roi, side, cap, limits, part_number, foam, cap_place)

    def _measure(self, frames, roi, side, cap, limits, part_number, foam=None,
                 cap_place=None) -> OpticalResult:
        start = time.time()

        def _error(msg: str, frame=None, inspection=None) -> OpticalResult:
            return OpticalResult(ok=False, judgement="ERROR", part_number=part_number,
                                 error=msg, frame=frame if frame is not None
                                 else (frames[0] if frames else None),
                                 inspection=inspection,
                                 processing_time_ms=int((time.time() - start) * 1000))

        if not frames:
            return _error("No picture to measure")
        if side not in SIDES:
            return _error("Choose which end of the cable the cap is at.")
        frame = average_frames(frames)
        h, w = frame.shape[:2]
        cal, why = self.calibration_for((w, h))
        if cal is None:
            return _error(why, frame)
        judged = limits is not None
        if judged and check_limits(limits):
            return _error(check_limits(limits), frame)
        settings = AppSettings()
        d = settings.detection
        d.roi = [min(max(roi["x"] / w, 0.0), 1.0), min(max(roi["y"] / h, 0.0), 1.0),
                 min(max((roi["x"] + roi["width"]) / w, 0.0), 1.0),
                 min(max((roi["y"] + roi["height"]) / h, 0.0), 1.0)]
        d.expected_angle_deg = _ANGLE[side]
        d.cap_library = [dict(cap)]
        bad = d.validate()
        if bad:
            return _error(bad[0], frame)
        t = settings.tolerances
        if judged:
            t.cap_min_mm, t.cap_max_mm = float(limits["a_min"]), float(limits["a_max"])
            t.foam_min_mm, t.foam_max_mm = float(limits["b_min"]), float(limits["b_max"])
        else:
            # Measured only: any length passes, and is reported without a verdict
            t.cap_min_mm, t.foam_min_mm = 0.0, 0.0
            t.cap_max_mm = t.foam_max_mm = 1e9
        try:
            res = MeasurementEngine(settings, cal, foam, cap_place).inspect(frame, self.source)
        except Exception as e:      # the engine never should: a fault is an ERROR, not a crash
            return _error("Measurement failed: %s" % e, frame)

        a_ok = b_ok = colour = None
        if res.overall is Status.INVALID:
            judgement = "ERROR"
            error = _reworded(res.message or "Could not measure the cable")
        else:
            if judged:
                a_ok = res.cap_status is Status.PASS
                b_ok = res.foam_status is Status.PASS
                colour = cap_colour.compare(res.image, res.details.get("cap_match_corners"), cap,
                                            upright=side in ("top", "bottom"))
                if colour is None:
                    return _error("The cap's colour could not be read. Check the light, or "
                                  "re-teach the part.", frame, res)
                if not colour.ok:
                    # The picture's own verdict too
                    res.overall = Status.INVALID
            judgement = {Status.PASS: "OK", Status.FAIL: "NG"}.get(res.overall, "ERROR")
            error = None
            if judgement != "OK":
                wrong = [colour_text(colour)] if not colour.ok else []
                error = "; ".join(wrong + [
                    "%s %.2f mm, limits %.2f-%.2f" % (name, v, lo, hi)
                    for name, v, ok, lo, hi in (
                        ("A", res.cap_mm, a_ok, limits["a_min"], limits["a_max"]),
                        ("B", res.foam_mm, b_ok, limits["b_min"], limits["b_max"]))
                    if not ok])
        return OpticalResult(
            ok=judgement == "OK", judgement=judgement, part_number=part_number,
            a_mm=res.cap_mm, b_mm=res.foam_mm, a_ok=a_ok, b_ok=b_ok,
            a_limits=(limits["a_min"], limits["a_max"]) if judged else None,
            b_limits=(limits["b_min"], limits["b_max"]) if judged else None,
            colour_ok=colour.ok if colour else None, colour=colour.seen if colour else "",
            colour_taught=colour.taught if colour else "",
            seen=seen_text(res.cap_mm, res.foam_mm)
            + (", %s cap" % colour.seen if colour and not colour.ok else ""),
            processing_time_ms=int((time.time() - start) * 1000), error=error,
            frame=frame, inspection=res)

    def cap_entry(self, frames, cap_box: dict) -> dict:
        """The taught cap: its picture cut from `frames` (averaged) around
        `cap_box`, as the engine keeps it. Raises ValueError for a box too
        small to be a cap."""
        with _ENGINE_LOCK:
            frame = average_frames(frames)
            x0, y0 = cap_box["x"], cap_box["y"]
            crop = cut_reference(frame, (x0, y0, x0 + cap_box["width"],
                                         y0 + cap_box["height"]))
            return library_entry(crop, frame.shape[1])

    def teach(self, part_number: str, frames, roi: dict, cap_box: dict, side: str,
              limits: dict, foam_box: Optional[dict] = None) -> Tuple[dict, OpticalResult]:
        """Measure a good part with these settings and save them.

        `foam_box`, drawn around the foam, tells the foam from whatever else
        along the cable looks thick (a stretch of conduit, a fitting, hoses
        crossing it, a dark slot behind it); the box is kept as distances
        from the cap's tip, with how the foam looked in it, for the line to
        find it there again by its look (see line_foam).

        Refused when the part can't be measured; a part measured outside its
        limits is saved, as the operator has been asked to confirm it.
        """
        if side not in SIDES:
            raise ValueError("Choose which end of the cable the cap is at.")
        if check_limits(limits):
            raise ValueError(check_limits(limits))
        if not box_inside(cap_box, roi):
            raise ValueError("The cap box must lie inside the inspection area.")
        if foam_box is not None and not box_inside(foam_box, roi):
            raise ValueError("The foam box must lie inside the inspection area.")
        with _ENGINE_LOCK:
            cap = self.cap_entry(frames, cap_box)
            result = self.measure(frames, roi, side, cap, limits, part_number,
                                  foam={"box": foam_box} if foam_box else None)
        if result.judgement == "ERROR":
            raise ValueError("The good part could not be measured: %s" % result.error)
        h, w = frames[0].shape[:2]
        model = {"part_number": part_number, "engine": ENGINE, "frame_size": [w, h],
                 "roi": {k: int(roi[k]) for k in ("x", "y", "width", "height")},
                 "cap_box": {k: int(cap_box[k]) for k in ("x", "y", "width", "height")},
                 "cap_side": side, "cap": cap,
                 "limits": {k: float(limits[k]) for k in LIMIT_KEYS},
                 "taught_a_mm": round(result.a_mm, 3), "taught_b_mm": round(result.b_mm, 3),
                 "created": datetime.now().isoformat(timespec="seconds")}
        if foam_box:
            s1, s2, s3 = result.inspection.details["s"]
            model["foam_box"] = {k: int(foam_box[k]) for k in ("x", "y", "width", "height")}
            model["foam_offsets_px"] = [round(s2 - s1, 1), round(s3 - s1, 1)]
            # The box from the cap's tip, and how the foam looked in it: on
            # the line the foam is found there by its look (see
            # engine.foam_finder)
            d = result.inspection.details
            if d.get("foam_box_from_tip"):
                model["foam_box_from_tip_px"] = d["foam_box_from_tip"]
                model["foam_look"] = d["foam_look"]
                model["tip_offset_px"] = d["tip_offset"]
        self.save_model(model)
        return model, result

    def inspect(self, part_number: str, frame: Optional[np.ndarray] = None,
                frames: Optional[List[np.ndarray]] = None) -> OpticalResult:
        """Measure one part as taught. By default on the check's camera, from
        FRAMES frames averaged; pass `frame` to measure a still image instead,
        or `frames` the camera took one after another to use the last of those."""
        start = time.time()

        def _error(msg: str, frames=None) -> OpticalResult:
            print(f"[OPTICAL] {part_number}: ERROR - {msg}")
            return OpticalResult(ok=False, judgement="ERROR", part_number=part_number,
                                 error=msg, frame=frames[0] if frames else None,
                                 processing_time_ms=int((time.time() - start) * 1000))

        model = self.load_model(part_number)
        if model is None:
            return _error(f"No optical measurement taught for '{part_number}'")
        fw, fh = model["frame_size"]
        if frame is not None:
            frames = [frame]
        elif frames is not None:
            frames = [f.copy() for f in frames[-FRAMES:]]
            if not frames:
                return _error(f"No picture from {self.name}")
        else:
            index, width, height = self.camera_settings()
            stream = camera.acquire(index, width, height) if index >= 0 else None
            if stream is None:
                return _error(f"{self.name} not available")
            try:
                frames = capture_frames(stream)
            finally:
                stream.release()
            if not frames:
                return _error(f"No picture from {self.name}")
        h, w = frames[0].shape[:2]
        if (w, h) != (fw, fh):
            return _error(f"This picture is {w}x{h}, but this part was taught at "
                          f"{fw}x{fh}.", frames)

        result = self.measure(frames, model["roi"], model["cap_side"], model["cap"],
                              model["limits"], part_number, foam=line_foam(model),
                              cap_place=model.get("cap_box"))
        result.processing_time_ms = int((time.time() - start) * 1000)
        print(f"[OPTICAL] {part_number}: {result.judgement} "
              f"({result.seen or result.error}, {result.processing_time_ms} ms)")
        if result.judgement == "ERROR" and frame is None:
            # Kept as captured, so the frame can be measured again off the line
            saved = captures.save_raw(frames[0], self.capture_name + "_optical", part_number)
            if saved:
                print(f"[OPTICAL] {part_number}: frame saved to {saved}")
        return result


def line_foam(model: dict) -> Optional[dict]:
    """Where the engine is to find the foam on the line, from a model: by
    its look in the taught box, kept from the cap's tip; for a part taught
    before that was kept, in the box where it was drawn; and for one taught
    without a box, from its distances from the cap's tip."""
    foam = {}
    if model.get("foam_offsets_px"):
        foam["offsets"] = model["foam_offsets_px"]
    if model.get("foam_box_from_tip_px"):
        foam["box_from_tip"] = model["foam_box_from_tip_px"]
        foam["look"] = model.get("foam_look")
        foam["tip_offset"] = model.get("tip_offset_px")
    elif model.get("foam_box"):
        foam["box"] = model["foam_box"]
    return foam or None


def _write_json(path: str, data: dict):
    """Write JSON so a crash mid-write never leaves a half-written file."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=4)
        f.write("\n")
    os.replace(tmp, path)


_CHECKS = {}


def for_camera(source: str) -> OpticalCheck:
    """The optical measurement on camera `source`, e.g. "cam1"."""
    if source not in _CHECKS:
        _CHECKS[source] = OpticalCheck(source)
    return _CHECKS[source]


def capture_frames(stream, n: int = FRAMES) -> List[np.ndarray]:
    """`n` fresh frames one after another from an open camera stream."""
    frames, count = [], 0
    for _ in range(n):
        frame, count = stream.read_after(count, timeout=3.0)
        if frame is None:
            break
        frames.append(frame)
    return frames
