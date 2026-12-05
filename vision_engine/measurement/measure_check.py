"""
vision_engine/measurement/measure_check.py
==========================================
Measures two lengths along a cable with camera 1, and judges each against
its part's tolerances:

  A   from where the fitting starts to where the foam pad starts
  B   the length of the foam pad

The measuring itself is done by the measurement engine (the engine package,
see engine/__init__.py); this module keeps each part's settings and the
camera's scale, and turns the engine's results into the OK / NG / ERROR the
test console shows.

Methodology:
  - Scale: a ruler lies in the picture at the cable's height. The operator
    marks a known length on it once per camera, which gives millimetres per
    pixel at the camera's frame size. It holds until the camera is moved,
    refocused or set to another size.
  - Teach: on a good part, the operator draws the cable box: along the
    cable from just before the fitting to past the foam pad, and says which
    end the fitting is at. The box's centre line is the guide line the
    engine follows from the fitting along the cable. The operator types
    each length's nominal and tolerances, from the drawing; the good part
    is measured to show it passes them.
  - Inspect: a few camera frames are averaged and measured along the
    guide line. OK when A and B are both within tolerance, NG when either is
    out, ERROR when the engine can't find the fitting or the foam pad.
"""
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple

import numpy as np

from engine import LineMeasureEngine, Recipe, Status
from engine.vision import overlay

from .. import camera, captures
from ..config import ROOT_DIR, load_camera_config

_MODELS_ROOT = os.path.join(ROOT_DIR, "vision_models")

# Saved in every model, so a model from a later, different engine is told apart
ENGINE = "line_measure"

# Frames averaged for each measurement: the engine evens out sensor noise
# over them, so an edge falls on the same pixel from one cable to the next
FRAMES = 3

# Which end of the cable box the fitting is at
SIDES = ("left", "right", "top", "bottom")

# A scale from a length shorter than this, in pixels, is too coarse to trust
MIN_SCALE_PX = 50


@dataclass
class MeasureResult:
    """Outcome of one measurement."""
    ok: bool
    judgement: str                  # "OK", "NG", "ERROR"
    part_number: str = ""
    a_mm: Optional[float] = None
    b_mm: Optional[float] = None
    a_ok: Optional[bool] = None
    b_ok: Optional[bool] = None
    a_limits: Optional[Tuple[float, float]] = None
    b_limits: Optional[Tuple[float, float]] = None
    seen: str = ""                  # e.g. "A 115.04 mm, B 50.05 mm"
    processing_time_ms: int = 0
    error: Optional[str] = None
    frame: Optional[np.ndarray] = None      # the averaged frame that was measured
    detection: object = None                # the engine's Detection, for drawing
    mm_per_px: Optional[float] = None       # the scale the engine drew with

    def draw(self, img: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """A copy of `img`, by default the measured frame, with the edges
        found and A and B drawn on it in their verdict's colour."""
        img = self.frame if img is None else img
        if img is None or self.detection is None or not self.mm_per_px:
            return None if img is None else img.copy()
        return overlay.draw(img, self.detection, self.mm_per_px,
                            self.a_mm, self.b_mm, self.a_ok, self.b_ok)


def seen_text(a_mm, b_mm) -> str:
    if a_mm is None or b_mm is None:
        return ""
    return "A %.2f mm, B %.2f mm" % (a_mm, b_mm)


def guide_line(box: dict, side: str) -> Tuple[float, float, float, float]:
    """The guide line through a cable box, from its fitting end to the other.

    `box` is {"x", "y", "width", "height"}; the line runs along its middle.
    """
    x, y, w, h = box["x"], box["y"], box["width"], box["height"]
    cx, cy = x + w / 2.0, y + h / 2.0
    return {"left": (x, cy, x + w, cy), "right": (x + w, cy, x, cy),
            "top": (cx, y, cx, y + h), "bottom": (cx, y + h, cx, y)}[side]


def recipe_of(model: dict) -> Recipe:
    return Recipe.from_dict(model["recipe"])


def describe(model: dict) -> Tuple[str, str]:
    """A part's A and B as "115.00 -0.50/+0.50"."""
    r = recipe_of(model)
    return ("%.2f -%.2f/+%.2f" % (r.a_nominal, r.a_tol_minus, r.a_tol_plus),
            "%.2f -%.2f/+%.2f" % (r.b_nominal, r.b_tol_minus, r.b_tol_plus))


class MeasureCheck:
    """The measurement on one camera: its scale and its taught parts.

    `source` names the camera in camera_cfg.ini. Get one with for_camera().
    """

    def __init__(self, source: str):
        self.source = source
        self.name = "Camera " + source[-1]
        self.capture_name = source.upper()
        self.models_dir = os.path.join(_MODELS_ROOT, f"{source}_measure")
        self.scale_file = os.path.join(self.models_dir, "scale.json")

    # ── Scale ───────────────────────────────────────────────────────────────

    def load_scale(self) -> Optional[dict]:
        """{"mm_per_px", "frame_size", "length_mm", "length_px", "box",
        "created"}, or None when the camera has no scale yet."""
        try:
            with open(self.scale_file, "r") as f:
                scale = json.load(f)
        except (OSError, ValueError):
            return None
        return scale if scale.get("mm_per_px") else None

    def save_scale(self, box: dict, length_mm: float, frame_size: Tuple[int, int]) -> dict:
        """Set the scale from a box whose long side spans `length_mm` on the ruler."""
        length_px = float(max(box["width"], box["height"]))
        if length_px < MIN_SCALE_PX:
            raise ValueError("The marked length is only %d pixels long. Mark a longer "
                             "stretch of the ruler, at least %d pixels."
                             % (length_px, MIN_SCALE_PX))
        if length_mm <= 0:
            raise ValueError("The length must be more than 0 mm.")
        scale = {"mm_per_px": length_mm / length_px, "frame_size": list(frame_size),
                 "length_mm": length_mm, "length_px": length_px, "box": dict(box),
                 "created": datetime.now().isoformat(timespec="seconds")}
        os.makedirs(self.models_dir, exist_ok=True)
        with open(self.scale_file, "w") as f:
            json.dump(scale, f, indent=4)
            f.write("\n")
        return scale

    def scale_for(self, frame_size) -> Tuple[Optional[float], Optional[str]]:
        """(mm per pixel, None) for frames of `frame_size` (w, h), or
        (None, why there is none)."""
        scale = self.load_scale()
        if scale is None:
            return None, f"{self.name} has no scale yet. Calibrate it in Vision Settings."
        if tuple(scale["frame_size"]) != tuple(frame_size):
            return None, ("%s's scale was set at %d x %d, but the picture is %d x %d. "
                          "Calibrate it again." % ((self.name,) + tuple(scale["frame_size"])
                                                   + tuple(frame_size)))
        return float(scale["mm_per_px"]), None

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
        return model if model.get("engine") == ENGINE else None

    def has_model(self, part_number: str) -> bool:
        return self.load_model(part_number) is not None

    def taught_parts(self) -> List[str]:
        """Part numbers with a measurement, as stored inside the files (a
        file name has had characters not allowed in file names replaced)."""
        if not os.path.isdir(self.models_dir):
            return []
        parts = []
        for name in sorted(os.listdir(self.models_dir)):
            if not name.endswith(".json") or name == "scale.json":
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
        with open(self._model_path(model["part_number"]), "w") as f:
            json.dump(model, f, indent=4)
            f.write("\n")

    def delete_model(self, part_number: str):
        path = self._model_path(part_number)
        if os.path.exists(path):
            os.remove(path)

    # ── Camera ──────────────────────────────────────────────────────────────

    def camera_settings(self) -> Tuple[int, int, int]:
        """(index, width, height) of the camera; index -1 when none is chosen."""
        return load_camera_config(self.source)

    # ── Measuring ───────────────────────────────────────────────────────────

    def measure(self, frames, box: dict, side: str, recipe: Recipe,
                part_number: str = "") -> MeasureResult:
        """Measure `frames` (averaged) along the cable box, judged against `recipe`."""
        start = time.time()

        def _error(msg: str) -> MeasureResult:
            return MeasureResult(ok=False, judgement="ERROR", part_number=part_number,
                                 error=msg, frame=frames[0] if frames else None,
                                 processing_time_ms=int((time.time() - start) * 1000))

        if not frames:
            return _error("No picture to measure")
        h, w = frames[0].shape[:2]
        mm_per_px, why = self.scale_for((w, h))
        if mm_per_px is None:
            return _error(why)
        try:
            res = LineMeasureEngine(guide_line(box, side), mm_per_px).measure_frames(
                frames, recipe)
        except Exception as e:      # the engine is new here: a fault is an ERROR, not a crash
            return _error("Measurement failed: %s" % e)
        judgement = {Status.OK: "OK", Status.NG: "NG"}.get(res.status, "ERROR")
        error = None
        if judgement == "ERROR":
            error = res.message or "Could not measure the cable"
        elif judgement == "NG":
            a_lo, a_hi = recipe.a_limits()
            b_lo, b_hi = recipe.b_limits()
            error = "; ".join(
                "%s %.2f mm, limits %.2f-%.2f" % (name, v, lo, hi)
                for name, v, ok, lo, hi in (("A", res.a_mm, res.a_ok, a_lo, a_hi),
                                            ("B", res.b_mm, res.b_ok, b_lo, b_hi))
                if not ok)
        return MeasureResult(
            ok=judgement == "OK", judgement=judgement, part_number=part_number,
            a_mm=res.a_mm, b_mm=res.b_mm, a_ok=res.a_ok, b_ok=res.b_ok,
            a_limits=recipe.a_limits(), b_limits=recipe.b_limits(),
            seen=seen_text(res.a_mm, res.b_mm),
            processing_time_ms=int((time.time() - start) * 1000), error=error,
            frame=res.image, detection=res.detection, mm_per_px=mm_per_px)

    def teach(self, part_number: str, frames, box: dict, side: str,
              recipe: Recipe) -> Tuple[dict, MeasureResult]:
        """Measure a good part with these settings and save them.

        Refused when the part can't be measured; a part measured outside its
        tolerances is saved, as the operator has been asked to confirm it.
        """
        if side not in SIDES:
            raise ValueError("Choose which end of the cable the fitting is at.")
        recipe.part_number = part_number
        result = self.measure(frames, box, side, recipe, part_number)
        if result.judgement == "ERROR":
            raise ValueError("The good part could not be measured: %s" % result.error)
        h, w = frames[0].shape[:2]
        model = {"part_number": part_number, "engine": ENGINE, "frame_size": [w, h],
                 "box": {k: int(box[k]) for k in ("x", "y", "width", "height")},
                 "fitting_side": side, "recipe": recipe.to_dict(),
                 "taught_a_mm": round(result.a_mm, 3), "taught_b_mm": round(result.b_mm, 3),
                 "created": datetime.now().isoformat(timespec="seconds")}
        self.save_model(model)
        return model, result

    def inspect(self, part_number: str, frame: Optional[np.ndarray] = None) -> MeasureResult:
        """Measure one part as taught. By default on the check's camera, from
        FRAMES frames averaged; pass `frame` to measure a still image instead."""
        start = time.time()

        def _error(msg: str, frames=None) -> MeasureResult:
            print(f"[MEASURE] {part_number}: ERROR - {msg}")
            return MeasureResult(ok=False, judgement="ERROR", part_number=part_number,
                                 error=msg, frame=frames[0] if frames else None,
                                 processing_time_ms=int((time.time() - start) * 1000))

        model = self.load_model(part_number)
        if model is None:
            return _error(f"No measurement taught for '{part_number}'")
        fw, fh = model["frame_size"]
        if frame is not None:
            frames = [frame]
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

        result = self.measure(frames, model["box"], model["fitting_side"],
                              recipe_of(model), part_number)
        result.processing_time_ms = int((time.time() - start) * 1000)
        print(f"[MEASURE] {part_number}: {result.judgement} "
              f"({result.seen or result.error}, {result.processing_time_ms} ms)")
        if result.judgement == "ERROR" and frame is None:
            # Kept as captured, so the frame can be measured again off the line
            saved = captures.save_raw(frames[0], self.capture_name, part_number)
            if saved:
                print(f"[MEASURE] {part_number}: frame saved to {saved}")
        return result


_CHECKS = {}


def for_camera(source: str) -> MeasureCheck:
    """The measurement on camera `source`, e.g. "cam1"."""
    if source not in _CHECKS:
        _CHECKS[source] = MeasureCheck(source)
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
