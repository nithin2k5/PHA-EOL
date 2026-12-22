"""
vision_engine/stripes/stripe_check.py
=====================================
Checks the painted stripes on a cable, with either camera. Each camera has
its own taught parts and its own learnt colours (see StripeCheck).

Each part number has one or more groups of painted bands round its cable,
for example three yellow stripes near one end and two red ones near the
other. A check passes when every group is found: the cable's body colour,
the expected number of stripes, and each stripe in the expected colour.

The judging itself is done by marker_engine (see marker_engine/README.md);
this module keeps each part's groups and turns the engine's verdicts into the
OK / NG / ERROR the test console shows.

Methodology:
  - Teach: on a good part, the operator draws two ROIs for each group: the
    cable ROI, along the cable where the stripes are with some of the bench
    above and below it, then the stripes ROI inside it, round the stripes
    with a little cable either side. The engine finds the cable's edges in
    the cable ROI and the stripes across it in the stripes ROI, and the body
    and stripe colours of the good part are taught from what it sees.
  - Inspect: each group is judged in its own two ROIs. The cable may sit a
    little higher or lower, or lie a few degrees off, but must run along the
    long side of its cable ROI. A part with one group is marked in a
    different place on each cable, so its stripes are looked for by their
    colour along the whole cable ROI, not only in the stripes ROI; with
    several groups each keeps to its own stripes ROI, so one group isn't
    taken for another.
  - The engine only ever sees the stretch of the cable ROI round the
    stripes (see _local): a cable ROI drawn along a whole cable takes in
    its bends, which a straight fit end to end can't follow. The stripes
    ROI also bounds how thick the cable is taken to be, so the bright line
    a glossy cable reflects along its length isn't taken for the cable.
  - Stripes found anywhere along the cable ROI are judged as well as where
    they were taught. At teach the cable is traced along its whole cable
    ROI (see _cable_path), so the cable's angle and thickness where the
    stripes are found are known. Where the cable's edges don't show, as
    with a black cable on a black background, the stripes, which go right
    round the cable, show where it is (see _band_from_stripes).
  - Coloured stripes on a neutral cable are found mainly by colour. White
    and grey bands also count when their contrast spans the cable, unlike
    a reflection running along it.
  - A live OK requires all groups to pass on the same steady frames.
    Wrong colours or counts give NG. A picture that cannot be judged
    reliably (blur, glare, occlusion, changed lighting) gives ERROR.

Parts taught with the earlier stripe check are kept in the list, but are
judged ERROR until they are re-taught.
"""
import json
import os
import re
import tempfile
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Tuple

import cv2
import numpy as np

from marker_engine import (FAIL, NO_CABLE, PASS, PresetStore, Recipe, SetupError,
                           detect, evaluate)
from marker_engine.calibration import TeachSession
from marker_engine.colors import (ACHROMATIC_CHROMA, ColourReference, bgr_to_lab, chroma,
                                   delta_e_2000, hue_deg)
from marker_engine.cycle import FrameResult, InspectionCycle
from marker_engine.detection import PRESENT
from marker_engine.evaluation import INDETERMINATE

from .. import camera, captures
from ..config import BASE_HEIGHT, BASE_WIDTH, ROOT_DIR, load_camera_config

_MODELS_ROOT = os.path.join(ROOT_DIR, "vision_models")

# The last picture a stripe group couldn't be read from, with its ROIs and
# the reason, kept so it can be looked into away from the line
FAILED_READ_DIR = os.path.join(ROOT_DIR, "logs", "stripe_read_failed")
# Each camera's stripe parts, in a folder of their own. Camera 2's stay
# where they were before camera 1 had a stripe check too.
_MODEL_FOLDERS = {"cam2": "stripes"}

# Saved in every model taught with marker_engine; a model without it was
# taught with the earlier stripe check and has to be re-taught
ENGINE = "marker_engine"

# The engine's named colours, as calibrated on the fixture camera for the
# marker app. The cable and the stripes are taught from the good part, so
# these name what was seen, and a stripe much nearer another colour than the
# taught one can't pass.
_PRESETS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "colour_presets.json")
_SHIPPED = PresetStore(_PRESETS_FILE)
COLOURS = tuple(_SHIPPED.names())

# Names the cameras no longer tell apart, and the colour each now counts as:
# pale yellow is yellow, and a part taught as pale yellow is judged as yellow
_MERGED = {"pale yellow": "yellow"}

# Stripe colours that come in more than one shade on these cables, by the
# hue, least chroma and least lightness every shade of them has: yellow
# stripes come strong or pale, and a part taught on one passes the other.
# White has too little chroma for it, and orange and green are too far round
# in hue.
_ANY_SHADE = {"yellow": {"hue": 100.0, "hue_tol": 22.0, "min_chroma": 12.0, "min_l": 50.0}}


class _AnyShade(ColourReference):
    """A colour that matches its taught shade, or any shade of its hue."""

    def __init__(self, taught: ColourReference, hue: float, hue_tol: float,
                 min_chroma: float, min_l: float):
        super().__init__(taught.name, taught.lab, taught.tol, taught.achromatic,
                         taught.tol_l, taught.max_chroma, taught.hue_tol_deg)
        self.taught = taught
        self.hue, self.hue_tol = hue, hue_tol
        self.min_chroma, self.min_l = min_chroma, min_l

    def distance(self, lab) -> float:
        lab = np.asarray(lab, np.float32)
        d = self.taught.distance(lab)
        if float(chroma(lab)) < self.min_chroma or float(lab[0]) < self.min_l:
            return d
        dh = abs(float(hue_deg(lab)) - self.hue)
        return min(d, min(dh, 360.0 - dh) / self.hue_tol)


def _stripe_shades(recipe: Recipe, presets: PresetStore) -> Optional[ColourReference]:
    """The taught stripe colour, taking its other shades (see _ANY_SHADE),
    or None when it has no others."""
    band = _ANY_SHADE.get(recipe.stripe_colour)
    taught = recipe.stripe_reference(presets)
    if band is None or taught is None:
        return None
    return _AnyShade(taught, **band)

def _fits(ref: dict) -> bool:
    """True if a shade can be the colour it is named: a coloured shade can't
    be black, grey or white, nor a colourless one red or yellow. A part saved
    under a wrong name would otherwise teach the camera that name for good."""
    shipped = _SHIPPED.get(ref.get("name"))
    return (shipped is not None
            and ColourReference.from_dict(ref).achromatic == shipped.achromatic)


def _load_learnt(path: str) -> List[dict]:
    try:
        with open(path, "r") as f:
            return [d for d in json.load(f).get("colours", []) if _fits(d)]
    except (OSError, AttributeError, KeyError, TypeError, IndexError, ValueError):
        return []


# The cable itself is only ever black or grey
CABLE_COLOURS = ("black", "grey")

# A stripe with more colour than this, once the cable's tint is taken off
# it, is a coloured stripe; one with less is black, grey or white. It is the
# most colour the shipped grey and white allow.
STRIPE_CHROMA_MIN = 12.0


def _stripe_name(lab, body_lab, presets: PresetStore) -> str:
    """The colour a stripe of shade `lab`, on a cable of shade `body_lab`, is.

    The camera tints the whole picture and washes colours out: a green
    stripe may show half the colour of the green preset. Ranked by distance
    alone such a stripe lay nearer grey, the colourless shade with the
    loosest limit, than any colour, so every pale colour read as grey, white
    or black. The cable is black or grey, so its tint is the camera's and is
    taken off the stripe. A stripe with colour left is then named by its hue,
    lightness only telling apart colours of one hue such as brown and orange;
    one without, by its lightness.
    """
    lab = np.array(lab, np.float32)
    lab[1:] -= np.asarray(body_lab, np.float32)[1:]
    refs = presets.all()
    if float(chroma(lab)) <= STRIPE_CHROMA_MIN:
        return min((r for r in refs if r.achromatic), key=lambda r: r.distance(lab)).name
    hue = float(hue_deg(lab))

    def apart(ref):
        dh = abs(hue - float(hue_deg(ref.lab)))
        return min(dh, 360.0 - dh) + 0.5 * abs(float(lab[0] - ref.lab[0]))
    return min((r for r in refs if not r.achromatic), key=apart).name

# Frames taken from the camera for teaching a good part, as the marker app
# takes several auto samples so the tolerances cover frame-to-frame noise
TEACH_FRAMES = 5

# How long a live check keeps taking fresh sets of frames while each set
# disagrees (see _inspect_live), from the first frame
LIVE_TIMEOUT_S = 6.0


def time_scale(frame_size) -> float:
    """How many times longer a check may take on frames of `frame_size`
    (w, h) than on 1920x1080 ones: as many as it has times the pixels.
    Judging stripes on the line PC takes about 2.5 s a 4K frame, so the
    cycle's five frames could never come within its 4 s at 4K."""
    w, h = frame_size
    return max(1.0, (w * h) / float(BASE_WIDTH * BASE_HEIGHT))

# The smallest ROIs the engine can work in (see marker_engine/detection.py):
# the cable ROI's long and short sides, and the stripes ROI's sides
MIN_CABLE_BOX = (20, 12)
MIN_STRIPE_BOX = 8

# The thinnest cable the engine looks for, as a share of the cable ROI's
# short side. The marker app's ROI hugs the cable, but here it takes in the
# bench above and below, where a thin wire may be only a few percent of it.
# Only the engine's default: each judgement bounds the width by the stripes
# ROI instead (see _local).
MIN_CABLE_WIDTH = 0.03

# The engine finds the cable as one straight band across its ROI. A cable
# ROI drawn along a whole cable takes in its bends, and fitted end to end the
# band misses the cable at the stripes. So the engine is given a stretch of
# the cable ROI round the stripes: this far beyond each end of the stripes
# ROI (or twice the stripes ROI's length, if more), which is near straight.
STRETCH_PX = 150
# ...but never more than this, so a wide stripes ROI doesn't take in the
# cable's ends, where it may be thicker or bend
MAX_STRETCH_PX = 220

# Bench the engine needs above and below the cable to see its edges
# against, either side of the stripes ROI: this many pixels, or half the
# stripes ROI's height if more. A cable ROI drawn tighter is widened to it;
# one with more is left as drawn, so other wires nearby stay out of it.
BENCH_PX = 40

# The stripes go right round the cable, so the cable is no thicker than the
# stripes ROI drawn round them is tall, and when the ROI is drawn tight, not
# much thinner: the cable is looked for between these shares of its height.
# Without the bound, a bright line reflected along a glossy cable has edges
# as strong as the cable's own, and the engine took the reflection, or the
# dark strip beside it, for the cable.
CABLE_IN_STRIPES_ROI = (0.3, 1.2)

# A stripes ROI is often drawn loose, two or more times the cable's
# thickness, so the narrowest cable looked for is never more than this.
NARROWEST_CABLE_PX = 8

# At teach, the cable is measured every this many pixels along its cable ROI
# (see _cable_path)
PATH_STEP_PX = 60
# ...keeping readings this close to the taught thickness, as a share of it
PATH_WIDTH_TOL = 0.25

# How far from its taught angle the cable is looked for. The fixture holds
# it at much the same angle on every part; looking at every angle, a line
# from the thicker sleeve at a cable's end to the cable beyond can fit
# better than the cable itself, and tilts the band off the stripes.
ANGLE_TOL_DEG = 1.5

# The thickest bright line along the cable taken out of the picture the
# cable's outline is found in (see marker_engine.detection._without_highlights):
# this share of the stripes ROI's height, but no more than REFLECTION_PX, so
# it stays below the narrowest cable looked for and the cable itself is
# never taken out.
HIGHLIGHT_IN_STRIPES_ROI = 0.35
REFLECTION_PX = 8
# Once the cable's thickness is known, a line up to this share of it is taken
# out if that is more: a thick glossy cable reflects a line wider than
# REFLECTION_PX, and the strip of cable beside it was taken for the cable.
REFLECTION_IN_CABLE = 0.45

# Stripes go right round the cable. If their paint stands this many times
# taller than the cable found, only part of the cable was found.
PAINT_OVER_CABLE = 1.4


@dataclass
class GroupResult:
    """How one taught stripe group fared."""
    ok: bool
    colour: str
    expected: int                   # stripes taught
    count: int = 0                  # stripes found
    seen: str = ""                  # e.g. "red x3"
    # The cable ROI the group was judged in, (x, y, w, h)
    region: Optional[Tuple[int, int, int, int]] = None
    stripe_boxes: List[np.ndarray] = field(default_factory=list)
    status: str = ""                # the engine's verdict, e.g. "FAIL"
    reasons: List[str] = field(default_factory=list)
    judgement: str = "ERROR"        # "OK", "NG", or "ERROR" when it couldn't be judged


@dataclass
class StripeResult:
    """Outcome of one stripe check. With several groups, the colour, count
    and seen fields sum them up; `groups` has each one."""
    ok: bool
    judgement: str                  # "OK", "NG", "ERROR"
    part_number: str = ""
    expected_colour: str = ""
    expected_count: int = 0
    count: int = 0                  # stripes found
    seen: str = ""                  # what the frame actually holds, e.g. "red x3"
    processing_time_ms: int = 0
    error: Optional[str] = None
    # Diagnostics for the settings page: where the stripes were, and the
    # frame that was judged.
    stripe_boxes: List[np.ndarray] = field(default_factory=list)
    found_box: Optional[Tuple[int, int, int, int]] = None    # round the stripes found
    frame: Optional[np.ndarray] = None
    groups: List[GroupResult] = field(default_factory=list)
    no_cable: bool = False          # an ERROR for want of a cable in the fixture


# ── Model storage ───────────────────────────────────────────────────────────

def _save_json(path, data):
    """Keep the previous recipe intact if a save is interrupted."""
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    out = tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False)
    try:
        with out:
            json.dump(data, out, indent=4)
            out.write("\n")
        os.replace(out.name, path)
    finally:
        if os.path.exists(out.name):
            os.remove(out.name)


def needs_reteach(model: dict) -> bool:
    """True for a model taught with the earlier stripe check."""
    return model.get("engine") != ENGINE


def groups_of(model: dict) -> List[dict]:
    """The stripe groups of a model, each a marker_engine recipe as saved."""
    if needs_reteach(model):
        return []
    return list(model.get("groups", []))


def describe(model: dict) -> str:
    """The stripes a model expects, e.g. "black: yellow × 3 + red × 2"."""
    if needs_reteach(model):
        return "re-teach needed"
    groups = groups_of(model)
    if not groups:
        return "?"
    bodies = {g.get("body_colour") for g in groups}
    stripes = " + ".join("%s × %s" % (g.get("stripe_colour", "?"), g.get("stripe_count", "?"))
                         for g in groups)
    return "%s: %s" % (bodies.pop(), stripes) if len(bodies) == 1 else stripes


class StripeCheck:
    """The stripe check on one camera: its taught parts and its colours.

    `source` names the camera in camera_cfg.ini, "cam1" or "cam2". Get one
    with for_camera().
    """

    def __init__(self, source: str):
        self.source = source
        self.name = "Camera " + source[-1]
        self.capture_name = source.upper()      # "CAM2", as captures names pictures
        self.models_dir = os.path.join(
            _MODELS_ROOT, _MODEL_FOLDERS.get(source, f"{source}_stripes"))
        # Colours as this camera sees them, learnt from each part taught
        # under the names the operator confirmed, and kept on this machine.
        # They replace the marker app's values, which a different camera and
        # light can put a name or more away, so a colour corrected once is
        # named rightly from then on.
        self.learnt_file = os.path.join(self.models_dir, "colours.json")
        self.presets = PresetStore(_PRESETS_FILE)
        for ref in _load_learnt(self.learnt_file):
            self.presets.put(ColourReference.from_dict(ref))

    def _learn_colours(self, recipes: List[dict]):
        """Keep the cable and stripe colours just taught as this camera's own."""
        learnt = {d["name"]: d for d in _load_learnt(self.learnt_file)}
        for recipe in recipes:
            # A cable and stripes under one name are two shades; neither is kept
            if recipe.get("body_colour") == recipe.get("stripe_colour"):
                continue
            for ref in (recipe.get("body_ref"), recipe.get("stripe_ref")):
                if ref and _fits(ref):
                    learnt[ref["name"]] = ref
                    self.presets.put(ColourReference.from_dict(ref))
        _save_json(self.learnt_file, {"colours": list(learnt.values())})

    def _model_path(self, part_number: str) -> str:
        # Older files replace punctuation with underscores. Keep using an
        # existing file only for its owner, including on case-insensitive
        # Windows. Escaped names cannot collide with these files or colours.json.
        safe = re.sub(r'[^A-Za-z0-9._-]', '_', part_number)
        legacy = os.path.join(self.models_dir, f"{safe}.json")
        escaped = os.path.join(self.models_dir, "@" + part_number.encode().hex() + ".json")
        if os.path.exists(escaped) or safe.casefold() == "colours":
            return escaped
        if not os.path.exists(legacy):
            return legacy if safe == part_number else escaped
        try:
            with open(legacy) as f:
                data = json.load(f)
            owner = data.get("part_number") if isinstance(data, dict) else None
            if (isinstance(owner, str) and owner != part_number
                    and re.sub(r'[^A-Za-z0-9._-]', '_', owner).casefold() == safe.casefold()):
                return escaped
        except (OSError, ValueError):
            # Keep a damaged file visible to the test console as an error.
            pass
        return legacy

    def load_model(self, part_number: str) -> Optional[dict]:
        path = self._model_path(part_number)
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r") as f:
                model = json.load(f)
        except (OSError, ValueError):
            return None
        if not isinstance(model, dict) or model.get("part_number") != part_number:
            return None
        if needs_reteach(model):
            return model
        if not isinstance(model.get("groups"), list):
            return None
        for group in model["groups"]:
            if not isinstance(group, dict):
                return None
            for key in ("body_colour", "stripe_colour"):
                if not isinstance(group.get(key), str):
                    return None
                group[key] = _MERGED.get(group[key], group[key])
            for key in ("body_ref", "stripe_ref"):
                ref = group.get(key)
                if not isinstance(ref, dict) or not isinstance(ref.get("name"), str):
                    return None
                ref["name"] = _MERGED.get(ref["name"], ref["name"])
        return model

    def has_model(self, part_number: str) -> bool:
        # A corrupt recipe still requires inspection. Otherwise the console
        # would skip this part's stripe check and allow the PLC to start.
        return os.path.isfile(self._model_path(part_number))

    def taught_parts(self) -> List[str]:
        """Part numbers with a stripe model, as stored in the files.

        Read from inside each file, because a file name has had characters
        that are not allowed in file names replaced.
        """
        if not os.path.isdir(self.models_dir):
            return []
        parts = []
        for name in sorted(os.listdir(self.models_dir)):
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.models_dir, name), "r") as f:
                    data = json.load(f)
            except (OSError, ValueError):
                continue
            pno = data.get("part_number") if isinstance(data, dict) else None
            if isinstance(pno, str) and pno:
                parts.append(pno)
        return parts

    def save_model(self, model: dict):
        _save_json(self._model_path(model["part_number"]), model)

    def delete_model(self, part_number: str):
        path = self._model_path(part_number)
        if os.path.exists(path):
            os.remove(path)

    # ── Camera ──────────────────────────────────────────────────────────────

    def camera_settings(self) -> Tuple[int, int, int]:
        """(index, width, height) of the camera; index -1 when none is chosen."""
        return load_camera_config(self.source)

    def capture_frame(self) -> Optional[np.ndarray]:
        index, width, height = self.camera_settings()
        if index < 0:
            return None
        return camera.grab(index, width, height)

    # ── Teaching and inspection, with this camera's colours ─────────────────

    def read_group(self, frame, roi, area=None, body=None, colour=None, count=None):
        try:
            return read_group(frame, roi, area, body, colour, count, presets=self.presets)
        except ValueError as e:
            _keep_failed_read(self.source, frame, roi, area, body, colour, count, e)
            raise

    def teach(self, part_number: str, frames, groups: List[dict]) -> dict:
        """Teach a good part's stripe groups (see teach()) and save them."""
        model = teach(part_number, frames, groups)
        self.save_model(model)
        self._learn_colours(model["groups"])
        return model

    def inspect(self, part_number: str, frame: Optional[np.ndarray] = None) -> "StripeResult":
        return inspect(self, part_number, frame)


_CHECKS = {}


def for_camera(source: str) -> StripeCheck:
    """The stripe check on camera `source`, "cam1" or "cam2"."""
    if source not in _CHECKS:
        _CHECKS[source] = StripeCheck(source)
    return _CHECKS[source]


def capture_frames(stream, n: int = TEACH_FRAMES) -> List[np.ndarray]:
    """`n` fresh frames one after another from an open camera stream."""
    frames, count = [], stream.frames_read()
    for _ in range(n):
        frame, count = stream.read_after(count, timeout=3.0, copy=False)
        if frame is None:
            break
        frames.append(frame)
    return frames


# ── Boxes ───────────────────────────────────────────────────────────────────
# The settings pages draw boxes as {"x", "y", "width", "height"}; the engine
# takes (x, y, w, h).

def _rect(box: dict) -> Tuple[int, int, int, int]:
    return int(box["x"]), int(box["y"]), int(box["width"]), int(box["height"])


def _box(rect) -> dict:
    x, y, w, h = (int(v) for v in rect)
    return {"x": x, "y": y, "width": w, "height": h}


def _contains(outer, inner) -> bool:
    ox, oy, ow, oh = outer
    ix, iy, iw, ih = inner
    return ox <= ix and oy <= iy and ix + iw <= ox + ow and iy + ih <= oy + oh


# The engine looks for a cable running across its box, give or take a few
# degrees. A cable ROI taller than it is wide holds an upright cable, so the
# frame is turned a quarter clockwise for it, and what is found turned back.

def _upright(recipe: Recipe) -> bool:
    return recipe.roi[3] > recipe.roi[2]


def _turn_rect(rect, frame_h: int):
    x, y, w, h = rect
    return frame_h - (y + h), x, h, w


def _orient(frame: np.ndarray, recipe: Recipe) -> Tuple[np.ndarray, Recipe]:
    """The frame and recipe turned so the cable runs across."""
    if not _upright(recipe):
        return frame, recipe
    fh = frame.shape[0]
    turned = recipe.copy()
    turned.roi = _turn_rect(recipe.roi, fh)
    turned.inspection_region = _turn_rect(recipe.inspection_region, fh)
    if recipe.image_size:
        turned.image_size = (recipe.image_size[1], recipe.image_size[0])
    # A view keeps an upright cable at its original resolution without a
    # full-frame rotation and allocation for each group on an i3.
    return np.rot90(frame, -1), turned


def _turn(frame: np.ndarray, recipe: Recipe) -> Tuple[np.ndarray, Recipe]:
    """The frame and recipe as the engine should see them: turned so the
    cable runs across, and cut down to the stretch round the stripes (see
    _local)."""
    frame, turned = _orient(frame, recipe)
    return frame, _local(turned, frame.shape[1], frame.shape[0])


def _edge_settings(recipe: Recipe, sh: int, height: int):
    """Use the same limits for tracing and judging the cable."""
    scale = recipe.detection["pixel_scale"]
    low, high = CABLE_IN_STRIPES_ROI
    reflection = max(REFLECTION_PX * scale, REFLECTION_IN_CABLE * (recipe.cable_width_px or 0))
    recipe.detection.update(
        min_cable_width_frac=min(low * sh, NARROWEST_CABLE_PX * scale) / height,
        max_cable_width_frac=min(0.95, high * sh / height),
        highlight_max_px=int(min(HIGHLIGHT_IN_STRIPES_ROI * sh, reflection)),
        one_edge_enough=True)


def _local(recipe: Recipe, frame_w: int, frame_h: int) -> Recipe:
    """A copy of a recipe whose cable runs across, with the engine's ROI cut
    to the stretch of the cable ROI round the stripes ROI (STRETCH_PX),
    widened to give BENCH_PX of bench either side, and the cable's
    width bounded by the stripes ROI (CABLE_IN_STRIPES_ROI,
    NARROWEST_CABLE_PX).

    The ROIs are in the recipe's image size; the frame's size, which the
    engine scales them to, is only used to keep the widened ROI inside it.
    """
    local = recipe.copy()
    iw, ih = recipe.image_size or (frame_w, frame_h)
    ax, ay, aw, ah = recipe.roi
    sx, sy, sw, sh = recipe.inspection_region
    scale = recipe.detection["pixel_scale"]
    reach = round(max(STRETCH_PX * scale, min(2 * sw, MAX_STRETCH_PX * scale)))
    x0, x1 = max(ax, sx - reach), min(ax + aw, sx + sw + reach)
    bench = max(round(BENCH_PX * scale), sh // 2)
    y0 = max(0, min(ay, sy - bench))
    y1 = min(ih, max(ay + ah, sy + sh + bench))
    local.roi = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))
    _edge_settings(local, sh, y1 - y0)
    # Ignore brightness changes along a glossy cable while still counting
    # distinct light or dark marks that run across it.
    local.detection["stripe_by_colour"] = (recipe.body_colour in _COLOURLESS
                                           and recipe.stripe_colour not in _COLOURLESS)
    path = local.detection.get("cable_path")
    if path:
        # The cable's angle and thickness where the stripes are, as taught
        # (see _cable_path)
        xs, _, angles, widths = (np.array(v, float) for v in zip(*path))
        xc = sx + sw / 2.0
        local.detection["angle_centre_deg"] = float(np.interp(xc, xs, angles))
        local.cable_width_px = float(np.interp(xc, xs, widths))
    if local.detection.get("angle_centre_deg") is not None:
        # The cable lies at much the same angle on every part (see
        # ANGLE_TOL_DEG)
        local.detection["max_angle_deg"] = ANGLE_TOL_DEG
    return local


def _cable_path(frame: np.ndarray, recipe: Recipe, width: float) -> list:
    """[x, centre y, angle, thickness] of the cable every PATH_STEP_PX along
    its cable ROI, where it can be measured, in a good part's turned frame.

    A cable needn't run straight or keep one thickness: past a sleeve it
    may run level and thinner. Stripes found anywhere along it are judged
    with the angle and thickness taught where they are (see _local).
    Places where the cable can't be measured, such as a black cable on a
    black background, are left out and take those of the nearest measured,
    and so are readings more than PATH_WIDTH_TOL off the taught thickness
    `width`: a sleeve over the cable, or edges taken from the bench.
    """
    ax, ay, aw, ah = (int(v) for v in recipe.roi)
    sx, sy, sw, sh = (int(v) for v in recipe.inspection_region)
    ih = frame.shape[0]
    scale = recipe.detection["pixel_scale"]
    bench = max(round(BENCH_PX * scale), sh // 2)
    y0, y1 = max(0, min(ay, sy - bench)), min(ih, max(ay + ah, sy + sh + bench))
    step = round(PATH_STEP_PX * scale)
    path = []
    for x in range(ax + step // 2, ax + aw, step):
        x0, x1 = max(ax, x - step), min(ax + aw, x + step)
        if x1 - x0 < step:
            continue
        r = recipe.copy()
        r.roi = (x0, y0, x1 - x0, y1 - y0)
        r.inspection_region = (x - 10, y0, 20, y1 - y0)
        r.cable_width_px = width
        _edge_settings(r, sh, y1 - y0)
        r.cable_width_px = None
        r.detection.update(angle_centre_deg=None, max_angle_deg=12.0, cable_band=None)
        try:
            m = detect(frame, r, outline_only=True)
        except SetupError:
            continue
        if m.presence != PRESENT or m.cable_polygon is None:
            continue
        pts = np.asarray(m.cable_polygon, float)
        top = pts[0, 1] + (pts[1, 1] - pts[0, 1]) * (x - pts[0, 0]) / (pts[1, 0] - pts[0, 0])
        bot = pts[3, 1] + (pts[2, 1] - pts[3, 1]) * (x - pts[3, 0]) / (pts[2, 0] - pts[3, 0])
        if abs((bot - top) - width) > PATH_WIDTH_TOL * width:
            continue
        path.append([int(x), round(float(top + bot) / 2, 1), round(float(m.angle_deg), 2),
                     round(float(bot - top), 1)])
    # Smooth the angle and ignore isolated centre readings on the edge
    # of a clamp or sleeve when following the wire through the fixture.
    angles = [p[2] for p in path]
    centres = [p[1] for p in path]
    for i, p in enumerate(path):
        p[2] = float(np.median(angles[max(0, i - 1):i + 2]))
        if 0 < i < len(path) - 1:
            p[1] = float(np.median(centres[i - 1:i + 2]))
    return path


def _turn_back(points: np.ndarray, recipe: Recipe, frame_h: int) -> np.ndarray:
    """Points found in the turned frame, in the frame as captured."""
    if not _upright(recipe):
        return points
    pts = np.asarray(points, np.float32)
    return np.stack([pts[:, 1], frame_h - pts[:, 0]], axis=1)


def _outlines(m, recipe: Recipe, frame_h: int) -> List[np.ndarray]:
    return [_turn_back(st.polygon, recipe, frame_h) for st in m.stripes]


def _seen(m) -> str:
    """What the engine found, e.g. "white x3" or "white x2, red x1"."""
    if m.presence != PRESENT:
        return "no cable" if m.presence == "ABSENT" else "cable unclear"
    if not m.stripes:
        return "none"
    names = Counter(st.colour_name or "?" for st in m.stripes)
    return ", ".join("%s x%d" % (name, n) for name, n in names.most_common())


# ── Teaching ────────────────────────────────────────────────────────────────

def _recipe(name: str, frame: np.ndarray, group: dict) -> Recipe:
    fh, fw = frame.shape[:2]
    # Scale physical distances on higher resolution cameras, while keeping
    # every original pixel. A tight ROI on a thin wire limits the smoothing.
    area, roi = _rect(group["area"]), _rect(group["roi"])
    across = roi[2] if area[3] > area[2] else roi[3]
    scale = max(1.0, min(max(fw, fh) / BASE_WIDTH, across / (3 * NARROWEST_CABLE_PX)))
    return Recipe(name, body_colour=group.get("body") or "black",
                  stripe_colour=group.get("colour") or "white",
                  stripe_count=int(group.get("count") or 1),
                  roi=area, inspection_region=roi,
                  image_size=(fw, fh),
                  detection={"min_cable_width_frac": MIN_CABLE_WIDTH, "pixel_scale": scale})


def _paint_height(frame: np.ndarray, turned: Recipe, m) -> Optional[float]:
    """How tall the coloured stripes found stand across the cable, or None
    when they have too little colour to tell. A reflection along the cable
    washes the paint out, so a gap as thick as one is bridged."""
    if m.body_lab is None or not m.stripes:
        return None
    _, sy, _, sh = turned.inspection_region
    y0, y1 = max(0, sy), min(frame.shape[0], sy + sh)
    bridge = max(3, int(HIGHLIGHT_IN_STRIPES_ROI * sh))
    heights = []
    for st in m.stripes:
        colour = float(np.hypot(*(st.lab[1:] - m.body_lab[1:])))
        if colour < 2 * STRIPE_CHROMA_MIN:
            continue                    # black, grey or white
        xc, yc = np.asarray(st.polygon).mean(axis=0)
        half = max(1, int(st.width_px / 4))
        x0, x1 = max(0, int(xc) - half), int(xc) + half + 1
        rows = np.median(bgr_to_lab(frame[y0:y1, x0:x1]), axis=1)
        painted = np.flatnonzero(((rows[:, 1:] - m.body_lab[1:])
                                  @ (st.lab[1:] - m.body_lab[1:])) > 0.4 * colour ** 2)
        for run in np.split(painted, np.flatnonzero(np.diff(painted) > bridge) + 1):
            if len(run) and run[0] - 2 <= yc - y0 <= run[-1] + 2:
                heights.append(run[-1] - run[0] + 1)
    return float(np.median(heights)) if heights else None


def _whole_cable(frame: np.ndarray, recipe: Recipe, turned_frame, turned: Recipe, m):
    """The reading `m`, or a new one if it took in only part of the cable.

    A thick reflection along a glossy cable can pass for one of its edges.
    The dark strip beside it then reads as a thinner cable, on which the gap
    between two stripes can count as a stripe. The paint shows the cable's
    thickness, which is kept in `recipe` when the cable is found to match.
    """
    height = _paint_height(turned_frame, turned, m) if m.presence == PRESENT else None
    if height is None or height < PAINT_OVER_CABLE * m.cable_width_px:
        return turned, m
    wider = recipe.copy()
    wider.cable_width_px = height
    turned = _turn(frame, wider)[1]
    whole = detect(turned_frame, turned)
    if (whole.presence != PRESENT or not whole.stripes
            or abs(whole.cable_width_px - height) > PATH_WIDTH_TOL * height):
        # Half a cable must not be taught as a whole one
        m.issues.append("only part of the cable's thickness found - check the reflection "
                        "along the cable, or draw the stripes ROI closer to it")
        return _turn(frame, recipe)[1], m
    recipe.cable_width_px = whole.cable_width_px
    return turned, whole


def _prepare_group(frame: np.ndarray, recipe: Recipe):
    """Measure the first teach frame, setting pitch and safe margins in place.

    Preview and Save use the same procedure. A mark cut by a boundary or a
    doubtful reading must be corrected by the operator. If we can already
    see the whole group, leave enough plain cable to measure the end bands.
    """
    turned_frame, turned = _turn(frame, recipe)
    m = detect(turned_frame, turned)
    if recipe.detection["pixel_scale"] > 1 and (m.presence != PRESENT or not m.stripes):
        # A loose box may be around a genuinely narrow wire even at 4K.
        recipe.detection["pixel_scale"] = 1.0
        turned_frame, turned = _turn(frame, recipe)
        m = detect(turned_frame, turned)
    turned, m = _whole_cable(frame, recipe, turned_frame, turned, m)
    if len(m.stripes) >= 2:
        gaps = np.diff(sorted(st.centre_px for st in m.stripes))
        pitch = round(float(gaps.min()), 1)
        recipe.geometry["expected_spacing_px"] = pitch
        # Only a remote mark can change the grouping once pitch is known.
        if gaps.max() > 2.5 * pitch:
            turned.geometry["expected_spacing_px"] = pitch
            m = detect(turned_frame, turned)
    if not m.reliable or not m.stripes:
        return m

    room, need = _stripe_margin(m, turned)
    if room >= need:
        return m
    # Extend along the cable only and never outside the chosen cable ROI.
    # Use image coordinates here so upright cables are handled as well.
    a = 1 if _upright(recipe) else 0
    box = list(recipe.inspection_region)
    start, end = box[a], box[a] + box[a + 2]
    # Snap the allowance to the same grid as the live search so one pixel
    # of colour fringing does not shift the crop between Preview and Save.
    pad = _LOCATE_SCALE * int(np.ceil(need / _LOCATE_SCALE))
    box[a] = max(recipe.roi[a], start - pad)
    box[a + 2] = min(recipe.roi[a] + recipe.roi[a + 2], end + pad) - box[a]
    recipe.inspection_region = tuple(box)
    turned_frame, turned = _turn(frame, recipe)
    widened = detect(turned_frame, turned)
    if not widened.reliable or len(widened.stripes) != len(m.stripes):
        raise ValueError("Leave plain cable on both sides of this stripe group. "
                         "Check that the box contains only this group.")
    room, need = _stripe_margin(widened, turned)
    if room < need:
        raise ValueError("The cable ROI is too tight. Leave at least %d px of plain "
                         "cable either side of the stripes." % int(np.ceil(need)))
    return widened


def _check_boxes(box: Optional[dict], area: Optional[dict]):
    if area is None:
        raise ValueError("Draw the cable ROI.")
    if box is None:
        raise ValueError("Draw the stripes ROI.")
    if max(area["width"], area["height"]) < MIN_CABLE_BOX[0] or \
            min(area["width"], area["height"]) < MIN_CABLE_BOX[1]:
        raise ValueError("The cable ROI is too small.")
    if box["width"] < MIN_STRIPE_BOX or box["height"] < MIN_STRIPE_BOX:
        raise ValueError("The stripes ROI is too small. Draw it round the whole stripe group.")
    if not _contains(_rect(area), _rect(box)):
        raise ValueError("The stripes ROI must lie inside the cable ROI.")


def _keep_failed_read(source, frame, roi, area, body, colour, count, error) -> None:
    """Save a picture a group couldn't be read from, with its ROIs and the
    reason, over the last one (see FAILED_READ_DIR). Never raises: it is
    only kept to be looked into."""
    try:
        os.makedirs(FAILED_READ_DIR, exist_ok=True)
        cv2.imwrite(os.path.join(FAILED_READ_DIR, "frame.png"), frame)
        with open(os.path.join(FAILED_READ_DIR, "read.json"), "w", encoding="utf-8") as f:
            json.dump({"time": datetime.now().isoformat(timespec="seconds"),
                       "camera": source, "frame_size": [frame.shape[1], frame.shape[0]],
                       "cable_roi": area, "stripes_roi": roi, "body": body,
                       "colour": colour, "count": count, "error": str(error)},
                      f, indent=2, default=str)
    except Exception as e:
        print(f"[STRIPES] could not keep the failed read: {e}")


def read_group(frame: np.ndarray, roi: dict, area: Optional[dict] = None,
               body: Optional[str] = None, colour: Optional[str] = None,
               count: Optional[int] = None,
               presets: Optional[PresetStore] = None) -> Tuple[dict, List[np.ndarray]]:
    """What the engine sees of one group on a good part, without saving it.

    `roi` is the stripes ROI and `area` the cable ROI round it. Returns what
    was read, with "body", the nearer of CABLE_COLOURS, and "colour", the
    nearest of the engine's colours to most stripes, unless given, "count",
    "stripe_width", "span" and the adjusted "roi". Also returns each stripe's
    outline in frame coordinates. "seen_body" and "seen_colour" are always
    the colours read. With `count`, that many stripes must be found. Raises
    ValueError when the group can't be taught from this picture.
    """
    presets = presets or _SHIPPED
    _check_boxes(roi, area)
    recipe = _recipe("read", frame, {"roi": roi, "area": area, "body": body, "colour": colour})
    try:
        m = _prepare_group(frame, recipe)
        if colour is None and m.presence == PRESENT and m.stripes and m.body_lab is not None:
            # Coloured stripes are told from the cable by colour once theirs
            # is known. Read them that way here too, as Save will.
            seen = Counter(_stripe_name(st.lab, m.body_lab, presets)
                           for st in m.stripes).most_common(1)[0][0]
            if seen not in _COLOURLESS:
                recipe = _recipe("read", frame, {"roi": roi, "area": area, "body": body,
                                                 "colour": seen})
                m = _prepare_group(frame, recipe)
    except SetupError as e:
        raise ValueError(str(e).capitalize() + ".")
    if m.presence != PRESENT:
        raise ValueError("No cable found in the cable ROI. Draw it along the cable, "
                         "with some of the bench above and below it.")
    if m.issues:
        raise ValueError(m.issues[0][0].upper() + m.issues[0][1:] + ".")
    if not m.stripes:
        raise ValueError("No stripes found in the stripes ROI. Draw it round the "
                         "stripes, with a little cable either side.")
    if count is not None and len(m.stripes) != count:
        raise ValueError("%d stripes found, but %d are expected. Check the ROIs and the "
                         "lighting; stripes that touch can't be told apart."
                         % (len(m.stripes), count))
    # The nearest name, even one the shade is outside of: the operator
    # confirms it, and the check is taught the shade the part shows
    names = Counter(_stripe_name(st.lab, m.body_lab, presets) for st in m.stripes)
    seen_body = min(CABLE_COLOURS, key=lambda name: presets.get(name).distance(m.body_lab))
    seen_colour = names.most_common(1)[0][0]
    found = {
        "roi": _box(recipe.inspection_region),
        "body": body or seen_body,
        "colour": colour or seen_colour,
        "seen_body": seen_body,
        "seen_colour": seen_colour,
        "count": len(m.stripes),
        "stripe_width": float(np.median([st.width_px for st in m.stripes])),
        "span": float(m.stripes[-1].end - m.stripes[0].start),
    }
    return found, _outlines(m, recipe, frame.shape[0])


def _stripe_margin(m, turned: Recipe):
    """Plain cable available on the tighter side, and one stripe's width."""
    sx, _, sw, _ = turned.inspection_region
    xs = np.concatenate([np.asarray(st.polygon)[:, 0] for st in m.stripes])
    room = min(xs.min() - sx, sx + sw - xs.max())
    return room, max(st.width_px for st in m.stripes)


def teach(part_number: str, frames, groups: List[dict]) -> dict:
    """Teach each stripe group of a good part. StripeCheck.teach() saves it.

    `frames` is one picture of the good part, or several taken one after
    another (see capture_frames); the ROIs are drawn on the first. Each is
    an auto sample, as in the marker app, so the taught tolerances cover the
    noise between frames. `groups` lists one dict per group: "area", its
    cable ROI, "roi", its stripes ROI, and "body", "colour" and "count", as
    read_group() gives or the operator corrected them. Raises ValueError,
    naming the group, if one can't be taught.
    """
    if not groups:
        raise ValueError("Add at least one stripe group.")
    frames = [frames] if isinstance(frames, np.ndarray) else list(frames)
    if not frames:
        raise ValueError("No picture of the good part.")
    fh, fw = frames[0].shape[:2]
    frames = [f for f in frames if f.shape[:2] == (fh, fw)]
    recipes = []
    for n, group in enumerate(groups, start=1):
        try:
            _check_boxes(group.get("roi"), group.get("area"))
            if not group.get("body") or not group.get("colour") or not group.get("count"):
                raise ValueError("Choose the cable colour, stripe colour and count.")
            recipe = _recipe(f"{part_number} G{n}", frames[0], group)
            first = _prepare_group(frames[0], recipe)
            session = TeachSession()
            ok, msg = session.add_measurement(first, recipe)
            first_error = None if ok else msg.replace("auto sample rejected: ", "")
            for frame in frames[1:]:
                turned_frame, turned = _turn(frame, recipe)
                ok, msg = session.add_auto(turned_frame, turned)
                if not ok and first_error is None:
                    first_error = msg.replace("auto sample rejected: ", "")
            if not session.cable_widths:
                raise ValueError(first_error.capitalize() + ".")
            turned = _turn(frames[0], recipe)[1]
            session.build(turned)
        except (ValueError, SetupError) as e:
            raise ValueError(f"Group {n}: {e}")
        # Taught on the turned frame and the stretch round the stripes; the
        # ROIs are kept as drawn, and the stretch worked out again each time
        turned.roi, turned.inspection_region = recipe.roi, recipe.inspection_region
        turned.image_size = recipe.image_size
        turned.detection = dict(recipe.detection)
        turned.detection["angle_centre_deg"] = float(np.median(session.angles))
        # The cable along its whole ROI, for stripes found anywhere on it
        if len(groups) == 1 and not turned.stripe_ref["achromatic"]:
            path_frame, path_recipe = _orient(frames[0], recipe)
            turned.detection["cable_path"] = _cable_path(path_frame, path_recipe,
                                                         turned.cable_width_px)
        recipes.append(turned.to_dict())
    model = {
        "part_number": part_number,
        "engine": ENGINE,
        "created": datetime.now().isoformat(timespec="seconds"),
        "frame_size": [fw, fh],
        "groups": recipes,
    }
    return model


# ── Inspection ──────────────────────────────────────────────────────────────

# Colour names with no hue
_COLOURLESS = ("black", "grey", "white")

# The colour search for a one-group part's stripes is done at 1/this size
_LOCATE_SCALE = 4


def _stripe_coloured(bgr: np.ndarray, recipe: Recipe, ref: ColourReference) -> np.ndarray:
    """Which pixels of `bgr` are near the taught stripe colour `ref`."""
    lab = bgr_to_lab(bgr)
    c = chroma(lab)
    # Most of the frame is neutral fixture or cable. Only pixels that can
    # be chromatic need the expensive colour difference calculation.
    coloured = c >= 0.6 * ACHROMATIC_CHROMA
    near = np.zeros(c.shape, bool)
    near[coloured] = delta_e_2000(lab[coloured], ref.lab) < 1.5 * ref.tol
    band = _ANY_SHADE.get(recipe.stripe_colour)
    if band is not None:
        # Any shade of the colour passes (see _AnyShade), so any is looked for
        dh = np.abs(hue_deg(lab) - band["hue"])
        near |= ((np.minimum(dh, 360.0 - dh) <= band["hue_tol"])
                 & (c >= band["min_chroma"]) & (lab[..., 0] >= band["min_l"]))
    return near


def _band_from_stripes(frame: np.ndarray, place: Recipe, presets: PresetStore):
    """[centre y, thickness] of the cable in `place`'s ROI, taken from its
    stripes, or None.

    Where a black cable lies on a black background its edges don't show,
    but its coloured stripes do, and they go right round it: the rows they
    cover are the cable. Its thickness is the taught one, the stripes'
    centre where they are, carried along the taught angle to the middle of
    the ROI, where the engine takes it (see its cable_band).
    """
    ref = place.stripe_reference(presets)
    angle = place.detection.get("angle_centre_deg")
    if ref is None or ref.achromatic or angle is None or not place.cable_width_px:
        return None
    sx, sy, sw, sh = (int(v) for v in place.inspection_region)
    y0 = max(0, sy - sh // 2)
    near = _stripe_coloured(frame[y0:sy + sh + sh // 2, sx:sx + sw], place, ref)
    rows = near.sum(axis=1)
    if rows.max() < 3:
        return None
    covered = np.flatnonzero(rows >= 0.3 * rows.max())
    extent = covered[-1] - covered[0] + 1
    if abs(extent - place.cable_width_px) > place.detection["width_tolerance"] * place.cable_width_px + 0.5:
        return None
    cy = y0 + (covered[0] + covered[-1]) / 2.0
    rx, ry, rw, _ = place.roi
    # The cable rises to the right at a positive angle (y runs down)
    cy -= np.tan(np.radians(angle)) * ((rx + rw / 2.0) - (sx + sw / 2.0))
    return [float(cy - ry), float(place.cable_width_px)]


def _agrees(m, place: Recipe, band) -> bool:
    """True if the cable the engine found in `place` runs where `band`,
    taken from its stripes, says. Keep its independently measured width
    even if that width is wrong for the part."""
    if m.cable_polygon is None:
        return False
    rx, ry, rw, _ = place.roi
    xm = rx + rw / 2.0
    pts = np.asarray(m.cable_polygon, float)
    top = pts[0, 1] + (pts[1, 1] - pts[0, 1]) * (xm - pts[0, 0]) / (pts[1, 0] - pts[0, 0])
    bot = pts[3, 1] + (pts[2, 1] - pts[3, 1]) * (xm - pts[3, 0]) / (pts[2, 0] - pts[3, 0])
    centre, thickness = band
    return abs((top + bot) / 2.0 - ry - centre) <= 0.3 * thickness


def _located(frame: np.ndarray, recipe: Recipe, presets: PresetStore) -> Optional[Recipe]:
    """The recipe, turned so its cable runs across, with the stripes ROI
    moved to where the taught stripe colour shows most along the cable ROI;
    None when the colour can't be looked for or isn't there.

    A part with one group is marked in a different place on each cable, so
    its stripes have to be found along the cable ROI before the engine is
    given the stretch round them. Looking for their colour is quick; a
    black, grey or white stripe can't be told from the cable or a reflection
    by colour alone, and isn't looked for.
    """
    ref = recipe.stripe_reference(presets)
    if ref is None or ref.achromatic:
        return None
    ax, ay, aw, ah = (int(v) for v in recipe.roi)
    sx, sy, sw, sh = (int(v) for v in recipe.inspection_region)
    crop = frame[ay:ay + ah, ax:ax + aw]
    if crop.shape[0] < 4 or crop.shape[1] < 4:
        return None
    # At a quarter of the size, which is plenty to find a group of stripes
    # and keeps the search to a few milliseconds a frame
    k = _LOCATE_SCALE
    small = cv2.resize(crop, (max(1, crop.shape[1] // k), max(1, crop.shape[0] // k)),
                       interpolation=cv2.INTER_AREA)
    path = recipe.detection.get("cable_path")
    if path:
        # A clamp, label or second wire can have more of the taught colour
        # than the stripes. Follow the measured cable, leaving room for
        # normal variation in fixture position. Work at preview resolution
        # and only convert the pixels in this strip to Lab.
        px, py, _, widths = np.asarray(path, float).T
        xs = ax + (np.arange(small.shape[1]) + 0.5) * aw / small.shape[1]
        ys = ay + (np.arange(small.shape[0]) + 0.5) * ah / small.shape[0]
        centre = np.interp(xs, px, py)
        margin = np.maximum(1.25 * np.interp(xs, px, widths), sh / 2)
        corridor = np.abs(ys[:, None] - centre) <= margin
        if not corridor.any():
            return None
        near = np.zeros(corridor.shape, bool)
        near[corridor] = _stripe_coloured(small[corridor], recipe, ref)
    else:
        near = _stripe_coloured(small, recipe, ref)
    # Scored over windows as wide as the stripes ROI and as high as the
    # cable: a group of stripes fills one, a patch of a like colour on the
    # bench beside them doesn't, nor pulls the stripes ROI off them
    span = max(2, sw // k)
    tall = max(2, int(round((recipe.cable_width_px or sh) / k)))
    score = cv2.boxFilter(near.astype(np.float32), -1, (span, tall), normalize=False,
                          borderType=cv2.BORDER_CONSTANT)
    by, bx = np.unravel_index(int(np.argmax(score)), score.shape)
    # A group of stripes stands well out from what little of the colour is
    # scattered along the rest of the cable ROI
    if score[by, bx] < max(4.0, 3.0 * float(np.median(score.max(axis=0))) + 1.0):
        return None
    first = max(0, by - tall // 2)
    on = near[first:first + tall]
    cols = on.sum(axis=0).astype(np.float32)
    # Centred on the columns round the best where the colour is strong
    lo, hi = max(0, bx - span), min(len(cols), bx + span + 1)
    strong = lo + np.flatnonzero(cols[lo:hi] >= 0.3 * cols[lo:hi].max())
    ys, _ = np.nonzero(on[:, strong.min():strong.max() + 1])
    cx = ax + k * (strong.min() + strong.max() + 1) / 2.0
    cy = ay + k * (first + float(np.median(ys)) + 0.5)
    # On a multiple of 4 px, so a still cable is judged in the same place on
    # every frame, as the inspection cycle's steadiness check expects
    nx = int(np.clip(4 * round((cx - sw / 2.0) / 4), ax, ax + aw - sw))
    ny = int(np.clip(4 * round((cy - sh / 2.0) / 4), ay, ay + ah - sh))
    place = recipe.copy()
    place.inspection_region = (nx, ny, sw, sh)
    if abs(nx - sx) > sw / 4 or abs(ny - sy) > sh / 4:
        # The bench round the stripes here isn't the bench they were taught
        # on, so its brightness says nothing about the lighting
        place.lighting_ref_l = None
    return place


def _places(frame: np.ndarray, recipe: Recipe, presets: PresetStore, roam: bool,
            held: Optional[dict] = None):
    """Where to judge a group, turned so its cable runs across, in order of
    trying: (recipe, whether to cut it to the stretch round its stripes).

    A group judged in its own stripes ROI is judged there. A group looked
    for along the whole cable ROI (`roam`) is judged where its colour shows
    (see _located), or, with no sign of the colour, where it was taught: a
    part without the stripes is then judged NG there. One reading a frame,
    as the inspection cycle on the line PC has time for.

    A black, grey or white stripe can't be looked for by its colour, so its
    group is judged where it was taught and, failing that, along the whole
    cable ROI as before stretches were used.

    `held`, kept by the caller from frame to frame, holds the stripes where
    they were last found until they move a quarter of the stripes ROI: with
    noise the colour search can flip between two places a few pixels apart,
    and the stripes would then seem to move between frames that the
    inspection cycle needs to be still.
    """
    if not roam:
        return [(recipe, True)]
    ref = recipe.stripe_reference(presets)
    if ref is not None and not ref.achromatic:
        located = _located(frame, recipe, presets)
        if located is not None and held is not None:
            last = held.get("place")
            if last is not None and _near(last.inspection_region, located.inspection_region):
                located = last
            held["place"] = located
        return [(located if located is not None else recipe, True)]
    whole = recipe.copy()
    whole.inspection_region = whole.roi
    return [(recipe, True), (whole, False)]


def _near(a, b) -> bool:
    """True if stripes ROI b is within a quarter of its size of a."""
    return abs(a[0] - b[0]) <= a[2] / 4 and abs(a[1] - b[1]) <= a[3] / 4


def _fixture_only(m, recipe: Recipe, presets: PresetStore) -> bool:
    """Can a moderate change in fixture brightness be checked against the part?

    Reflections off the metal jaws can change the background much more than
    the cable. Require measured edges, a stable neutral body and every painted
    band within the original taught limits. Never relax colour tolerances or
    compensate a clipped, blurred or otherwise doubtful image.
    """
    if (recipe.lighting_ref_l is None or m.background_l is None or not m.reliable
            or not recipe.is_calibrated or recipe.detection.get("cable_band")
            or not m.stripes or len(m.stripes) != recipe.stripe_count):
        return False
    limit = recipe.detection["lighting_tol_l"]
    if not limit < abs(m.background_l - recipe.lighting_ref_l) <= 2 * limit:
        return False
    body = recipe.body_reference(presets)
    paint = recipe.stripe_reference(presets)
    if (body is None or not body.achromatic or paint is None or paint.achromatic
            or m.body_lab is None or not body.matches(m.body_lab)
            or float(delta_e_2000(m.body_lab, body.lab)) > body.tol):
        return False
    pitch = recipe.geometry.get("expected_spacing_px")
    if pitch and any(abs(gap - pitch) > 0.2 * pitch
                     for gap in np.diff([s.centre_px for s in m.stripes])):
        return False
    return all(not s.saturated and paint.matches(s.lab) for s in m.stripes)


def _judge(frame: np.ndarray, recipe: Recipe, presets: PresetStore, roam: bool = False,
           held: Optional[dict] = None):
    """The engine's measurement and verdict for one group in one frame.

    With `roam`, the group's stripes are looked for along its whole cable
    ROI (see _places): the first place they pass is taken, and if they pass
    nowhere, the verdict of the first place tried. `held` is as in _places.
    There, if the engine finds no cable, or one away from where the
    stripes' colour shows it is, the cable is taken from the stripes (see
    _band_from_stripes, and the engine's cable_band).
    """
    turned_frame, turned = _orient(frame, recipe)
    first = None
    for place, cut in _places(turned_frame, turned, presets, roam, held):
        if cut:
            place = _local(place, turned_frame.shape[1], turned_frame.shape[0])
        m = detect(turned_frame, place)
        band = _band_from_stripes(turned_frame, place, presets) if roam else None
        if band is not None and (m.presence != PRESENT or not _agrees(m, place, band)):
            # A black cable on a black background, its edges not found, or
            # edges found on the bench: the cable is where its stripes are
            place = place.copy()
            place.detection["cable_band"] = band
            m = detect(turned_frame, place)
        if _fixture_only(m, place, presets):
            place = place.copy()
            place.lighting_ref_l = None
        shades = _stripe_shades(place, presets)
        if shades is not None:
            place = place.copy()
            place.stripe_reference = lambda _presets: shades
        verdict = evaluate(m, place, presets)
        if verdict.status == PASS:
            return m, verdict
        if first is None:
            first = (m, verdict)
    return first


# ── Terminal log ────────────────────────────────────────────────────────────
# What the engine saw, printed as it judges, so a result on the line can be
# followed frame by frame.

def _log_frame(part_number: str, n: int, seq, m, verdict):
    # With each stripe's Lab, to tell which colour it lay nearest
    stripes = ", ".join("%s %.0fpx Lab(%s)" % (st.colour_name or "?", st.width_px,
                                               ",".join("%.0f" % v for v in st.lab))
                        for st in m.stripes) or "none"
    print(f"[STRIPES] {part_number} G{n} frame {seq}: {verdict.status} | "
          f"cable {m.presence} {m.cable_width_px:.1f}px at {m.angle_deg:.1f}deg | "
          f"stripes {len(m.stripes)}: {stripes}"
          + (f" | {'; '.join(verdict.reasons)}" if verdict.status != PASS else ""))


def _log_group(part_number: str, n: int, result: "GroupResult", extra: str = ""):
    print(f"[STRIPES] {part_number} G{n} result: {result.status} - expected "
          f"{result.colour} x{result.expected}, found {result.seen}{extra}")
    for reason in result.reasons:
        print(f"[STRIPES]     {reason}")


def _picture_fault(verdict) -> bool:
    """True when a frame couldn't be judged for the picture itself: blur,
    glare, something over the cable, the lighting, a cable not clearly there.

    The engine gives those before it compares anything, so they have no
    checks; a colour it doubts is INDETERMINATE after the checks.
    """
    return verdict.status == INDETERMINATE and not verdict.checks


def _judgement(status: str, verdicts) -> str:
    """OK, NG or ERROR for one group from the engine's status and the
    verdicts of the frames it was judged on.

    A part that doesn't match is NG: a wrong colour, count or spacing, a
    stripe colour in doubt, or frames that disagree on the part. ERROR is
    for what is outside the part: no cable in the fixture, a picture that
    can't be judged, a camera that stalls or a cable that won't keep still.
    """
    if status == PASS:
        return "OK"
    if status == FAIL:
        return "NG"
    if status == INDETERMINATE and verdicts and not any(
            _picture_fault(v) or v.status == NO_CABLE for v in verdicts):
        return "NG"
    return "ERROR"


def _group_result(recipe: Recipe, m, verdict, frame_h: int, verdicts=None) -> GroupResult:
    """`verdicts` are those of the frames judged, by default `verdict` alone."""
    result = GroupResult(ok=verdict.status == PASS, colour=recipe.stripe_colour,
                         expected=recipe.stripe_count, region=tuple(recipe.roi),
                         status=verdict.status, reasons=list(verdict.reasons),
                         judgement=_judgement(verdict.status,
                                              [verdict] if verdicts is None else verdicts))
    if m is not None:
        result.count = len(m.stripes)
        result.seen = _seen(m)
        result.stripe_boxes = _outlines(m, recipe, frame_h)
    else:
        result.seen = "not judged"
    return result


def _inspect_still(part_number: str, frame: np.ndarray, groups: List[Recipe],
                   presets: PresetStore) -> List[GroupResult]:
    """Judge each group on one still picture."""
    results = []
    # One group is looked for along its whole cable ROI (see the module docstring)
    roam = len(groups) == 1
    for n, recipe in enumerate(groups, start=1):
        try:
            m, verdict = _judge(frame, recipe, presets, roam)
        except SetupError as e:
            results.append(GroupResult(ok=False, colour=recipe.stripe_colour,
                                       expected=recipe.stripe_count,
                                       region=tuple(recipe.roi), seen="not judged",
                                       status="ERROR", reasons=[str(e)]))
        else:
            _log_frame(part_number, n, "still", m, verdict)
            results.append(_group_result(recipe, m, verdict, frame.shape[0]))
        _log_group(part_number, n, results[-1])
    return results


def _inspect_live(check: StripeCheck, part_number: str, stream, groups: List[Recipe],
                  frame_size):
    """Judge all groups on a shared window of fresh, steady frames.

    If any group moves, discard the partial window for every group. Retry
    disagreement as a whole so a result and its picture always describe
    the same cable at the same instant.
    """
    scale = time_scale(frame_size)
    required = max(r.cycle["frames_required"] for r in groups)
    timeout = max(r.cycle["cycle_timeout_s"] for r in groups) * scale
    cycles = []
    for recipe in groups:
        cycle = InspectionCycle(recipe.cycle)
        cycle.configure({"frames_required": required, "cycle_timeout_s": timeout})
        cycle.set_recipe(recipe.name, recipe.version)
        cycles.append(cycle)

    held = [{} for _ in groups]
    # The preview may still contain a frame from before START.
    last = stream.frames_read()
    frame, count = stream.read_after(last, timeout=5.0, copy=False)
    started = time.monotonic()
    deadline = started + LIVE_TIMEOUT_S * scale
    for cycle in cycles:
        cycle.trigger(started, last)
    fed = deque(maxlen=required)
    mixed = None
    while frame is not None:
        if (frame.shape[1], frame.shape[0]) != tuple(frame_size):
            return None, (f"{check.name} gives {frame.shape[1]}x{frame.shape[0]} frames, "
                          f"but this part was taught at {frame_size[0]}x{frame_size[1]}. "
                          f"Re-teach it.")
        now = time.monotonic()
        readings = []
        for i, recipe in enumerate(groups):
            try:
                m, verdict = _judge(frame, recipe, check.presets, len(groups) == 1, held[i])
            except SetupError as e:
                return None, f"{check.name} group {i + 1}: {e}"
            _log_frame(part_number, i + 1, count, m, verdict)
            readings.append(FrameResult(count, now, m, verdict, frame))

        if len(cycles) > 1 and any(c.breaks_stability(f) for c, f in zip(cycles, readings)):
            for cycle in cycles:
                cycle.restart_window()
        fed.append([f.verdict for f in readings])
        results = [c.on_frame(f, now) for c, f in zip(cycles, readings)]
        if results[0] is not None:
            steady = results[0].frames_used >= required
            if not steady and mixed is not None:
                results, fed = mixed
                break
            if not steady or now >= deadline or all(len(set(r.frame_statuses)) == 1
                                                    for r in results):
                break
            mixed = results, fed
            print(f"[STRIPES] {part_number}: frames disagree, taking a fresh set")
            fed = deque(maxlen=required)
            for cycle in cycles:
                cycle.trigger(now, count)
        elif mixed is not None and now >= deadline:
            results, fed = mixed
            break
        frame, count = stream.read_after(count, timeout=2.0, copy=False)
    else:
        return None, f"{check.name} stopped giving frames"

    shown = results[0].frame
    shown_frame = shown.image if shown is not None else frame
    groups_found = []
    for i, (recipe, res) in enumerate(zip(groups, results)):
        m = res.frame.measurement if res.frame is not None else None
        verdicts = [v[i] for v in fed] if res.frames_used >= required else []
        result = _group_result(recipe, m, res.verdict, shown_frame.shape[0], verdicts)
        groups_found.append(result)
        _log_group(part_number, i + 1, result,
                   f" ({res.frames_used} frames: {', '.join(res.frame_statuses) or 'none'})")
    return groups_found, shown_frame


def _inspection_recipe(group: dict, frame_size) -> Recipe:
    """Check the taught values before the engine can substitute defaults."""
    r = Recipe.from_dict(group)
    if (type(group.get("stripe_count")) is not int or r.stripe_count < 1
            or not r.has_regions or not r.is_calibrated or r.image_size != tuple(frame_size)
            or not _contains((0, 0, *frame_size), r.roi)
            or not _contains(r.roi, r.inspection_region)
            or not r.cable_width_px or not 0 < r.cable_width_px <= max(frame_size)
            or type(r.cycle["frames_required"]) is not int or r.cycle["frames_required"] < 1):
        raise ValueError("incomplete stripe group")
    for name, data in ((r.body_colour, r.body_ref), (r.stripe_colour, r.stripe_ref)):
        ref = ColourReference.from_dict(data)
        if (ref.name != name or ref.lab.shape != (3,) or not np.isfinite(ref.lab).all()
                or not all(0 < v < float("inf") for v in (ref.tol, ref.tol_l, ref.max_chroma))):
            raise ValueError("invalid taught colour")
    path = r.detection.get("cable_path")
    if path:
        points = np.asarray(path, float)
        if points.ndim != 2 or points.shape[1] != 4 or not np.isfinite(points).all():
            raise ValueError("invalid cable path")
    return r


def inspect(check: StripeCheck, part_number: str,
            frame: Optional[np.ndarray] = None) -> StripeResult:
    """Check one part's stripes: every taught group must pass.

    By default judges the check's camera with the engine's inspection cycle (see
    _inspect_live). Pass `frame` to judge a still image instead.
    """
    start = time.time()

    def _error(msg: str) -> StripeResult:
        print(f"[STRIPES] {part_number}: ERROR - {msg}")
        return StripeResult(
            ok=False, judgement="ERROR", part_number=part_number, error=msg,
            processing_time_ms=int((time.time() - start) * 1000),
        )

    model = check.load_model(part_number)
    if model is None:
        if check.has_model(part_number):
            return _error(f"Cannot read stripe model for '{part_number}'. Check or re-teach it.")
        return _error(f"No stripe model for '{part_number}'")
    if needs_reteach(model):
        return _error(f"'{part_number}' was taught with the earlier stripe check. "
                      f"Re-teach it.")
    try:
        fw, fh = model["frame_size"]
        if not all(type(v) is int and v > 0 for v in (fw, fh)):
            raise ValueError("invalid frame size")
        groups = [_inspection_recipe(g, (fw, fh)) for g in groups_of(model)]
    except (AttributeError, TypeError, ValueError, KeyError, IndexError, OverflowError):
        return _error(f"Invalid stripe model for '{part_number}'. Re-teach it.")
    if not groups:
        return _error(f"The stripe model for '{part_number}' has no stripe groups")

    live = frame is None
    if not live:
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            return _error("The stripe check needs an 8-bit colour picture.")
        if (frame.shape[1], frame.shape[0]) != (fw, fh):
            return _error(f"This picture is {frame.shape[1]}x{frame.shape[0]}, "
                          f"but this part was taught at {fw}x{fh}.")
        results = _inspect_still(part_number, frame, groups, check.presets)
    else:
        index, width, height = check.camera_settings()
        stream = camera.acquire(index, width, height) if index >= 0 else None
        if stream is None:
            return _error(f"{check.name} not available")
        try:
            results, frame = _inspect_live(check, part_number, stream, groups,
                                           model["frame_size"])
        finally:
            stream.release()
        if results is None:
            return _error(frame)

    ok = all(r.ok for r in results)
    several = len(results) > 1

    # A wrong part is NG; a group that couldn't be judged makes it an ERROR
    # unless another group is wrong. With no cable there is no part to judge.
    no_cable = any(r.status == NO_CABLE for r in results)
    if ok:
        judgement = "OK"
    elif not no_cable and any(r.judgement == "NG" for r in results):
        judgement = "NG"
    else:
        judgement = "ERROR"
    failed = [("Group %d: " % n if several else "")
              + f"Expected {r.colour} x{r.expected}, found {r.seen}"
              + (f" ({r.reasons[0]})" if r.reasons else "")
              for n, r in enumerate(results, start=1) if not r.ok]
    print(f"[STRIPES] {part_number}: {judgement} "
          f"({int((time.time() - start) * 1000)} ms)")
    if judgement == "ERROR" and live:
        # Kept as captured, so the frame can be judged again off the line
        saved = captures.save_raw(frame, check.capture_name, part_number)
        if saved:
            print(f"[STRIPES] {part_number}: frame saved to {saved}")
    boxes = [b for r in results for b in r.stripe_boxes]
    found_box = (cv2.boundingRect(np.vstack(boxes).astype(np.int32)) if boxes else None)
    return StripeResult(
        ok=ok, judgement=judgement, part_number=part_number,
        expected_colour=results[0].colour if not several else describe(model),
        expected_count=sum(r.expected for r in results),
        count=sum(r.count for r in results),
        seen=" + ".join(r.seen for r in results),
        processing_time_ms=int((time.time() - start) * 1000),
        error=None if ok else "No cable in the fixture" if no_cable else "; ".join(failed),
        stripe_boxes=boxes, found_box=found_box, frame=frame, groups=results,
        no_cable=no_cable,
    )
