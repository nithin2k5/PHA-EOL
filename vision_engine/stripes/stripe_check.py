"""
vision_engine/stripes/stripe_check.py
=====================================
Checks the painted stripes on a cable, with either camera. Each camera has
its own taught parts and its own learnt colours (see StripeCheck).

Each part number has one or more groups of painted bands round its cable,
for example three yellow stripes near one end and two red ones near the
other. A check passes when every group is found: the cable's colour, the
expected number of stripes, and each stripe in the expected colour.

The stripes are found and judged in bands.py, starting from their paint, so
neither the cable's edges nor its ends have to show. This module keeps each
part's groups, teaches them, and turns what bands finds in several frames
into the OK / NG / ERROR the test console shows.

  - Teach: on a good part, the operator draws two ROIs for each group: the
    cable ROI, over everywhere the stripes can be along the cable, then the
    stripes ROI inside it, round the stripes with a little cable either
    side. A part is only saved if its own pictures then pass the check.
  - Inspect: a part with one group is marked in a different place on each
    cable, so its stripes are looked for along the whole cable ROI; with
    several groups each keeps to its own stripes ROI, so one group isn't
    taken for another.
  - A live OK requires all groups to pass on the same steady frames.
    A wrong colour, count or spacing gives NG. A picture that can't be
    judged reliably (blur, glare, something over the cable) gives ERROR.

Parts taught with an earlier stripe check are kept in the list, but are
judged ERROR until they are re-taught.
"""
import json
import os
import re
import shutil
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Tuple

import cv2
import numpy as np

from marker_engine import PresetStore
from marker_engine.colors import ColourReference, chroma, hue_deg

from .. import camera, captures
from ..config import BASE_HEIGHT, BASE_WIDTH, ROOT_DIR, load_camera_config
from . import bands
from .bands import FAIL, NO_CABLE, PASS, UNSURE

_MODELS_ROOT = os.path.join(ROOT_DIR, "vision_models")

# The last picture a stripe group couldn't be read from, with its ROIs and
# the reason, kept so it can be looked into away from the line
FAILED_READ_DIR = os.path.join(ROOT_DIR, "logs", "stripe_read_failed")
# Each camera's stripe parts, in a folder of their own. Camera 2's stay
# where they were before camera 1 had a stripe check too.
_MODEL_FOLDERS = {"cam2": "stripes"}

# Saved in every model taught with bands.py; a model without it was taught
# with an earlier stripe check and has to be re-taught
ENGINE = "stripe_bands"

# Where a part taught with an earlier check is put when it is re-taught, so
# going back to that version of the program doesn't mean teaching it again
OLD_MODELS = "before_redo"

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
# White has too little chroma for it, and green is too far round in hue. So is
# orange, but not by much: a bright picture washes it out to a hue of about 92.
_ANY_SHADE = {"yellow": {"hue": 111.0, "hue_tol": 12.0, "min_chroma": 12.0, "min_l": 50.0}}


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
# ...and how long it waits for a first steady set
STEADY_TIMEOUT_S = 4.0

# Steady frames in a row that have to agree
FRAMES_REQUIRED = 5


def time_scale(frame_size) -> float:
    """How many times longer a check may take on frames of `frame_size`
    (w, h) than on 1920x1080 ones: as many as it has times the pixels.
    The line PC takes that much longer over each."""
    w, h = frame_size
    return max(1.0, (w * h) / float(BASE_WIDTH * BASE_HEIGHT))

# The smallest ROIs worth reading: the cable ROI's long and short sides, and
# the stripes ROI's sides
MIN_CABLE_BOX = (20, 12)
MIN_STRIPE_BOX = 8

# Colour names with no hue
_COLOURLESS = ("black", "grey", "white")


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
    status: str = ""                # the verdict of bands.judge, e.g. "FAIL"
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
    """True for a model taught with an earlier stripe check."""
    return model.get("engine") != ENGINE


def groups_of(model: dict) -> List[dict]:
    """The stripe groups of a model, as saved by teach()."""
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
        path = self._model_path(model["part_number"])
        old = self.load_model(model["part_number"])
        if old is not None and needs_reteach(old):
            kept = os.path.join(self.models_dir, OLD_MODELS)
            os.makedirs(kept, exist_ok=True)
            shutil.copy2(path, os.path.join(kept, os.path.basename(path)))
        _save_json(path, model)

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
        try:
            model = teach(part_number, frames, groups, self.presets)
        except ValueError as e:
            _keep_failed_teach(self.source, frames, groups, e)
            raise
        self.save_model(model)
        self._learn_colours(model["groups"])
        return model

    def inspect(self, part_number: str, frame: Optional[np.ndarray] = None,
                frames: Optional[List[np.ndarray]] = None) -> "StripeResult":
        return inspect(self, part_number, frame, frames)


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
# The settings pages draw boxes as {"x", "y", "width", "height"}; here and
# in bands they are (x, y, w, h).

def _rect(box: dict) -> Tuple[int, int, int, int]:
    return int(box["x"]), int(box["y"]), int(box["width"]), int(box["height"])


def _box(rect) -> dict:
    x, y, w, h = (int(v) for v in rect)
    return {"x": x, "y": y, "width": w, "height": h}


def _contains(outer, inner) -> bool:
    ox, oy, ow, oh = outer
    ix, iy, iw, ih = inner
    return ox <= ix and oy <= iy and ix + iw <= ox + ow and iy + ih <= oy + oh


# bands reads a cable running left to right. A cable ROI taller than it is
# wide holds an upright cable, so the frame is turned a quarter clockwise for
# it, and what is found is turned back.

def _turn_rect(rect, frame_h: int):
    x, y, w, h = rect
    return frame_h - (y + h), x, h, w


def _turned(frame: np.ndarray, area, roi):
    """(frame, cable ROI, stripes ROI) with the cable running across."""
    if area[3] <= area[2]:
        return frame, area, roi
    fh = frame.shape[0]
    return np.rot90(frame, -1), _turn_rect(area, fh), _turn_rect(roi, fh)


def _outlines(found: List[bands.Band], area, frame_h: int) -> List[np.ndarray]:
    """The stripes' outlines in the frame as captured."""
    shapes = [b.polygon for b in found]
    if area[3] <= area[2]:
        return shapes
    return [np.stack([p[:, 1], frame_h - p[:, 0]], axis=1) for p in shapes]


# ── Teaching ────────────────────────────────────────────────────────────────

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


def _keep_failed_teach(source, frames, groups, error) -> None:
    """The same for a part that couldn't be saved: every picture it was
    taught from, as they can differ from the one the ROIs were read on."""
    try:
        os.makedirs(FAILED_READ_DIR, exist_ok=True)
        frames = [frames] if isinstance(frames, np.ndarray) else list(frames)
        for n, frame in enumerate(frames[:TEACH_FRAMES], start=1):
            cv2.imwrite(os.path.join(FAILED_READ_DIR, "teach_%d.png" % n), frame)
        with open(os.path.join(FAILED_READ_DIR, "teach.json"), "w", encoding="utf-8") as f:
            json.dump({"time": datetime.now().isoformat(timespec="seconds"), "camera": source,
                       "pictures": len(frames), "groups": groups, "error": str(error)},
                      f, indent=2, default=str)
    except Exception as e:
        print(f"[STRIPES] could not keep the failed teach: {e}")


def _keep_last_ng(source, part_number, frame, error) -> None:
    """The last picture judged NG, in case the part was good."""
    try:
        os.makedirs(FAILED_READ_DIR, exist_ok=True)
        cv2.imwrite(os.path.join(FAILED_READ_DIR, f"ng_{source}.png"), frame)
        with open(os.path.join(FAILED_READ_DIR, f"ng_{source}.json"), "w", encoding="utf-8") as f:
            json.dump({"time": datetime.now().isoformat(timespec="seconds"),
                       "part_number": part_number, "error": error}, f, indent=2)
    except Exception as e:
        print(f"[STRIPES] could not keep the NG picture: {e}")


def _learn(frame: np.ndarray, area, roi, colour: Optional[str]) -> dict:
    """bands.learn() for ROIs in the frame as captured."""
    line = None if colour is None else colour in _COLOURLESS
    return bands.learn(*_turned(frame, area, roi), line=line)


def _with_room(roi, area, seen: dict, frame_h: int):
    """The stripes ROI, widened along the cable where it leaves less than a
    stripe's width of plain cable beside the end stripes."""
    points = np.vstack(_outlines(seen["bands"], area, frame_h))
    a = 0 if area[2] >= area[3] else 1
    lo = min(roi[a], int(np.floor(points[:, a].min() - seen["width"])))
    hi = max(roi[a] + roi[a + 2], int(np.ceil(points[:, a].max() + seen["width"])))
    lo, hi = max(area[a], lo), min(area[a] + area[a + 2], hi)
    box = list(roi)
    box[a], box[a + 2] = lo, hi - lo
    return tuple(box)


def read_group(frame: np.ndarray, roi: dict, area: Optional[dict] = None,
               body: Optional[str] = None, colour: Optional[str] = None,
               count: Optional[int] = None,
               presets: Optional[PresetStore] = None) -> Tuple[dict, List[np.ndarray]]:
    """What is seen of one group on a good part, without saving it.

    `roi` is the stripes ROI and `area` the cable ROI round it. Returns what
    was read, with "body", the nearer of CABLE_COLOURS, and "colour", the
    nearest named colour, unless given, "count", "stripe_width", "span" and
    the adjusted "roi". Also returns each stripe's outline in frame
    coordinates. "seen_body" and "seen_colour" are always the colours read.
    With `count`, that many stripes must be found. Raises ValueError when the
    group can't be taught from this picture.
    """
    presets = presets or _SHIPPED
    _check_boxes(roi, area)
    seen = _learn(frame, _rect(area), _rect(roi), colour)
    if count is not None and seen["count"] != count:
        raise ValueError("%d stripes found, but %d are expected. Check the ROIs and the "
                         "lighting; stripes that touch can't be told apart."
                         % (seen["count"], count))
    # The nearest name, even one the shade is outside of: the operator
    # confirms it, and the check is taught the shade the part shows
    jacket = np.array(seen["jacket"], np.float32)
    seen_body = min(CABLE_COLOURS, key=lambda name: presets.get(name).distance(jacket))
    seen_colour = _stripe_name(seen["paint"], jacket, presets)
    found = {
        "roi": _box(_with_room(_rect(roi), _rect(area), seen, frame.shape[0])),
        "body": body or seen_body,
        "colour": colour or seen_colour,
        "seen_body": seen_body,
        "seen_colour": seen_colour,
        "count": seen["count"],
        "stripe_width": seen["width"],
        "span": seen["span"],
    }
    return found, _outlines(seen["bands"], _rect(area), frame.shape[0])


def teach(part_number: str, frames, groups: List[dict],
          presets: Optional[PresetStore] = None) -> dict:
    """Teach each stripe group of a good part. StripeCheck.teach() saves it.

    `frames` is one picture of the good part, or several taken one after
    another (see capture_frames); the ROIs are drawn on the first. The taught
    values are the middle of those from every picture that reads the same.
    `groups` lists one dict per group: "area", its cable ROI, "roi", its
    stripes ROI, and "body", "colour" and "count", as read_group() gives or
    the operator corrected them. Raises ValueError, naming the group, if one
    can't be taught.
    """
    if not groups:
        raise ValueError("Add at least one stripe group.")
    frames = [frames] if isinstance(frames, np.ndarray) else list(frames)
    if not frames:
        raise ValueError("No picture of the good part.")
    fh, fw = frames[0].shape[:2]
    frames = [f for f in frames if f.shape[:2] == (fh, fw)]
    saved = []
    for n, group in enumerate(groups, start=1):
        try:
            _check_boxes(group.get("roi"), group.get("area"))
            if not group.get("body") or not group.get("colour") or not group.get("count"):
                raise ValueError("Choose the cable colour, stripe colour and count.")
            area, roi = _rect(group["area"]), _rect(group["roi"])
            count = int(group["count"])
            reads, error = [], None
            for frame in frames:
                try:
                    seen = _learn(frame, area, roi, group["colour"])
                except ValueError as e:
                    error = error or e
                    continue
                if seen["count"] == count:
                    reads.append(seen)
                else:
                    error = error or ValueError("%d stripes found, but %d are expected."
                                                % (seen["count"], count))
            # Most of the pictures have to show the group, not a lucky one
            if len(reads) * 2 <= len(frames):
                raise error
            taught = bands.combine(reads)
            box = _with_room(roi, area, reads[0], fh)
        except ValueError as e:
            raise ValueError(f"Group {n}: {e}")
        saved.append({
            "name": f"{part_number} G{n}",
            "body_colour": group["body"], "stripe_colour": group["colour"],
            "stripe_count": count,
            "roi": list(area), "inspection_region": list(box), "image_size": [fw, fh],
            "body_ref": ColourReference.from_samples(
                group["body"], [np.array([r["jacket"]]) for r in reads]).to_dict(),
            "stripe_ref": ColourReference.from_samples(
                group["colour"], [np.array(r["paints"]) for r in reads]).to_dict(),
            "taught": taught,
        })
    # The good part has to pass its own check, on most of its pictures
    presets = presets or _SHIPPED
    for n, group in enumerate(saved, start=1):
        readings = [_judge(f, group, len(saved) == 1) for f in frames]
        failed = [r for r in readings if r.status != PASS]
        if len(failed) * 2 >= len(frames):
            raise ValueError("Group %d: the good part doesn't pass its own check: %s."
                             % (n, failed[0].reasons[0]))
    return {
        "part_number": part_number,
        "engine": ENGINE,
        "created": datetime.now().isoformat(timespec="seconds"),
        "frame_size": [fw, fh],
        "groups": saved,
    }


# ── Inspection ──────────────────────────────────────────────────────────────

def _colour_room(group: dict) -> dict:
    """The group's taught values, allowing its paint as much difference as
    the nearest other named colour leaves room for: green has plenty, while
    red and orange lie close together and keep the narrow limits."""
    taught, name = group["taught"], group["stripe_colour"]
    if taught["line"]:
        return taught
    if name in _ANY_SHADE:
        # Its shades have their own room; more would let washed-out orange in
        return dict(taught, hue_tol=min(taught["hue_tol"], 13.0))
    others = [r for r in _SHIPPED.all() if not r.achromatic and r.name != name]
    own = float(hue_deg(taught["paint"]))
    gaps = [abs((own - float(hue_deg(r.lab)) + 180.0) % 360.0 - 180.0) for r in others]
    out = dict(taught, hue_tol=max(taught["hue_tol"], min(0.45 * min(gaps), 32.0)))
    if min(gaps) > 30.0:
        # Only colours of one hue, such as orange and brown, need lightness
        out["light_tol"] = max(taught["light_tol"], 33.0)
    return out


def _judge(frame: np.ndarray, group: dict, roam: bool) -> bands.Reading:
    """One group in one frame. With `roam` its stripes may be anywhere along
    the cable ROI, otherwise only in the stripes ROI."""
    turned, area, roi = _turned(frame, group["roi"], group["inspection_region"])
    return bands.judge(turned, _colour_room(group), area, None if roam else roi,
                       _ANY_SHADE.get(group["stripe_colour"]))


def _seen(r: bands.Reading, presets: PresetStore) -> str:
    """What was found, e.g. "white x3" or "white x2, red x1"."""
    if r.status == NO_CABLE:
        return "no cable"
    if not r.bands:
        return "none" if r.on_cable else "cable unclear"
    names = Counter(_stripe_name(b.lab, r.jacket, presets) for b in r.bands)
    return ", ".join("%s x%d" % (name, n) for name, n in names.most_common())


def _judgement(status: str) -> str:
    """NG is for a part that doesn't match. ERROR is for what is outside the
    part: no cable in the fixture, or a picture that can't be judged."""
    return {PASS: "OK", FAIL: "NG"}.get(status, "ERROR")


def _group_result(group: dict, r: bands.Reading, presets: PresetStore,
                  frame_h: int) -> GroupResult:
    colour = group["stripe_colour"]
    seen = _seen(r, presets)
    if r.status == PASS:
        # It matched the taught shade, whatever that shade is nearest to
        seen = "%s x%d" % (colour, len(r.bands))
    return GroupResult(ok=r.status == PASS, colour=colour, expected=group["stripe_count"],
                       count=len(r.bands), seen=seen, region=tuple(group["roi"]),
                       stripe_boxes=_outlines(r.bands, group["roi"], frame_h),
                       status=r.status, reasons=list(r.reasons),
                       judgement=_judgement(r.status))


# ── Terminal log ────────────────────────────────────────────────────────────
# What was seen, printed as it is judged, so a result on the line can be
# followed frame by frame.

def _log_frame(part_number: str, n: int, seq, r: bands.Reading):
    stripes = ", ".join("%.0fpx Lab(%s)" % (b.width, ",".join("%.0f" % v for v in b.lab))
                        for b in r.bands) or "none"
    place = " at %.1fdeg, %.0fpx thick" % (r.axis.angle, r.height) if r.bands else ""
    print(f"[STRIPES] {part_number} G{n} frame {seq}: {r.status} | "
          f"stripes {len(r.bands)}{place}: {stripes}"
          + (f" | {'; '.join(r.reasons)}" if r.reasons else ""))


def _log_group(part_number: str, n: int, result: "GroupResult", extra: str = ""):
    print(f"[STRIPES] {part_number} G{n} result: {result.status} - expected "
          f"{result.colour} x{result.expected}, found {result.seen}{extra}")
    for reason in result.reasons:
        print(f"[STRIPES]     {reason}")


def _inspect_still(part_number: str, frame: np.ndarray, groups: List[dict],
                   presets: PresetStore) -> List[GroupResult]:
    """Judge each group on one still picture."""
    results = []
    for n, group in enumerate(groups, start=1):
        r = _judge(frame, group, len(groups) == 1)
        _log_frame(part_number, n, "still", r)
        results.append(_group_result(group, r, presets, frame.shape[0]))
        _log_group(part_number, n, results[-1])
    return results


def _inspect_live(check: StripeCheck, part_number: str, stream, groups: List[dict],
                  frame_size):
    """Judge all groups on FRAMES_REQUIRED fresh frames in a row, in which no
    group moves and every frame gives each group the same verdict.

    A move starts the set again. Frames that disagree start a fresh set too,
    until LIVE_TIMEOUT_S; then the last such set gives a verdict that is
    never OK. Returns (results, the frame judged), or (None, why not).

    `stream` may be a camera.Recording: its frames are then all there is to
    judge by, however long that takes.
    """
    recorded = isinstance(stream, camera.Recording)
    scale = time_scale(frame_size)
    # The preview may still contain a frame from before START.
    last = stream.frames_read()
    frame, count = stream.read_after(last, timeout=5.0, copy=False)
    started = time.monotonic()
    steady_by, deadline = started + STEADY_TIMEOUT_S * scale, started + LIVE_TIMEOUT_S * scale
    window: List[tuple] = []        # (frame, a reading per group)
    mixed = None
    while frame is not None:
        if (frame.shape[1], frame.shape[0]) != tuple(frame_size):
            return None, (f"{check.name} gives {frame.shape[1]}x{frame.shape[0]} frames, "
                          f"but this part was taught at {frame_size[0]}x{frame_size[1]}. "
                          f"Re-teach it.")
        readings = [_judge(frame, g, len(groups) == 1) for g in groups]
        for n, r in enumerate(readings, start=1):
            _log_frame(part_number, n, count, r)
        if window and any(new.moved_from(old, max(3.0, 0.2 * g["taught"]["height"]))
                          for new, old, g in zip(readings, window[-1][1], groups)):
            window = []
        window.append((frame, readings))
        if len(window) >= FRAMES_REQUIRED:
            if all(len({w[1][i].status for w in window}) == 1 for i in range(len(groups))):
                mixed = None
                break
            mixed, window = window, []
            print(f"[STRIPES] {part_number}: frames disagree, taking a fresh set")
        now = time.monotonic()
        if not recorded and now >= (deadline if mixed else steady_by):
            break
        frame, count = stream.read_after(count, timeout=2.0, copy=False)
    else:
        if not (recorded and (window or mixed)):
            return None, f"{check.name} stopped giving frames"

    results = []
    if mixed is None and len(window) < FRAMES_REQUIRED:
        # Never still for long enough: the last frame is shown, but not judged
        shown, readings = window[-1]
        for r in readings:
            r.status = UNSURE
            r.reasons = ["no %d steady frames in %.0f s - is the cable moving?"
                         % (FRAMES_REQUIRED, STEADY_TIMEOUT_S * scale)]
    else:
        judged = mixed or window
        shown, readings = judged[len(judged) // 2]
        for i, r in enumerate(readings):
            statuses = Counter(w[1][i].status for w in judged)
            if len(statuses) == 1:
                continue
            # In doubt about the part is NG; in doubt about the picture, ERROR
            odd = next(w[1][i] for w in judged if w[1][i].status != PASS)
            r.status = UNSURE if set(statuses) - {PASS, FAIL} else FAIL
            r.reasons = ["the frames disagree (%s)" % ", ".join(
                "%d x %s" % (n, s) for s, n in statuses.most_common())] + odd.reasons[:2]
    for n, (group, r) in enumerate(zip(groups, readings), start=1):
        results.append(_group_result(group, r, check.presets, shown.shape[0]))
        _log_group(part_number, n, results[-1])
    return results, shown


def _checked_group(group: dict, frame_size) -> dict:
    """A saved group, or ValueError if any of it is missing or damaged: a
    part must never be judged by half a recipe."""
    group = dict(group)
    count, taught = group.get("stripe_count"), group.get("taught")
    for key in ("roi", "inspection_region"):
        box = group.get(key)
        if not isinstance(box, (list, tuple)) or len(box) != 4 \
                or not all(type(v) is int for v in box) or min(box[2:]) < 1:
            raise ValueError("invalid ROI")
        group[key] = tuple(box)
    if (type(count) is not int or count < 1 or not isinstance(taught, dict)
            or taught.get("count") != count or type(taught.get("line")) is not bool
            or tuple(group.get("image_size") or ()) != tuple(frame_size)
            or not _contains((0, 0, *frame_size), group["roi"])
            or not _contains(group["roi"], group["inspection_region"])):
        raise ValueError("incomplete stripe group")
    for key in ("x", "y", "angle", "height", "width", "span", "edge", "strength",
                "hue_tol", "light_tol"):
        if type(taught.get(key)) not in (int, float) or not np.isfinite(taught[key]):
            raise ValueError("invalid taught value")
    if min(taught[k] for k in ("height", "width", "span", "strength")) <= 0:
        raise ValueError("invalid taught value")
    for key, size in (("jacket", 3), ("paint", 3), ("relief", 3), ("gaps", count - 1)):
        values = np.asarray(taught.get(key), float)
        if values.shape != (size,) or not np.isfinite(values).all():
            raise ValueError("invalid taught value")
    if count > 1 and not (type(taught.get("pitch")) in (int, float) and taught["pitch"] > 0):
        raise ValueError("invalid taught value")
    for name, ref in ((group["body_colour"], group["body_ref"]),
                      (group["stripe_colour"], group["stripe_ref"])):
        if ref.get("name") != name or np.asarray(ref.get("lab"), float).shape != (3,):
            raise ValueError("invalid taught colour")
    return group


def inspect(check: StripeCheck, part_number: str,
            frame: Optional[np.ndarray] = None,
            frames: Optional[List[np.ndarray]] = None) -> StripeResult:
    """Check one part's stripes: every taught group must pass.

    By default judges fresh frames from the check's camera (see _inspect_live). Pass `frame` to
    judge a still image instead, or `frames` the camera took one after another
    to judge those as if they came from it now.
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
        groups = [_checked_group(g, (fw, fh)) for g in groups_of(model)]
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
        if frames is not None:
            stream = camera.Recording(frames)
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
            return _error(frame)        # why, in place of a frame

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
    if judgement == "NG" and live:
        _keep_last_ng(check.source, part_number, frame, "; ".join(failed))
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
