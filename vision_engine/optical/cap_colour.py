"""
vision_engine/optical/cap_colour.py
===================================
Is the cap found on the line the colour of the cap the part was taught with?

The cap is found by its shape, in any colour, so its colour is compared here,
with the picture of the cap kept when the part was taught. Only the cap's
middle is looked at, away from what lies beside it, and of that neither the
glare nor the darkest shadow. A cap in brighter or dimmer light is still the
same colour, within reason: the brighter of the two is dimmed as far as brings
them nearest, and what is left between them, with a little for the dimming, is
the difference in colour. The dimmer is never brightened instead, as a colour
too bright for the camera turns into another (orange into yellow).
"""
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from marker_engine.colors import bgr_to_lab, chroma, delta_e_2000, hue_deg

from .engine.cap_reference import CapReference

# The part of the cap looked at: its length without the ends, where the wire
# and the sleeve are, and the rows about its middle, as a share of its length
# and at most of its box's height, either side
ALONG = (0.2, 0.8)
ROWS, ROWS_OF_HEIGHT = 0.08, 0.25

# Of the pixels there, by brightness: above is glare, below is shadow
BODY = (25.0, 65.0)

# The light may be up to this many times brighter or dimmer than when taught.
# Each doubling counts as so much difference all the same: a white cap in half
# the light is a grey one
LIGHT = 2.0
LIGHT_COST = 10.0

# The largest difference (CIEDE2000) at which a cap is still the taught colour
MAX_DIFFERENCE = 13.0

# Less colour than this (Lab chroma) is black, grey or white
COLOURLESS, DARK_COLOURLESS = 12.0, 20.0
# Hue in Lab (degrees) up to which each name goes
_HUES = ((20, "pink"), (48, "red"), (75, "orange"), (112, "yellow"), (175, "green"),
         (235, "turquoise"), (298, "blue"), (332, "purple"), (360, "pink"))


@dataclass
class CapColour:
    ok: bool
    difference: float
    seen: str           # the cap's colour, by name, e.g. "green"
    taught: str


def _linear(bgr) -> np.ndarray:
    v = np.asarray(bgr, np.float64) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _display(linear) -> np.ndarray:
    v = np.clip(linear, 0.0, 1.0)
    return 255.0 * np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)


def _lab(linear) -> np.ndarray:
    return bgr_to_lab(np.atleast_2d(_display(linear)).astype(np.float32))


def body_colour(image: np.ndarray, corners, upright: bool) -> Optional[np.ndarray]:
    """The colour (linear BGR, 0 to 1) of the cap whose box has `corners`
    (top left, top right, bottom right, bottom left, as it was taught) in
    `image`; `upright` when the cap runs up and down in that box."""
    c = np.asarray(corners, np.float32)
    w = int(round(float(np.linalg.norm(c[1] - c[0]))))
    h = int(round(float(np.linalg.norm(c[3] - c[0]))))
    if min(w, h) < 4:
        return None
    to = np.array([[0, 0], [w, 0], [w, h]], np.float32)
    cap = cv2.warpAffine(image, cv2.getAffineTransform(c[:3], to), (w, h),
                         flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if upright:
        cap = cv2.transpose(cap)
    height, length = cap.shape[:2]
    half = max(1.0, min(ROWS * length, ROWS_OF_HEIGHT * height))
    rows = slice(max(0, int(height / 2 - half)), int(np.ceil(height / 2 + half)))
    pixels = cap[rows, int(ALONG[0] * length):int(np.ceil(ALONG[1] * length))].reshape(-1, 3)
    if len(pixels) < 10:
        return None
    light = pixels.astype(np.float32) @ np.array([0.114, 0.587, 0.299], np.float32)
    lo, hi = np.percentile(light, BODY)
    return np.median(_linear(pixels[(light >= lo) & (light <= hi)]), axis=0)


def difference(taught: np.ndarray, seen: np.ndarray) -> float:
    """How far apart two body colours are (CIEDE2000), allowing for the light."""
    weights = np.array([0.0722, 0.7152, 0.2126])
    bright, dim = (taught, seen) if taught @ weights >= seen @ weights else (seen, taught)
    halvings = np.linspace(0.0, np.log2(LIGHT), 21)
    apart = delta_e_2000(_lab(bright * 2.0 ** -halvings[:, None]), _lab(dim))
    return float(np.hypot(apart, LIGHT_COST * halvings).min())


def name_of(colour: np.ndarray) -> str:
    """What to call a body colour, for the operator to read; never judged by."""
    lab = _lab(colour)[0]
    # The light's own tint shows on a black cap's glare
    if float(chroma(lab)) < (DARK_COLOURLESS if lab[0] < 35 else COLOURLESS):
        return "black" if lab[0] < 35 else "grey" if lab[0] < 75 else "white"
    hue = float(hue_deg(lab))
    if 48 < hue <= 75 and lab[0] < 45:
        return "brown"
    return next(name for upto, name in _HUES if hue <= upto)


def compare(image: np.ndarray, corners, cap: dict, upright: bool) -> Optional[CapColour]:
    """The cap found in `image` at `corners`, against the taught cap (its
    library entry). None when either's colour can't be read, as with a cap
    taught in greyscale."""
    ref = CapReference.decode(cap.get("image", ""), cap.get("width", 0), cap.get("pad", 0))
    if ref.image.ndim != 3 or corners is None or image.ndim != 3:
        return None
    p, (w, h) = ref.pad, ref.size
    taught = body_colour(ref.image, [(p, p), (p + w, p), (p + w, p + h), (p, p + h)], upright)
    seen = body_colour(image, corners, upright)
    if taught is None or seen is None:
        return None
    apart = difference(taught, seen)
    return CapColour(apart <= MAX_DIFFERENCE, apart, name_of(seen), name_of(taught))
