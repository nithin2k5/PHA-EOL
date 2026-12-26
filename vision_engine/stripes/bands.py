"""
vision_engine/stripes/bands.py
==============================
Finds a group of painted stripes on a cable, starting from the paint.

The cable's edges are often the hardest thing in the picture to see: a black
cable over a dark slot shows one edge or none, and a bright reflection along
it looks like one. The paint is the easiest. So nothing here needs the
cable's outline, nor its ends in the picture:

  1. Look for patches of paint in the cable ROI: by colour, or for white,
     grey and black stripes by the taught light and dark pattern.
  2. Patches in a row give the line the cable runs along there, and their
     height gives its thickness.
  3. Read the colour along that line, across the whole cable at each step.
     Every band that differs from the jacket is counted, whatever its
     colour, so an extra or a wrong stripe is seen as well.
  4. Check it is on a cable: jacket between the stripes, and an edge, a
     reflection or shading along it. Any one of those will do.

All sizes are compared with those of the good part taught, never with fixed
pixel counts, so the camera's size and distance don't matter as long as they
stay as they were at teach.

Everything works on a picture whose cable runs roughly left to right;
stripe_check turns the picture for an upright one. Distances along the cable
are called s, and across it t, both from the middle of the group.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from marker_engine.colors import bgr_to_lab, delta_e_2000

PASS, FAIL, UNSURE, NO_CABLE = "PASS", "FAIL", "INDETERMINATE", "NO CABLE"

# Least colour (Lab chroma) and least lightness step that counts as a band
MIN_CHROMA = 12.0
MIN_LIGHT_STEP = 20.0
# Share of the cable's thickness read at each step; its rims are left out
CORE = 0.7
# How far the cable may lie from its taught angle
ANGLE_TOL = 8.0
# Limits against the good part, as shares of its own values
HEIGHT_TOL = 0.22
WIDTH_RANGE = (0.5, 1.9)
PITCH_TOL = 0.4
# How far what lies against the group, such as a foam, may be from the
# shade it had when taught (CIEDE2000)
BESIDE_TOL = 20.0
# Stripes further apart than this many pitches are not one group
GROUP_GAP = 2.3
# How far the jacket may be from its taught shade
JACKET_LIGHT = 18.0
JACKET_CHROMA = 13.0
# Least step or shading across the cable that shows there is one (Lab)
MIN_RELIEF = 3.0
# How well a picture must match the light and dark pattern (line mode)
MIN_PATTERN = 0.45


class ReadError(ValueError):
    """A group that can't be taught from this picture, and why."""


@dataclass
class Axis:
    """The line the cable runs along, through the middle of the group."""
    x: float
    y: float
    angle: float = 0.0      # degrees, positive downwards to the right

    def _units(self):
        a = np.radians(self.angle)
        return np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])

    def point(self, s, t) -> np.ndarray:
        u, v = self._units()
        return np.array([self.x, self.y]) + s * u + t * v

    def strip(self, img, s0: int, s1: int, half: int) -> np.ndarray:
        """The picture straightened: rows t = -half..half, columns s0..s1."""
        u, v = self._units()
        start = self.point(s0, -half)
        m = np.array([[u[0], v[0], start[0]], [u[1], v[1], start[1]]], np.float32)
        return cv2.warpAffine(img, m, (int(s1 - s0), int(2 * half + 1)),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)


@dataclass
class Band:
    start: float            # along the cable (s)
    end: float
    lab: np.ndarray
    primary: bool           # stands out the way the taught paint does
    burnt: bool = False     # too bright to have a colour
    edge: float = 0.0       # how many steps its edge takes: its blur
    polygon: Optional[np.ndarray] = None    # in the picture

    @property
    def centre(self) -> float:
        return (self.start + self.end) / 2.0

    @property
    def width(self) -> float:
        return self.end - self.start


@dataclass
class Reading:
    """What one picture shows of one group, and how it compares."""
    status: str = UNSURE
    reasons: List[str] = field(default_factory=list)
    bands: List[Band] = field(default_factory=list)
    axis: Optional[Axis] = None
    height: float = 0.0
    jacket: Optional[np.ndarray] = None
    on_cable: bool = False
    odd_height: bool = False    # nowhere near as tall as the taught stripes

    def moved_from(self, other: "Reading", limit: float) -> bool:
        """True if the group isn't where it is in `other`."""
        if len(self.bands) != len(other.bands):
            return False        # the same place read differently, not a move
        return any(np.abs(a.polygon.mean(axis=0) - b.polygon.mean(axis=0)).max() > limit
                   for a, b in zip(self.bands, other.bands))


# ── Small helpers ───────────────────────────────────────────────────────────

def _runs(mask) -> List[Tuple[int, int]]:
    """[start, end) of each stretch of True."""
    d = np.diff(np.concatenate([[0], np.asarray(mask, np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _chroma(lab, jacket=(0, 0, 0)) -> np.ndarray:
    return np.hypot(lab[..., 1] - jacket[1], lab[..., 2] - jacket[2])


def _hue(lab) -> float:
    return float(np.degrees(np.arctan2(lab[2], lab[1])) % 360.0)


def _hue_gap(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def _split(strength, start: int, end: int, least: int) -> List[Tuple[int, int]]:
    """Cut a run wherever the strength dips well below the peak either side:
    two stripes whose narrow gap is blurred over."""
    best = None
    for v in range(start + least, end - least):
        side = min(strength[start:v].max(), strength[v + 1:end].max())
        depth = 1.0 - strength[v] / max(side, 1e-6)
        if depth >= 0.25 and (best is None or depth > best[0]):
            best = depth, v
    if best is None:
        return [(start, end)]
    v = best[1]
    return _split(strength, start, v, least) + _split(strength, v + 1, end, least)


def _peaks_as_bands(strength, low: float, least_peak: float, least: int):
    """[start, end) of each peak in `strength`, taken at half its height."""
    out = []
    for a, b in _runs(strength > low):
        for c, d in _split(strength, a, b, least):
            top = strength[c:d].max()
            if top < least_peak:
                continue
            at = c + int(np.argmax(strength[c:d]))
            while c < at and strength[c] < top / 2:
                c += 1
            while d - 1 > at and strength[d - 1] < top / 2:
                d -= 1
            out.append((c, d))
    return out


# ── The picture ─────────────────────────────────────────────────────────────

class View:
    """The part of a picture a group is looked for in, in Lab."""

    def __init__(self, frame: np.ndarray, area, pad: int):
        h, w = frame.shape[:2]
        x, y, aw, ah = (int(v) for v in area)
        self.x0, self.y0 = max(0, x - pad), max(0, y - pad)
        crop = np.ascontiguousarray(frame[self.y0:min(h, y + ah + pad),
                                          self.x0:min(w, x + aw + pad)])
        # The cable ROI itself, inside the padded cut-out
        self.area = (x - self.x0, y - self.y0, aw, ah)
        self.burnt = (crop.min(axis=2) >= 248).astype(np.float32)
        inside = crop[self.area[1]:self.area[1] + ah, self.area[0]:self.area[0] + aw]
        self.dark = float(np.mean(inside.max(axis=2) < 10))
        self.bright = float(np.mean(inside.min(axis=2) > 250))
        self.lab = bgr_to_lab(cv2.GaussianBlur(crop, (0, 0), 0.8))

    def rect(self, box):
        """A box of the picture, in this cut-out."""
        return box[0] - self.x0, box[1] - self.y0, box[2], box[3]


# ── Finding the paint ───────────────────────────────────────────────────────

def _blobs(mask, bridge: int, area) -> List[tuple]:
    """(centre x, centre y, width, height) of each patch in `mask`. A gap up
    to `bridge` rows, as a reflection leaves in a stripe, is closed first."""
    ax, ay, aw, ah = (int(v) for v in area)
    cut = mask[ay:ay + ah, ax:ax + aw].astype(np.uint8)
    cut = cv2.morphologyEx(cut, cv2.MORPH_CLOSE, np.ones((max(3, bridge | 1), 1), np.uint8))
    _, _, stats, centres = cv2.connectedComponentsWithStats(cut, connectivity=4)
    return [(c[0] + ax, c[1] + ay, float(s[2]), float(s[3]))
            for s, c in zip(stats[1:], centres[1:]) if s[4] >= 8]


def _joined(blobs, height: float) -> List[tuple]:
    """Patches with the halves of a stripe the reflection cut in two put
    back together: one above the other, and no taller than a stripe."""
    out: List[tuple] = []
    for b in sorted(blobs, key=lambda b: -b[2] * b[3]):
        for i, o in enumerate(out):
            top, bottom = min(b[1] - b[3] / 2, o[1] - o[3] / 2), max(b[1] + b[3] / 2, o[1] + o[3] / 2)
            if abs(b[0] - o[0]) <= 0.5 * max(b[2], o[2]) and bottom - top <= 1.3 * height:
                out[i] = (o[0], (top + bottom) / 2, max(o[2], b[2]), bottom - top)
                break
        else:
            out.append(b)
    return out


def _rows_of(blobs, gap: float, height: float, angle: float) -> List[list]:
    """Patches gathered into rows running along the cable's taught angle."""
    slope = np.tan(np.radians(angle))
    rows: List[list] = []
    for b in sorted(blobs):
        for row in rows:
            last = row[-1]
            dx = b[0] - last[0]
            off = abs(b[1] - last[1] - slope * dx)
            if dx - (b[2] + last[2]) / 2 <= gap and off <= 0.4 * height + 0.1 * dx:
                row.append(b)
                break
        else:
            rows.append([b])
    return rows


def _axis_of(row, height: float, angle: float) -> Axis:
    xs, ys = np.array([b[0] for b in row]), np.array([b[1] for b in row])
    # Where only one half of a stripe shows, its middle isn't the cable's
    whole = min(b[3] for b in row) >= 0.7 * height
    if len(row) > 1 and whole and np.ptp(xs) >= 1.5 * height:
        fit = float(np.degrees(np.arctan(np.polyfit(xs, ys, 1)[0])))
        angle = float(np.clip(fit, angle - ANGLE_TOL, angle + ANGLE_TOL))
    return Axis(float(xs.mean()), float(ys.mean()), angle)


def _strengths(cols, jacket, paint, line: bool):
    """How strongly colours stand out from the jacket: towards the taught
    paint, and in any other way.

    Only colour towards the paint's own counts as paint. A grey cable often
    looks bluish, more in one place than another, and next to it a plain
    bench has a colour of its own; neither is a stripe.
    """
    light = np.abs(cols[..., 0] - jacket[0])
    if line:
        return light, _chroma(cols, jacket)
    a, b = cols[..., 1] - jacket[1], cols[..., 2] - jacket[2]
    u = np.array([paint[1] - jacket[1], paint[2] - jacket[2]], float)
    u /= max(np.linalg.norm(u), 1e-6)
    along, off = a * u[0] + b * u[1], np.abs(b * u[0] - a * u[1])
    return np.maximum(along - 0.5 * off, 0.0), light


def _along(strip) -> np.ndarray:
    """The colour at each step along a straightened cable, without the
    lamp's reflection.

    On a glossy cable it runs through the stripes as a white line and cuts
    each into an upper and a lower half. There it shows the lamp and not the
    paint, so a band round that line is left out and the two halves are read
    as one. The line is followed along the cable, as it wanders across where
    the cable bends or lies at a slight angle.
    """
    n = len(strip)
    if n < 5:
        return np.median(strip, axis=0)
    # Evened out along the cable, so the line and not a bright stripe is found
    light = cv2.blur(strip[..., 0], (2 * n + 1, 1), borderType=cv2.BORDER_REPLICATE)
    line = np.argmax(light, axis=0)
    out = max(1, int(round(0.17 * n)))
    # The rows left are as many at every step: the band is kept inside
    line = np.clip(line, out, n - 1 - out)
    rows = np.arange(n)[:, None]
    order = np.argsort(np.abs(rows - line) <= out, axis=0, kind="stable")[:n - 2 * out - 1]
    return np.median(np.take_along_axis(strip, order[..., None], axis=0), axis=0)


def _paint_height(view: View, axis: Axis, bands, jacket, paint, height: float, line: bool):
    """(height, middle) across the cable of the paint in `bands`."""
    half = int(np.ceil(1.4 * height))
    s0 = int(np.floor(min(b[0] for b in bands)))
    s1 = int(np.ceil(max(b[1] for b in bands)))
    strip = axis.strip(view.lab, s0, max(s1, s0 + 1), half)
    cols = np.concatenate([np.arange(int(a - s0), max(int(b - s0), int(a - s0) + 1))
                           for a, b in bands])
    rows = np.median(strip[:, np.clip(cols, 0, strip.shape[1] - 1)], axis=1)
    if line:
        # Rows that alternate as the stripes do; the bench doesn't
        plain = np.setdiff1d(np.arange(strip.shape[1]), cols)
        if not len(plain):
            return height, 0.0
        strength = np.abs(rows[:, 0] - np.median(strip[:, plain, 0], axis=1))
    else:
        strength = _strengths(rows, jacket, paint, line)[0]
    core = strength[half - max(1, int(0.3 * height)):half + max(1, int(0.3 * height)) + 1]
    level = 0.5 * float(np.percentile(core, 75))
    painted = _runs(strength > max(level, 4.0))
    bridge = 0.4 * height
    merged: List[list] = []
    for a, b in painted:
        if merged and a - merged[-1][1] <= bridge:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    if not merged:
        return 0.0, 0.0
    a, b = min(merged, key=lambda r: 0 if r[0] <= half < r[1]
               else min(abs(r[0] - half), abs(r[1] - half)))
    return float(b - a), (a + b - 1) / 2.0 - half


# ── Reading along the cable ─────────────────────────────────────────────────

@dataclass
class _Line:
    """The colours along the cable, s0 onwards, and the bands in them."""
    s0: int
    cols: np.ndarray
    bands: List[Band]
    covers: List[Band]      # too wide to be a stripe: a sleeve, a finger, tape


def _read_line(view: View, axis: Axis, height: float, s0: int, s1: int, jacket, paint,
               strength_ref: float, width: Optional[float], line: bool) -> _Line:
    core = max(1, int(round(CORE * height / 2)))
    strip = axis.strip(view.lab, s0, s1, core)
    cols = _along(strip)
    burnt = axis.strip(view.burnt, s0, s1, core).mean(axis=0)
    main, other = _strengths(cols, jacket, paint, line)
    least = max(2, int(0.35 * width)) if width else 2
    least_main = MIN_LIGHT_STEP if line else MIN_CHROMA
    low = max(8.0, 0.2 * strength_ref)
    if line:
        low = max(low, 0.5 * least_main)
    found = _peaks_as_bands(main, low, max(least_main, 0.35 * strength_ref), least)
    found = [r for r in found if r[1] - r[0] >= least]

    # Anything else that isn't jacket: bands of another kind of colour. The
    # soft rims of the stripes themselves are too narrow to count.
    tint = max(MIN_CHROMA + 2, 0.35 * strength_ref) if not line else MIN_CHROMA + 2
    colour = _chroma(cols, jacket)
    rest = (colour > tint) | (np.abs(cols[:, 0] - jacket[0]) > MIN_LIGHT_STEP)
    for a, b in found:
        rest[max(0, a - 1):b + 1] = False
    rest_least = max(2, int(np.ceil((0.55 if not line else 0.35) * width))) if width else 3
    spare = [(a, b) for a, b in _runs(rest) if b - a >= rest_least]
    if not line and len(spare):
        # Light or dark bands have to run right across the cable, on both
        # sides of the reflection: that itself wanders a little
        light = strip[..., 0] - jacket[0]
        middle = max(1, len(light) // 2)

        def across(a, b, sign):
            return min(np.mean(sign * part[:, a:b] > 0.6 * MIN_LIGHT_STEP)
                       for part in (light[:middle], light[middle:]) if len(part)) >= 0.55
        spare = [(a, b) for a, b in spare
                 if across(a, b, 1) or across(a, b, -1) or colour[a:b].mean() > tint]

    bands, covers = [], []
    step = np.abs(np.diff(main))
    for (a, b), primary in [(r, True) for r in found] + [(r, False) for r in spare]:
        part = main[a:b] if primary else np.maximum(colour[a:b], other[a:b])
        # The colour from the middle of the band, clear of its blurred rims
        mid = part >= 0.8 * part.max()
        band = Band(float(a + s0), float(b + s0), np.median(cols[a:b][mid], axis=0), primary,
                    bool(burnt[a:b].mean() > 0.5))
        sharpest = [step[max(0, e - 3):e + 3].max(initial=0.0) for e in (a, b)]
        band.edge = float(main[a:b].max() / max(min(sharpest), 1e-3)) if primary else 0.0
        not_stripe = width is not None and band.width > 2.2 * width
        if primary:
            # Two stripes of the taught colour run together are still paint.
            # Without a colour, it is as likely the bench past a bent cable
            not_stripe = line and (not_stripe or a == 0 or b == len(cols))
        (covers if not_stripe else bands).append(band)
    bands.sort(key=lambda b: b.start)
    return _Line(s0, cols, bands, covers)


def _blur(group: List[Band]) -> float:
    edges = [b.edge for b in group if b.primary]
    return float(np.median(edges)) if edges else 0.0


def _group_round(bands: List[Band], seeds, gap: float) -> List[Band]:
    """The bands at `seeds`, [start, end] along the cable, and every one
    following on within `gap`, centre to centre."""
    hit = [i for i, b in enumerate(bands)
           if any(b.start < hi and lo < b.end for lo, hi in seeds)]
    if not hit:
        return []
    lo, hi = min(hit), max(hit)
    while lo > 0 and bands[lo].centre - bands[lo - 1].centre <= gap:
        lo -= 1
    while hi < len(bands) - 1 and bands[hi + 1].centre - bands[hi].centre <= gap:
        hi += 1
    return bands[lo:hi + 1]


def _plain(line: _Line, group: List[Band], reach: float) -> np.ndarray:
    """Columns of bare jacket in and up to `reach` beside the group."""
    n = len(line.cols)
    plain = np.zeros(n, bool)
    a = int(max(0, group[0].start - reach - line.s0))
    b = int(min(n, group[-1].end + reach - line.s0))
    plain[a:b] = True
    for band in line.bands + line.covers:
        plain[int(max(0, band.start - line.s0 - 1)):int(max(0, band.end - line.s0 + 1))] = False
    return plain


def _relief(rows, height: float) -> np.ndarray:
    """What shows a cable across it: the step at its top edge, the step at
    its bottom edge and the unevenness of its surface, in Lab lightness.
    `rows` are colours from t = -half to half."""
    half = (len(rows) - 1) / 2.0
    t = (np.arange(len(rows)) - half) / max(height, 1.0)
    light = rows[:, 0]

    def mean(lo, hi):
        pick = (t >= lo) & (t <= hi)
        return float(light[pick].mean()) if pick.any() else float(light[int(half)])
    inner = light[np.abs(t) <= 0.4]
    return np.array([mean(-0.95, -0.65) - mean(-0.42, -0.2),
                     mean(0.65, 0.95) - mean(0.2, 0.42),
                     float(np.ptp(inner)) if len(inner) else 0.0])


def _across(view: View, axis: Axis, height: float, line: _Line, plain) -> np.ndarray:
    """The jacket's colours across the cable, from the bare columns."""
    half = int(np.ceil(1.0 * height))
    strip = axis.strip(view.lab, line.s0, line.s0 + len(line.cols), half)
    return np.median(strip[:, plain], axis=1)


def _beside(covers: List[Band], group: List[Band]) -> List[dict]:
    """What is too wide for a stripe and lies wholly to one side of the
    group, such as the foam it is painted next to: its side and its shade."""
    return [{"side": -1 if c.end <= group[0].start else 1, "lab": [float(v) for v in c.lab]}
            for c in covers if c.end <= group[0].start or c.start >= group[-1].end]


def _was_beside(cover: Band, group: List[Band], taught: dict) -> bool:
    """True if `cover` is what lay on that side of the good part's group."""
    return any(b["side"] == was["side"]
               and float(delta_e_2000(np.array(b["lab"]), np.array(was["lab"]))) <= BESIDE_TOL
               for b in _beside([cover], group) for was in taught.get("beside") or [])


def _along_paint(view: View, axis: Axis, bands: List[Band], jacket, paint,
                 height: float, angle: float) -> Optional[Axis]:
    """The line through the middles of the stripes themselves, within
    ANGLE_TOL of the taught `angle`, or None when they don't give one."""
    if len(bands) < 2 or bands[-1].centre - bands[0].centre < 1.2 * height:
        return None
    at, off = [], []
    for b in bands:
        tall, middle = _paint_height(view, axis, [(b.start, b.end)], jacket, paint, height, False)
        if tall >= 0.4 * height and abs(middle) < height:
            at.append(b.centre)
            off.append(middle)
    if len(at) < 2:
        return None
    slope, start = np.polyfit(at, off, 1)
    turned = axis.angle + float(np.degrees(np.arctan(slope)))
    if abs(turned - angle) > ANGLE_TOL:
        return None
    x, y = axis.point(0.0, float(start))
    return Axis(float(x), float(y), turned)


def _outline(view: View, axis: Axis, band: Band, height: float) -> np.ndarray:
    pts = [axis.point(s, t) for s, t in ((band.start, -height / 2), (band.end, -height / 2),
                                         (band.end, height / 2), (band.start, height / 2))]
    return (np.array(pts) + [view.x0, view.y0]).astype(np.float32)


def _crosses(view: View, axis: Axis, height: float, band: Band) -> bool:
    """True if a band carries on past the cable's side in its own colour: a
    finger, a tool or another wire lying over the cable, not paint on it."""
    half = int(np.ceil(1.1 * height)) + 2
    reach = max(6, int(band.width))
    s0 = int(band.start) - 2 * reach
    strip = axis.strip(view.lab, s0, int(band.end) + 2 * reach, half)
    a, b = int(band.start) - s0, int(np.ceil(band.end)) - s0
    out = int(round(0.65 * height)) + 1
    for rows in (strip[:half - out + 1], strip[half + out:]):
        if not len(rows):
            continue
        here = np.median(rows[:, a:b].reshape(-1, 3), axis=0)
        beside = [rows[:, :max(1, a - reach // 2)], rows[:, b + reach // 2:]]
        if (float(delta_e_2000(here, band.lab)) < 14.0
                and all(float(delta_e_2000(here, np.median(o.reshape(-1, 3), axis=0))) > 14.0
                        for o in beside if o.size)):
            return True
    return False


# ── Teaching ────────────────────────────────────────────────────────────────

def _paint_seen(view: View, roi) -> Optional[tuple]:
    """(axis, height, hue) of the coloured paint in the stripes ROI, or
    None when nothing in it has colour."""
    x, y, w, h = roi
    cut = view.lab[y:y + h, x:x + w]
    colour = _chroma(cut)
    peak = float(np.percentile(colour, 97))
    if peak < MIN_CHROMA + 3:
        return None
    strong = cut[colour > 0.7 * peak]
    hues = np.degrees(np.arctan2(strong[:, 2], strong[:, 1])) % 360.0
    votes = np.histogram(hues, 36, (0, 360), weights=_chroma(strong))[0]
    votes = votes + np.roll(votes, 1) + np.roll(votes, -1)
    hue = 10.0 * int(np.argmax(votes)) + 5.0
    colour = _chroma(view.lab)
    all_hues = np.degrees(np.arctan2(view.lab[..., 2], view.lab[..., 1])) % 360.0
    away = np.abs((all_hues - hue + 180.0) % 360.0 - 180.0)
    mask = (colour > max(MIN_CHROMA - 2, 0.45 * peak)) & (away < 35.0)
    blobs = _blobs(mask, int(0.3 * h), roi)
    if not blobs:
        return None
    tallest = max(b[3] for b in blobs)
    blobs = [b for b in blobs if b[3] >= 0.4 * tallest]
    blobs = _joined(blobs, float(h))
    tallest = max(b[3] for b in blobs)
    rows = _rows_of(blobs, 1e9, tallest, 0.0)
    row = max(rows, key=lambda r: sum(b[2] * b[3] for b in r))
    height = float(np.median([b[3] for b in row]))
    return _axis_of(row, height, 0.0), height, hue


def _pattern_seen(view: View, roi) -> Optional[tuple]:
    """(axis, height, jacket) of light and dark bands in the stripes ROI:
    the line along which the rows next to each other alternate alike."""
    x, y, w, h = roi
    half = max(2, h // 2)
    k = max(3, int(0.12 * h))
    best = None
    for angle in np.arange(-ANGLE_TOL, ANGLE_TOL + 0.1, 1.0):
        axis = Axis(x + w / 2.0, y + h / 2.0, float(angle))
        light = axis.strip(view.lab, -(w // 2), w - w // 2, half)[..., 0]
        light = light - np.median(light, axis=1, keepdims=True)
        mean = cv2.blur(light, (1, k))
        noise = cv2.blur((light - mean) ** 2, (1, k)).mean(axis=1)
        t = np.abs(np.arange(len(light)) - half) / half
        score = (mean.var(axis=1) - noise) * (1.0 - 0.5 * t)
        i = int(np.argmax(score))
        if best is None or score[i] > best[0]:
            best = float(score[i]), axis, i - half, light, mean[i]
    if best is None or best[0] < 15.0:
        return None
    _, axis, t, light, shape = best
    # Stripes across the cable hardly tell its angle; what runs along it does
    x, y = axis.point(0.0, t)
    axis = Axis(float(x), float(y), axis.angle)
    axis = Axis(axis.x, axis.y, _level_with_cable(view, axis, 0.4 * h, w / 2))
    light = axis.strip(view.lab, -(w // 2), w - w // 2, half)[..., 0]
    light, t = light - np.median(light, axis=1, keepdims=True), 0
    shape = np.median(light[max(0, half - k // 2):half + k // 2 + 1], axis=0)
    unit = shape - shape.mean()
    rows = light - light.mean(axis=1, keepdims=True)
    match = (rows @ unit) / (np.linalg.norm(rows, axis=1) * np.linalg.norm(unit) + 1e-6)
    alike = cv2.morphologyEx((match > 0.6).astype(np.uint8), cv2.MORPH_CLOSE,
                             np.ones((max(3, int(0.15 * h) | 1), 1), np.uint8)).ravel()
    span = [r for r in _runs(alike) if r[0] <= t + half < r[1]]
    if not span:
        return None
    a, b = span[0]
    x, y = axis.point(0.0, (a + b - 1) / 2.0 - half)
    axis = Axis(float(x), float(y), axis.angle)
    # The ends of the stripes ROI are bare cable
    height = float(b - a)
    ends = axis.strip(view.lab, -(w // 2), w - w // 2, max(1, int(0.35 * height)))
    n = max(2, w // 12)
    jacket = np.median(np.concatenate([ends[:, :n], ends[:, -n:]], axis=1).reshape(-1, 3), axis=0)
    return axis, height, jacket


def _level_with_cable(view: View, axis: Axis, height: float, reach: float,
                      about: float = 0.0, tol: float = ANGLE_TOL) -> float:
    """The cable's angle, within `tol` of `about`, from whatever runs along
    it, an edge or a reflection; one stripe alone doesn't give a direction."""
    half, reach = int(np.ceil(height)), int(reach)
    best = (0.0, axis.angle)
    for angle in np.arange(about - tol, about + tol + 0.1, 0.5):
        light = Axis(axis.x, axis.y, float(angle)).strip(view.lab, -reach, reach, half)[..., 0]
        # Of angles as good as each other, the nearest
        score = float((np.diff(light.mean(axis=1)) ** 2).sum()) * (1 - 0.01 * abs(angle - about))
        if score > best[0]:
            best = score, float(angle)
    return best[1]


def learn(frame: np.ndarray, area, roi, line: Optional[bool] = None) -> dict:
    """What one group looks like on a good part: `area` is the cable ROI and
    `roi` the stripes ROI in it. `line` says whether its stripes are white,
    grey or black; None finds out. Raises ReadError when it can't be read.

    Besides the taught values, the answer has "bands", the stripes found.
    """
    view = View(frame, area, max(10, 2 * int(roi[3])))
    box = tuple(int(v) for v in view.rect(roi))
    if view.dark > 0.98:
        raise ReadError("The picture is too dark. Check the light and the exposure.")
    if view.bright > 0.6:
        raise ReadError("The picture is too bright. Reduce the exposure.")
    seen = None if line else _paint_seen(view, box)
    is_line = seen is None
    if is_line:
        if line is False:
            raise ReadError("No coloured stripes found in the stripes ROI. Draw it round the "
                            "stripes, and check the stripe colour chosen.")
        got = _pattern_seen(view, box)
        if got is None:
            raise ReadError("No stripes found in the stripes ROI. Draw it round the stripes, "
                            "with a little cable either side.")
        axis, height, jacket = got
        paint = None
    else:
        axis, height, hue = seen
        jacket = None
    if height < 5:
        raise ReadError("The cable is only %d px thick in the picture. Move the camera closer "
                        "or use a larger camera size." % height)

    reach = int(max(box[2], 4 * height))
    for _ in range(2):
        s_lo = max(-reach, int(view.area[0] - axis.x))
        s_hi = min(reach, int(view.area[0] + view.area[2] - axis.x))
        if s_hi - s_lo < 8:
            raise ReadError("The cable ROI is too short round the stripes.")
        core = max(1, int(round(CORE * height / 2)))
        strip = axis.strip(view.lab, s_lo, s_hi, core)
        cols = _along(strip)
        inside = slice(max(0, int(box[0] - axis.x - s_lo)),
                       max(1, int(box[0] + box[2] - axis.x - s_lo)))
        near = cols[inside]
        if not is_line:
            # The columns with least of the paint's hue are bare jacket,
            # whatever tint the jacket has itself
            toward = near[:, 1] * np.cos(np.radians(hue)) + near[:, 2] * np.sin(np.radians(hue))
            low, high = np.percentile(toward, [10, 95])
            bare = toward < low + 0.3 * (high - low)
            jacket = np.median(near[bare], axis=0)
            paint = np.median(near[toward > low + 0.7 * (high - low)], axis=0)
        strength = float(np.percentile(_strengths(near, jacket, paint, is_line)[0], 97))
        line_read = _read_line(view, axis, height, s_lo, s_hi, jacket, paint, strength, None,
                               is_line)
        main = [b for b in line_read.bands if b.primary]
        inner = [b for b in main if b.end > box[0] - axis.x and b.start < box[0] + box[2] - axis.x]
        if not inner:
            raise ReadError("No stripes found in the stripes ROI. Draw it round the stripes, "
                            "with a little cable either side.")
        # Paint shows the cable's thickness and middle; take them from it
        height2, off = _paint_height(view, axis, [(b.start, b.end) for b in inner], jacket,
                                     paint, height, is_line)
        if height2 < 4:
            raise ReadError("The stripes don't run across the cable. Check the stripes ROI.")
        x, y = axis.point(0.0, off)
        axis, height = Axis(float(x), float(y), axis.angle), height2
        if is_line or len(inner) < 2 or inner[-1].centre - inner[0].centre < 1.5 * height:
            axis = Axis(axis.x, axis.y, _level_with_cable(view, axis, height, 3 * height))

    width = float(np.median([b.width for b in inner]))
    # Read again now that the stripes' width is known: a mark of another
    # kind among them is then seen for what it is
    line_read = _read_line(view, axis, height, s_lo, s_hi, jacket, paint, strength, width,
                           is_line)
    lo, hi = box[0] - axis.x, box[0] + box[2] - axis.x
    group = [b for b in line_read.bands if b.end > lo and b.start < hi]
    if not group:
        raise ReadError("No stripes found in the stripes ROI. Draw it round the stripes, "
                        "with a little cable either side.")
    if group[0].start < lo - 1 or group[-1].end > hi + 1:
        raise ReadError("The stripes ROI cuts through a stripe. Draw it round the whole group.")
    if group[0].start <= s_lo + 1 or group[-1].end >= s_hi - 1:
        raise ReadError("Leave plain cable on both sides of the stripes in the cable ROI.")
    if any(b.burnt for b in group) and not is_line:
        raise ReadError("The stripes are too bright to show their colour. Reduce the exposure.")
    if any(c.start < group[-1].end and c.end > group[0].start for c in line_read.covers):
        raise ReadError("Something other than stripes and cable is in the stripes ROI. "
                        "Check that nothing lies over the cable.")
    if any(not b.primary for b in group):
        raise ReadError("Stripes of different colours are in this stripes ROI. Draw a group "
                        "for each colour.")
    centres = np.array([b.centre for b in group])
    gaps = np.diff(centres)
    pitch = float(gaps.min()) if len(gaps) else None
    reach_gap = GROUP_GAP * pitch if pitch else 4 * width
    whole = _group_round(line_read.bands, [(b.start, b.end) for b in group], reach_gap)
    if len(whole) != len(group):
        raise ReadError("There is another stripe right beside the stripes ROI. Draw it round "
                        "the whole group.")
    if len(gaps) and gaps.max() > GROUP_GAP * pitch:
        raise ReadError("The stripes are unevenly spaced. Draw a group for each set of stripes, "
                        "and check the light.")
    widths = [b.width for b in group]
    if max(widths) > 1.8 * min(widths) + 1:
        raise ReadError("The stripes found differ too much in width. Check the focus and the "
                        "light; stripes that touch can't be told apart.")
    if _blur(group) > max(1.2 * width, 5.0):
        raise ReadError("The picture is blurred. Check the focus.")

    plain = _plain(line_read, group, 2.5 * width + height)
    if plain.sum() < 3:
        raise ReadError("Leave plain cable on both sides of the stripes.")
    jacket = np.median(line_read.cols[plain], axis=0)
    if _chroma(jacket) > 2 * JACKET_CHROMA:
        raise ReadError("The cable looks coloured, not black or grey. Check the ROIs and the "
                        "white balance.")
    across = _across(view, axis, height, line_read, plain)
    if np.abs(_relief(across, height)).max() < MIN_RELIEF:
        raise ReadError("The stripes can be seen, but nothing shows the cable they are on. "
                        "Improve the light so one side of it, or a reflection along it, shows.")

    # The middle of the group, so its place means the same on every part
    mid = (group[0].start + group[-1].end) / 2.0
    x, y = axis.point(mid, 0.0)
    for b in group:
        b.polygon = _outline(view, axis, b, height)
    labs = np.array([b.lab for b in group])
    paint = np.median(labs, axis=0)
    return {
        "line": is_line, "x": float(x + view.x0), "y": float(y + view.y0),
        "angle": float(axis.angle), "height": float(height), "width": width,
        "pitch": pitch, "span": float(group[-1].end - group[0].start),
        "gaps": gaps.tolist(), "count": len(group), "edge": _blur(group),
        "jacket": jacket.tolist(), "paint": paint.tolist(),
        "strength": float(np.median(_strengths(labs, jacket, paint, is_line)[0])),
        "relief": _relief(across, height).tolist(),
        "paints": labs.tolist(), "bands": group,
        "beside": _beside(line_read.covers, group),
    }


def combine(reads: List[dict]) -> dict:
    """One set of taught values from several pictures of the same part."""
    first = reads[0]
    same = [r for r in reads if r["count"] == first["count"] and r["line"] == first["line"]]
    out = {k: first[k] for k in ("line", "count")}
    for key in ("x", "y", "angle", "height", "width", "span", "edge", "strength"):
        out[key] = round(float(np.median([r[key] for r in same])), 3)
    out["pitch"] = (round(float(np.median([r["pitch"] for r in same])), 3)
                    if first["pitch"] else None)
    for key in ("gaps", "jacket", "relief"):
        out[key] = np.round(np.median([r[key] for r in same], axis=0), 3).tolist()
    # Only what every picture shows there
    out["beside"] = [b for b in first["beside"]
                     if all(any(b["side"] == o["side"] for o in r["beside"]) for r in same)]
    paints = np.concatenate([r["paints"] for r in same])
    paint = np.median(paints, axis=0)
    out["paint"] = np.round(paint, 3).tolist()
    # Room for how much the good part's own stripes differ
    out["hue_tol"] = round(float(np.clip(
        max([_hue_gap(_hue(p), _hue(paint)) for p in paints]) + 8.0,
        25.0 if _chroma(paint) < 25.0 else 13.0, 28.0)), 1)
    out["light_tol"] = round(float(np.clip(
        2 * np.abs(paints[:, 0] - paint[0]).max(), JACKET_LIGHT, 25.0)), 1)
    return out


# ── Judging ─────────────────────────────────────────────────────────────────

def paint_fault(lab, taught: dict, any_shade: Optional[dict] = None) -> Optional[str]:
    """What is wrong with a stripe of shade `lab`, or None if it is painted
    as the good part's are.

    Coloured paint is told by its hue, which stays when the light changes;
    its strength and lightness only have to be of the same order. White,
    grey and black are told by lightness.
    """
    lab, paint = np.asarray(lab, float), np.asarray(taught["paint"], float)
    c, c0 = float(_chroma(lab)), float(_chroma(paint))
    step = lab[0] - paint[0]
    if taught["line"]:
        # Nothing is lighter than white or darker than black
        if (paint[0] > 80 and step > 0) or (paint[0] < 30 and step < 0):
            step = 0.0
        if c > max(JACKET_CHROMA, c0 + 8.0):
            return "has a colour"
        return None if abs(step) <= taught["light_tol"] else "too light" if step > 0 else "too dark"
    if any_shade and c >= any_shade["min_chroma"] and lab[0] >= any_shade["min_l"] \
            and _hue_gap(_hue(lab), any_shade["hue"]) <= any_shade["hue_tol"]:
        return None
    if c < max(0.35 * c0, 8.0):
        return "too pale, %.0f of %.0f" % (c, c0)
    # Where paint is thin the cable shows through and pulls its hue towards
    # the cable's own. Seen from the cable's colour, it is still the same hue
    jacket = np.array([0.0, *taught["jacket"][1:]])
    hue = min(_hue_gap(_hue(lab), _hue(paint)), _hue_gap(_hue(lab - jacket), _hue(paint - jacket)))
    if hue > taught["hue_tol"]:
        return "hue %.0f off, %.0f allowed" % (hue, taught["hue_tol"])
    if c > 2.0 * c0 + 5.0:
        return "too strong, %.0f of %.0f" % (c, c0)
    room = taught["light_tol"] + 7.0
    return None if abs(step) <= room else "%.0f too %s, %.0f allowed" % (
        abs(step), "light" if step > 0 else "dark", room)


def same_paint(lab, taught: dict, any_shade: Optional[dict] = None) -> bool:
    return paint_fault(lab, taught, any_shade) is None


def _dimmed(group, taught: dict) -> bool:
    """True if every stripe has the taught hue but most are lighter or darker
    alike: the light changed, rather than the paint."""
    if taught["line"]:
        return False
    paint = np.asarray(taught["paint"], float)
    steps = np.array([b.lab[0] - paint[0] for b in group])
    return (all(_chroma(b.lab) >= 8.0 and _hue_gap(_hue(b.lab), _hue(paint)) <= taught["hue_tol"]
                for b in group)
            and abs(float(np.median(steps))) > 0.7 * taught["light_tol"])


def _jacket_ok(lab, taught: dict) -> bool:
    ref = np.asarray(taught["jacket"], float)
    step = lab[0] - ref[0]
    if ref[0] < 30 and step < 0:
        step = 0.0      # a black cable in shadow is no less black
    return abs(step) <= JACKET_LIGHT and float(_chroma(lab, ref)) <= JACKET_CHROMA


def _coloured_places(view: View, taught: dict, area) -> List[Tuple[Axis, list]]:
    """Where rows of paint patches lie: of the taught colour first, then of
    any colour, for a part painted wrong; and for coloured paint, of the
    taught colour as strong and light as taught, which leaves out rust or
    brown metal that would run together with it."""
    jacket, paint = np.asarray(taught["jacket"]), np.asarray(taught["paint"])
    height, strength = taught["height"], taught["strength"]
    a, b = view.lab[..., 1] - jacket[1], view.lab[..., 2] - jacket[2]
    u = (paint[1:] - jacket[1:]) / max(np.linalg.norm(paint[1:] - jacket[1:]), 1e-6)
    along, off = a * u[0] + b * u[1], np.abs(-a * u[1] + b * u[0])
    masks = [(along > max(9.0, 0.4 * strength)) & (off < 0.7 * along),
             np.hypot(a, b) > max(MIN_CHROMA, 0.4 * strength),
             (along > max(9.0, 0.6 * strength)) & (off < 0.5 * along)
             & (np.abs(view.lab[..., 0] - paint[0]) < taught["light_tol"] + 7.0)]
    gap = GROUP_GAP * taught["pitch"] if taught["pitch"] else 2 * taught["width"]
    places = []
    for mask in masks:
        blobs = [b for b in _joined(_blobs(mask, int(0.45 * height), area), height)
                 if 0.28 * height <= b[3] <= 1.7 * height
                 and 0.3 * taught["width"] <= b[2] <= max(1.5 * taught["span"],
                                                          3 * taught["width"])]
        rows = _rows_of(blobs, gap, height, taught["angle"])
        # The nearest to a whole group first; a busy bench isn't read forever
        rows.sort(key=lambda r: abs(len(r) - taught["count"]))
        places += [(_axis_of(r, height, taught["angle"]), r) for r in rows[:6]]
    return places


def _pattern_places(view: View, taught: dict, area) -> List[Tuple[Axis, list]]:
    """Where the taught light and dark pattern lies, best first."""
    ax, ay, aw, ah = (int(v) for v in area)
    height, width = taught["height"], taught["width"]
    margin = int(round(max(width, 3)))
    rows = max(3, int(round(CORE * height)))
    starts = np.concatenate([[0.0], np.cumsum(taught["gaps"])])
    span = int(np.ceil(starts[-1] + width)) + 2 * margin
    pattern = np.full((rows, span), taught["jacket"][0], np.float32)
    for s in starts:
        pattern[:, margin + int(round(s)):margin + int(round(s + width))] = taught["paint"][0]
    pattern = cv2.GaussianBlur(pattern, (0, 0), 0.8)
    centre = Axis(ax + aw / 2.0, ay + ah / 2.0)
    found = []
    for tilt in (-3.0, -1.5, 0.0, 1.5, 3.0):
        axis = Axis(centre.x, centre.y, taught["angle"] + tilt)
        s0, half = -(aw // 2), ah // 2
        light = axis.strip(view.lab, s0, s0 + aw, half)[..., 0]
        if light.shape[0] < rows or light.shape[1] < span:
            continue
        score = cv2.matchTemplate(light, pattern, cv2.TM_CCOEFF_NORMED)
        for _ in range(3):
            _, top, _, (c, r) = cv2.minMaxLoc(score)
            if not np.isfinite(top) or top < MIN_PATTERN:
                break
            x, y = axis.point(s0 + c + span / 2.0, r + rows / 2.0 - 0.5 - half)
            found.append((top, Axis(float(x), float(y), axis.angle)))
            score[max(0, r - rows):r + rows, max(0, c - span):c + span] = -1
    found.sort(key=lambda f: -f[0])
    kept: List[tuple] = []
    half_span = (span - 2 * margin) / 2.0
    for _, axis in found:
        if all(abs(axis.x - o.x) > half_span or abs(axis.y - o.y) > height for o, _ in kept):
            axis = Axis(axis.x, axis.y, _level_with_cable(
                view, axis, height, max(half_span, 3 * height), taught["angle"], 4.0))
            kept.append((axis, [(axis.x, axis.y, 2 * half_span, height)]))
    return kept[:4]


def _jacket_here(view: View, taught: dict, axis: Axis, seeds, s_lo: int, s_hi: int):
    """The jacket to tell the bands from: the taught one if it shows between
    the paint or on either side of it, otherwise what does show there, so a
    cable of the wrong colour isn't read as extra stripes."""
    ref = np.asarray(taught["jacket"], float)
    core = max(1, int(round(CORE * taught["height"] / 2)))
    strip = axis.strip(view.lab, s_lo, s_hi, core)
    cols = _along(strip)
    s, side = np.arange(s_lo, s_hi), 2 * taught["width"] + 1
    lo, hi = min(a for a, _ in seeds), max(b for _, b in seeds)
    bare = np.ones(len(s), bool)
    for a, b in seeds:
        bare &= (s < a - 1) | (s > b + 1)
    parts = [bare & (s > lo) & (s < hi), bare & (s >= lo - side) & (s < lo),
             bare & (s > hi) & (s <= hi + side)]
    shades = [np.median(cols[p], axis=0) for p in parts if p.sum() >= 2]
    if not shades or any(_jacket_ok(v, taught) for v in shades):
        return ref
    return np.asarray(shades[0], float)


def _judge_place(view: View, taught: dict, axis: Axis, row, any_shade) -> Optional[Reading]:
    """Read and judge the group at one place, or None if there is none.

    Coloured metal close beside a slanting cable joins the patches of paint
    and tilts the line through them, which then runs off the cable and reads
    the metal as stripes. So a group that doesn't pass is read again along
    its stripes' own middles, and that reading counts if it shows as many
    stripes of the taught paint and less of anything else.
    """
    out = _read_place(view, taught, axis, row, any_shade)
    if out is None or out.status == PASS or taught["line"]:
        return out
    right = [b for b in out.bands if same_paint(b.lab, taught, any_shade)]
    along = _along_paint(view, out.axis, right, out.jacket, taught["paint"], taught["height"],
                         taught["angle"])
    if along is None:
        return out
    seeds = [(along.x + b.centre, along.y, b.width, taught["height"]) for b in right]
    again = _read_place(view, taught, along, seeds, any_shade)
    if again is None:
        return out
    kept = sum(same_paint(b.lab, taught, any_shade) for b in again.bands)
    if kept >= len(right) and len(again.bands) - kept <= len(out.bands) - len(right) \
            and len(again.reasons) <= len(out.reasons):
        return again
    return out


def _read_place(view: View, taught: dict, axis: Axis, row, any_shade) -> Optional[Reading]:
    """One reading for _judge_place, along `axis`."""
    height, width, line = taught["height"], taught["width"], taught["line"]
    gap = GROUP_GAP * taught["pitch"] if taught["pitch"] else 4 * width
    reach = int(taught["span"] + 2 * gap + 3 * height)
    s_lo = max(-reach, int(view.area[0] - axis.x))
    s_hi = min(reach, int(view.area[0] + view.area[2] - axis.x))
    if s_hi - s_lo < 4:
        return None
    seeds = [(b[0] - b[2] / 2 - axis.x, b[0] + b[2] / 2 - axis.x) for b in row]

    jacket = _jacket_here(view, taught, axis, seeds, s_lo, s_hi)
    out = Reading(axis=axis, height=height, jacket=jacket)
    for _ in range(3):
        read = _read_line(view, axis, height, s_lo, s_hi, jacket, taught["paint"],
                          taught["strength"], width, line)
        group = _group_round(read.bands, seeds, gap)
        if not group:
            return None
        # With every stripe painted wrong, their own colour shows their height
        main = [b for b in group if b.primary] or group
        paint = taught["paint"] if main[0].primary else np.median([b.lab for b in main], axis=0)
        tall, off = _paint_height(view, axis, [(b.start, b.end) for b in main], jacket,
                                  paint, height, line)
        if abs(off) > 0.5 and abs(off) < height:
            # Put the line through the middle of the paint, and read again
            x, y = axis.point(0.0, off)
            axis = Axis(float(x), float(y), axis.angle)
        else:
            break
    out.axis, out.height, out.bands = axis, tall or height, group
    for b in group:
        b.polygon = _outline(view, axis, b, out.height)

    # ── Is it on a cable, and can the picture be trusted? ──
    faults, wrong = [], []
    inside = (group[0].start - gap, group[-1].end + gap)
    covers = [c for c in read.covers if not _was_beside(c, group, taught)]
    lying = [b for b in covers + [b for b in group if not same_paint(b.lab, taught, any_shade)]
             if b.start < inside[1] and b.end > inside[0]]
    if any(_crosses(view, axis, height, b) for b in lying):
        faults.append("something lies over the cable at the stripes")
    plain = _plain(read, group, 2 * width + 0.5 * height)
    if plain.sum() < 3:
        faults.append("no plain cable shows beside the stripes")
    else:
        relief = _relief(_across(view, axis, height, read, plain), height)
        out.on_cable = bool(np.abs(relief).max() >= MIN_RELIEF)
        if not out.on_cable:
            faults.append("the stripes' colour shows, but no cable under it")
        # A stripe can sit against a sleeve, so one side of bare cable, or
        # what shows between the stripes, is enough to know the jacket by
        s = np.arange(len(plain)) + read.s0
        parts = [plain & (s < group[0].start), plain & (s > group[-1].end),
                 plain & (s > group[0].start) & (s < group[-1].end)]
        shades = [np.median(read.cols[p], axis=0) for p in parts if p.sum() >= 2]
        if shades:
            out.jacket = min(shades, key=lambda v: abs(v[0] - jacket[0]) + _chroma(v, jacket))
            if not _jacket_ok(out.jacket, taught):
                wrong.append("wrong cable colour")
                # Not the taught jacket, so it may not be a cable at all
                out.on_cable = out.on_cable and float(_chroma(out.jacket)) < 2 * JACKET_CHROMA
    out.odd_height = abs(tall - height) > 0.3 * height
    resized = None
    if abs(tall - height) > max(HEIGHT_TOL * height, 2.0):
        resized = ("the stripes are %.0f px tall, but %.0f px when taught - check the cable, "
                      "and that the camera hasn't moved" % (tall, height))
    if _blur(group) > max(2.0 * taught["edge"], taught["edge"] + 2.0):
        faults.append("the picture is blurred - check the focus and that the cable is still")
    if any(b.burnt for b in group) and not (line and taught["paint"][0] > 80):
        faults.append("the stripes are too bright to show their colour - reduce the exposure")

    # ── Does it match the good part? ──
    n, expected = len(group), taught["count"]
    if n != expected:
        wrong.append("%s stripe: found %d, expected %d"
                     % ("missing" if n < expected else "extra", n, expected))
    off_colour = [i for i, b in enumerate(group, 1) if not same_paint(b.lab, taught, any_shade)]
    if off_colour and _dimmed(group, taught):
        faults.append("the light is not as it was when taught - check the lamp and the exposure")
    elif off_colour:
        wrong.append("wrong colour: " + ", ".join(
            "stripe %d (%s)" % (i, paint_fault(group[i - 1].lab, taught, any_shade))
            for i in off_colour))
    elif n == expected:
        ratio = [b.width / width for b in group]
        slack = 1.5 / width     # reading to whole pixels
        if min(ratio) < WIDTH_RANGE[0] - slack or max(ratio) > WIDTH_RANGE[1] + slack:
            wrong.append("a stripe's width is wrong")
        for got, want in zip(np.diff([b.centre for b in group]), taught["gaps"]):
            if abs(got - want) > PITCH_TOL * want + 1.5:
                wrong.append("the stripes are unevenly spaced")
                break
    if resized:
        # Paint of another hue is wrong whatever its size, and a cable of
        # another part is often another thickness too
        hues = [i for i in off_colour if paint_fault(group[i - 1].lab, taught, any_shade)
                .startswith("hue")]
        (wrong if hues and out.on_cable and not out.odd_height else faults).append(resized)
    out.reasons = faults + wrong
    out.status = UNSURE if faults else FAIL if wrong else PASS
    return out


def _bare_cable(view: View, taught: dict, at: Optional[Axis] = None) -> Reading:
    """No stripes were found: is there a cable without them, or none?

    The cable is looked for where it lay when taught, or round `at`, by its
    jacket's shade and by whichever of its edges or reflection showed then.
    """
    height = taught["height"]
    ref, want = np.asarray(taught["jacket"]), np.asarray(taught["relief"], float)
    axis = at or Axis(taught["x"] - view.x0, taught["y"] - view.y0, taught["angle"])
    reach = int(max(taught["span"], 3 * height) / 2 + height)
    half = int(np.ceil(2.5 * height))
    ax, _, aw, _ = view.area
    s0, s1 = max(-reach, int(ax - axis.x)), min(reach, int(ax + aw - axis.x))
    out = Reading(axis=axis, height=height)
    if s1 - s0 < 4:
        out.reasons = ["no stripes found"]
        return out
    burnt = axis.strip(view.burnt, s0, s1, max(1, int(0.4 * height)))
    if burnt.mean() > 0.3:
        out.reasons = ["a reflection hides the cable at the stripes - check the light"]
        return out
    rows = np.median(axis.strip(view.lab, s0, s1, half), axis=1)
    near = int(np.ceil(1.0 * height))
    unclear = False
    for off in sorted(range(-int(1.4 * height), int(1.4 * height) + 1), key=abs):
        cut = rows[max(0, half + off - near):half + off + near + 1]
        if len(cut) < 2 * near + 1:
            continue
        core = cut[near - int(0.3 * height):near + int(0.3 * height) + 1]
        if not _jacket_ok(np.median(core, axis=0), taught):
            continue
        unclear = True
        got = _relief(cut, height)
        # The same edge, or the same reflection, as on the good part
        shows = (np.abs(want) >= MIN_RELIEF) & (got * want > 0) & (np.abs(got) >= 0.4 * np.abs(want))
        if shows.any():
            out.status, out.on_cable = FAIL, True
            x, y = axis.point(0.0, off)
            out.axis = Axis(float(x), float(y), axis.angle)
            out.reasons = ["missing stripe: found 0, expected %d" % taught["count"]]
            return out
    if unclear:
        out.reasons = ["no stripes found, and it isn't clear whether a cable is there"]
    else:
        out.status = NO_CABLE
        out.reasons = ["no cable detected where it was taught"]
    return out


def _on_another_cable(view: View, taught: dict, axis: Axis) -> bool:
    """True if the stripes at `axis` lie off the line the cable was taught
    on, and a cable shows on each of the two, side by side. One that is only
    bent, or lies a little higher or lower, shows once."""
    height, slope = taught["height"], np.tan(np.radians(taught["angle"]))
    x, y = taught["x"] - view.x0, taught["y"] - view.y0
    if abs(axis.y - y - slope * (axis.x - x)) <= height:
        return False
    own = np.tan(np.radians(axis.angle))
    ax, _, aw, _ = view.area
    for at in (x, axis.x):
        at = float(np.clip(at, ax, ax + aw))
        fixture = _bare_cable(view, taught, Axis(at, y + slope * (at - x), taught["angle"]))
        striped = _bare_cable(view, taught, Axis(at, axis.y + own * (at - axis.x), axis.angle))
        if at == axis.x:
            striped.on_cable, striped.axis = True, axis
        if fixture.on_cable and striped.on_cable \
                and abs(fixture.axis.y - striped.axis.y) > 0.9 * height:
            return True
    return False


def judge(frame: np.ndarray, taught: dict, area, roi=None,
          any_shade: Optional[dict] = None) -> Reading:
    """Compare one picture with the taught group.

    `area` is the cable ROI. The group is looked for all along it, or, given
    the stripes ROI `roi`, only within that.
    """
    height = taught["height"]
    view = View(frame, area, int(np.ceil(1.5 * height)) + 4)
    if view.dark > 0.98:
        return Reading(reasons=["the picture is too dark - check the light and the exposure"])
    if view.bright > 0.6:
        return Reading(reasons=["the picture is too bright - reduce the exposure"])
    look = view.area
    if roi is not None:
        x, _, w, _ = view.rect(roi)
        look = (max(0, int(x)), look[1], int(w), look[3])
    find = _pattern_places if taught["line"] else _coloured_places
    readings: List[Reading] = []

    def right(r: Reading) -> int:
        return sum(same_paint(b.lab, taught, any_shade) for b in r.bands)

    def rank(r: Reading):
        # On a cable, then passing, then showing most of the taught stripes
        return (r.on_cable, r.status == PASS, right(r), -abs(len(r.bands) - taught["count"]))
    for axis, row in find(view, taught, look):
        reading = _judge_place(view, taught, axis, row, any_shade)
        if reading is None or not reading.bands:
            continue
        if roi is not None and not any(
                look[0] <= axis.x + b.centre <= look[0] + look[2] for b in reading.bands):
            continue
        # The same stripes found again, by another search or by their other
        # half: another cable lies at least a cable's thickness away. The
        # better reading counts, not the first: that may be of metal beside
        # the stripes
        spots = [b.polygon.mean(axis=0) for b in reading.bands]
        same = [r for r in readings if any(
            (np.abs(p - b.polygon.mean(axis=0)) < [0.5 * height, 0.9 * height]).all()
            for p in spots for b in r.bands)]
        if any(rank(r) >= rank(reading) for r in same):
            continue
        readings = [r for r in readings if not any(r is s for s in same)] + [reading]
    if not readings:
        return _bare_cable(view, taught)

    readings.sort(key=rank, reverse=True)
    best = readings[0]
    if right(best) < min(2, taught["count"]) and (not best.on_cable or best.odd_height):
        # Specks on the bench, not stripes
        bare = _bare_cable(view, taught)
        if bare.status != UNSURE:
            return bare
    # A second set of the same stripes on a cable: an extra group on this
    # one, or a spare cable in the ROI. Either way the part can't pass.
    if best.on_cable and roi is None:
        for r in readings[1:]:
            if not r.on_cable or r.odd_height or right(r) < min(2, taught["count"]):
                continue        # a hose or a mark on the bench
            dx, dy = r.axis.x - best.axis.x, r.axis.y - best.axis.y
            level = dy - np.tan(np.radians(best.axis.angle)) * dx
            if abs(level) <= 0.6 * height + 0.05 * abs(dx):
                if best.status != UNSURE:
                    best.status = FAIL
                best.bands = sorted(best.bands + r.bands, key=lambda b: b.polygon[0, 0])
                best.reasons.append("extra stripes further along the cable")
            else:
                best.status = UNSURE
                best.reasons.insert(0, "another cable with the same stripes is in the cable ROI - "
                                       "clear the fixture, or draw the ROI clear of it")
            break
    if best.status == PASS and roi is None and _on_another_cable(view, taught, best.axis):
        # Whole and right, but a spare must not pass for a part without stripes
        best.status = UNSURE
        best.reasons.append("the stripes are on another cable than the one in the fixture - "
                            "clear it away, or draw the ROI clear of it")
    return best
