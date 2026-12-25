"""Find the foam (P2, P3) of a part taught with a box round its foam.

The foam and the cable are told apart by their surfaces, learnt from the good
part. At every place along and across the cable's line these are measured:

* in the rows the cable itself fills: how light it is, how much that varies
  across it (a glossy cable has a bright line along it) and how grainy it is.
  What lies behind the part has no say there;
* in the rows between the cable's outline and the foam's, above and below:
  how light and how grainy it is. Past the foam that is the bench, which may
  look like anything, so there it can only speak for the foam;
* how strong an edge there is on both sides at once, as far apart as the foam
  is thick.

Each place then scores as foam and as cable, against being neither, and the
part is read from the cap on as cable, foam, cable: of all the lines it could
run along, bending a little, and all the places the foam could start and end on
them, the ones that score the most together. The line is found here and not
taken from the cable's outline, which past the foam can be that of a slot
behind it. And the cable either side holds the foam to the cable: the bench
beside it can look much like foam, but has no cable at its ends.

No single column decides: a mark, a reflection or a slot behind the cable
costs a little and moves nothing. Nor does it matter how far from its taught
place the foam lies, or how long it is: that is what is being measured.

When teaching, the surfaces aren't known yet. They are first taken from the
middle of the box and from the cable past it, the foam is found with them, and
they are taken again from the foam found.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .boundary_detector import AxialProfiles
from .config import DetectionSettings

# The features, in this order
INNER_LIGHT, INNER_SPREAD, INNER_GRAIN, TOP_LIGHT, BOTTOM_LIGHT, RING_GRAIN, OUTLINE = range(7)
INNER = (INNER_LIGHT, INNER_SPREAD, INNER_GRAIN)
# Rows of the cable read, and rows between the cable's outline and the foam's,
# as shares of the foam's half-thickness. Not of the cable's: a glossy cable's
# bright line can be measured for the cable
INNER_BAND = 0.25
RING_FROM, RING_TO = 0.5, 0.85
# A feature varies from part to part by at least this share of its value, and
# this many grey levels
LEAST_SHARE = np.array([0.18, 0.35, 0.35, 0.25, 0.25, 0.35, 0.4])
LEAST_LEVELS = np.array([5.0, 3.0, 1.0, 7.0, 7.0, 1.0, 1.5])
# No feature counts for more than one this many spreads off would
MOST_OFF = 3.0
# What the features beside the cable count for in finding the line. The cable
# has only its own to show, and a bench a little like foam in all of them mustn't
# outdo it. On the line found they count in full, to place the foam's ends
BESIDE_WEIGHT = 0.35
# How many spreads off what is neither foam nor cable is taken to be
OTHER_OFF = 1.8
# Light from this much dimmer to this much brighter than when taught
GAINS = np.geomspace(0.4, 2.5, 9)
GAIN_COST = 0.15    # score per column, for each doubling
# A light is right if the cable and the foam fit at least this well in it, per
# column; the real part scores 1.5 to 5
LEAST_FIT = 1.0
# Slopes of the foam against the cable's straight line
SLOPES = np.linspace(-0.09, 0.09, 13)
# Columns read at a time: to tell the light, and to find the line
COARSE_STEP, STEP = 6, 3
# What the line pays for each pixel it moves across (a cable bends, but can't
# step aside), and for each it starts off
# the cap's end by, past the first few
MOVE_COST = 6.0
START_OFF, START_COST = 5, 10.0
# How far either side of a foam's end its look is compared with the taught one's,
# and how far off the end may be looked for, as shares of its half-thickness
FACE_REACH, FACE_WINDOW = 0.7, 0.6
# ...and only where the foam is told from the cable there by a step this many
# times what either varies by: a foam as grey as its cable has none, only grain
FACE_STEP = 3.0
# A foam found scores at least this much per column, and looks like foam in
# all this share of its columns
LEAST_SCORE = 0.8
LEAST_FOAM_SHARE = 0.75
# How far past the box drawn round it a foam being taught may reach, as a
# share of its half-thickness
PAST_BOX = 1.0


@dataclass
class Found:
    start: float
    end: float
    centre_t: float     # its centre line's place across the axis, at its middle
    half: float
    score: float        # how much like the foam taught, per column
    model: dict         # as given, or as learnt when teaching


class _Maps:
    """The features at every place (row = the centre of the part, column)."""

    def __init__(self, strip: np.ndarray, half: float):
        img = strip.astype(np.float32)
        smooth = cv2.GaussianBlur(img, (0, 0), 0.7)
        fine = np.abs(cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)) / 8.0
        # Read over a few columns: grain is a matter of an area, not a point
        g = max(5, int(round(0.4 * half)) | 1)
        fine = cv2.blur(np.minimum(fine, 25.0), (g, 1))
        light = cv2.blur(img, (3, 1))
        b = max(1, int(round(INNER_BAND * half)))
        r0 = max(b + 1, int(round(RING_FROM * half)))
        r1 = max(r0 + 1, int(round(RING_TO * half)))
        mean, sq = self._rows(light, -b, b), self._rows(light * light, -b, b)
        # The weaker of the two sides; a pixel or two off is no matter
        edge = np.minimum(np.abs(cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)) / 8.0, 25.0)
        edge = cv2.blur(cv2.dilate(edge, np.ones((5, 1), np.uint8)), (g, 1))
        d = int(round(half))
        self.values = np.stack([
            mean, np.sqrt(np.maximum(sq - mean * mean, 0.0)), self._rows(fine, -b, b),
            self._rows(light, -r1, -r0), self._rows(light, r0, r1),
            0.5 * (self._rows(fine, -r1, -r0) + self._rows(fine, r0, r1)),
            np.minimum(self._rows(edge, -d, -d), self._rows(edge, d, d))])
        self.shape = img.shape
        self.half = half

    @staticmethod
    def _rows(img: np.ndarray, a: int, b: int) -> np.ndarray:
        """For every row, the mean of the rows ``a`` to ``b`` below it."""
        n = b - a + 1
        reach = max(abs(a), abs(b)) + 1
        padded = cv2.copyMakeBorder(img, reach, reach, 0, 0, cv2.BORDER_REPLICATE)
        total = np.vstack([np.zeros((1, img.shape[1])), np.cumsum(padded, axis=0, dtype=np.float64)])
        first = np.arange(img.shape[0]) + reach + a
        return ((total[first + n] - total[first]) / n).astype(np.float32)

    def along(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """The features at the places given: (features, places)."""
        return self.values[:, np.clip(np.round(rows).astype(int), 0, self.shape[0] - 1), cols]


@dataclass
class _Reading:
    score: float
    start: int          # the foam's first column, and the one after its last
    end: int
    rows: np.ndarray    # the part's centre row at each column from ``lo`` on
    lo: int
    gain: float

    def at(self, cols) -> np.ndarray:
        return self.rows[np.asarray(cols) - self.lo]


def _surface(values: np.ndarray) -> tuple[list[float], list[float]]:
    """(median, spread) of each feature over some columns."""
    mid = np.median(values, axis=1)
    spread = 1.4826 * np.median(np.abs(values - mid[:, None]), axis=1)
    return [round(float(v), 2) for v in mid], [round(float(v), 2) for v in spread]


def _likeness(values: np.ndarray, surface, features, gain: float, beside: float = 1.0) -> np.ndarray:
    """How much each place looks like ``surface``, over what is neither."""
    mid, spread = surface
    score = np.zeros(values.shape[1:], np.float32)
    for k in features:
        s = np.hypot(max(LEAST_SHARE[k] * mid[k], LEAST_LEVELS[k]), spread[k])
        z = (values[k] / gain - mid[k]) / s
        weight = 1.0 if k in INNER else beside
        score += weight * (0.5 * OTHER_OFF ** 2 - np.minimum(0.5 * z * z, 0.5 * MOST_OFF ** 2))
    return score


def _read(maps: _Maps, model: dict, lo: int, hi: int, row0: float, gain: float, step: int) -> _Reading | None:
    """The best reading of the columns ``lo``..``hi`` as cable, foam, cable,
    the cable coming out of the cap at about the row ``row0``."""
    cols = np.arange(lo, hi, step)
    if len(cols) < 8:
        return None
    values = maps.values[:, :, cols]
    cable = step * _likeness(values, model["cable"], INNER, gain)
    foam = step * _likeness(values, model["foam"], range(len(values)), gain, BESIDE_WEIGHT)
    n_rows, n = cable.shape
    here = np.stack([cable, foam, cable])       # what each of the three is, there
    best = np.full((3, n_rows), -np.inf)
    off = np.maximum(np.abs(np.arange(n_rows) - row0) - START_OFF, 0.0)
    best[0] = here[0, :, 0] - START_COST * off
    came = np.zeros((n, 3, n_rows), np.int8)    # 0..2: from a row above, the same, below; +3: from the part before
    above, below = np.full((3, n_rows), -np.inf), np.full((3, n_rows), -np.inf)
    for x in range(1, n):
        above[:, 1:] = best[:, :-1] - MOVE_COST
        below[:, :-1] = best[:, 1:] - MOVE_COST
        # The first of the best, in the order above, same, below
        stay = np.maximum(above, best)
        move = (best > above).astype(np.int8)
        move[below > stay] = 2
        np.maximum(stay, below, out=stay)
        # From the cable to the foam, or from that to the cable past it
        turned = stay[1:] < stay[:-1]
        came[x] = move
        came[x, 1:][turned] = move[:-1][turned] + 3
        stay[1:] = np.maximum(stay[1:], stay[:-1])
        best = stay + here[:, :, x]
    row, part = int(np.argmax(best[2])), 2
    score = float(best[2, row])
    if not np.isfinite(score):
        return None
    rows, parts = np.empty(n, int), np.empty(n, int)
    for x in range(n - 1, -1, -1):
        rows[x], parts[x] = row, part
        c = int(came[x, part, row])
        if c >= 3:
            part, c = part - 1, c - 3
        row += c - 1
    is_foam = np.nonzero(parts == 1)[0]
    if part != 0 and parts[0] != 0 or not len(is_foam):
        return None
    line = np.interp(np.arange(lo, hi), cols, rows)
    return _Reading(score, int(cols[is_foam[0]]), int(min(hi, cols[is_foam[-1]] + step)), line, lo, gain)


def _place(maps: _Maps, model: dict, read: _Reading, hi: int) -> _Reading:
    """``read`` with the foam on a straight line of its own, its ends to the column."""
    s, e = read.start, read.end
    cols = np.arange(s, e)
    if len(cols) >= 12:
        rows = read.at(cols)
        m, b = np.polyfit(cols, rows, 1)
        read.rows[s - read.lo: e - read.lo] = m * cols + b
        reach = int(round(maps.half))
        a, z = max(read.lo, s - reach), min(hi, e + reach)
        read.rows[a - read.lo: s - read.lo] = m * np.arange(a, s) + b
        read.rows[e - read.lo: z - read.lo] = m * np.arange(e, z) + b
        near = np.arange(a, z)
        values = maps.along(read.at(near), near)
        more = (_likeness(values, model["foam"], range(len(values)), read.gain)
                - _likeness(values, model["cable"], INNER, read.gain))
        total = np.concatenate([[0.0], np.cumsum(more)])
        low = np.minimum.accumulate(total)
        last = int(np.argmax(total - low))
        first = int(np.argmin(total[:last + 1]))
        read.start, read.end = int(a + first), int(a + last)
    return read


def _search(maps: _Maps, model: dict, lo: int, hi: int, row0: float, gains=None) -> _Reading | None:
    """The best reading, in whichever light of ``gains`` it is the best."""
    gain = 1.0
    if gains is not None:
        tried: dict[int, float] = {}

        def fit(i: int) -> float:
            if not 0 <= i < len(gains):
                return -np.inf
            if i not in tried:
                r = _read(maps, model, lo, hi, row0, gains[i], COARSE_STEP)
                tried[i] = -np.inf if r is None else \
                    r.score - GAIN_COST * abs(np.log2(gains[i])) * (hi - lo)
            return tried[i]

        # From the light it was taught in, brighter or dimmer while that fits
        # better: the light is nearly always about the same
        i = int(np.argmin(np.abs(np.log(gains))))
        while max(fit(i - 1), fit(i + 1)) > fit(i):
            i += 1 if fit(i + 1) > fit(i - 1) else -1
        if fit(i) < LEAST_FIT * (hi - lo):
            # Nothing like the part in any light near that: try them all
            i = max(range(len(gains)), key=fit)
        if not np.isfinite(fit(i)):
            return None
        gain = gains[i]
    read = _read(maps, model, lo, hi, row0, gain, STEP)
    return None if read is None else _place(maps, model, read, hi)


def _outline(strip: np.ndarray, zero: int, box, w: float) -> tuple[float, float, float] | None:
    """(centre t, slope, half-thickness) of the foam in the box drawn round
    it: the clearest pair of edges along it, one each side of the cable and
    both thicker than it, near enough to parallel to it."""
    lo, hi, t0, t1 = box
    a, b = int(np.ceil(lo + 0.2 * (hi - lo))), int(np.floor(hi - 0.2 * (hi - lo)))
    a, b = max(0, a), min(strip.shape[1], b)
    if b - a < 5:
        return None
    gy = np.abs(cv2.Sobel(cv2.GaussianBlur(strip[:, a:b].astype(np.float32), (0, 0), 1.0),
                          cv2.CV_32F, 0, 1, ksize=3) / 8.0)
    cols = np.arange(b - a)
    pad = 0.2 * (t1 - t0)
    first, last = max(1, int(zero + t0 - pad)), min(strip.shape[0] - 2, int(np.ceil(zero + t1 + pad)))
    rows = np.arange(first, last + 1)
    best = None
    for slope in SLOPES:
        at = np.clip(rows[:, None] + np.round(slope * (cols - 0.5 * (b - a))).astype(int)[None, :],
                     0, strip.shape[0] - 1)
        # Part of an outline may be hidden, against a slot as dark as it
        g = np.minimum(gy[at, cols[None, :]], 20.0)
        g = 0.5 * (np.median(g, axis=1) + g.mean(axis=1))
        peaks = [i for i in range(1, len(rows) - 1) if g[i] >= g[i - 1] and g[i] >= g[i + 1]]
        for i in peaks:
            for j in peaks:
                half, centre = 0.5 * (rows[j] - rows[i]), 0.5 * (rows[i] + rows[j]) - zero
                if half < 1.25 * w or abs(centre - 0.5 * (t0 + t1)) > 0.6 * half:
                    continue
                if 2 * half > 1.15 * (t1 - t0):
                    continue
                value = min(g[i], g[j]) + 0.25 * max(g[i], g[j])
                if best is None or value > best[0]:
                    best = (value, centre, slope, half)
    return None if best is None else best[1:]


def _faces(strip: np.ndarray, read: _Reading, half: float) -> tuple[float, float]:
    """The foam's two ends, each on its end face: the strongest change along
    the cable near where the surface changes, over the foam's whole thickness."""
    img = cv2.GaussianBlur(strip.astype(np.float32), (0, 0), 0.7)
    change = np.minimum(np.abs(cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)) / 8.0, 40.0)
    n = strip.shape[1]
    h = int(round(0.8 * half))
    rows = np.full(n, read.rows[0])
    rows[read.lo: read.lo + len(read.rows)] = read.rows
    at = np.clip(np.round(rows).astype(int)[None, :] + np.arange(-h, h + 1)[:, None], 0, strip.shape[0] - 1)
    g = change[at, np.arange(n)[None, :]].mean(axis=0)
    window = max(3, int(round(0.45 * half)))
    out = []
    for pos in (read.start - 0.5, read.end - 0.5):
        i = np.arange(max(1, int(np.floor(pos - window))), min(n - 1, int(np.ceil(pos + window)) + 1))
        near = g[i] * np.exp(-0.5 * ((i - pos) / (0.6 * window)) ** 2)
        j = int(i[int(np.argmax(near))])
        usual = float(np.median(g[max(0, j - 4 * window): j + 4 * window]))
        if g[j] < 1.5 * usual or not (g[j] >= g[j - 1] and g[j] >= g[j + 1]):
            out.append(pos)
            continue
        bow = g[j - 1] - 2 * g[j] + g[j + 1]
        out.append(j + (float(np.clip(0.5 * (g[j - 1] - g[j + 1]) / bow, -0.5, 0.5)) if bow else 0.0))
    return out[0], out[1]


def _face_curves(maps: _Maps, read: _Reading, at: float) -> np.ndarray:
    """What the cable's rows look like along the part, about the place ``at``."""
    reach = int(round(FACE_REACH * maps.half))
    cols = np.clip(at + np.arange(-reach, reach + 1), 0, maps.shape[1] - 1)
    left = np.floor(cols).astype(int)
    right = np.minimum(left + 1, maps.shape[1] - 1)
    rows = read.rows[np.clip(left - read.lo, 0, len(read.rows) - 1)]
    share = cols - left
    values = maps.along(rows, left) * (1 - share) + maps.along(rows, right) * share
    return values[[INNER_LIGHT, INNER_SPREAD]] / read.gain


def _plain_step(curves: np.ndarray) -> bool:
    """True if one of an end's curves steps plainly from cable to foam."""
    n = curves.shape[1] // 3
    a, b = curves[:, :n], curves[:, -n:]
    varies = np.maximum(a.std(axis=1), b.std(axis=1)) + 2.0
    return bool(np.any(np.abs(a.mean(axis=1) - b.mean(axis=1)) >= FACE_STEP * varies))


def _taught_faces(maps: _Maps, read: _Reading, curves) -> tuple[float, float]:
    """The foam's two ends, each where the change from cable to foam looks
    most as it did on the part taught. Near a foam's end there can be other
    edges as strong (its slanted cut, a ring on the cable), and which of them
    is the strongest changes with the light."""
    out = []
    window = int(round(FACE_WINDOW * maps.half))
    for pos, curve in zip((read.start - 0.5, read.end - 0.5), curves):
        curve = np.asarray(curve, float)
        off = [float(np.abs(_face_curves(maps, read, pos + d) - curve).mean()) for d in range(-window, window + 1)]
        i = int(np.argmin(off))
        if 0 < i < len(off) - 1:
            bow = off[i - 1] - 2 * off[i] + off[i + 1]
            pos += i - window + (float(np.clip(0.5 * (off[i - 1] - off[i + 1]) / bow, -0.5, 0.5)) if bow else 0.0)
        out.append(pos)
    return out[0], out[1]


def _checked(maps: _Maps, p: AxialProfiles, read: _Reading | None, model: dict, cfg: DetectionSettings,
             lo: int, hi: int) -> Found | None:
    """The foam as read, or None when it isn't plainly foam or runs out of view."""
    if read is None:
        return None
    s, e, margin = read.start, read.end, cfg.edge_margin_px
    # Shorter than half its thickness it is a mark on the cable, not a foam
    if e - s < max(cfg.min_segment_px, maps.half) or s < lo or e >= hi - margin:
        return None
    cols = np.arange(s, e)
    values = maps.along(read.at(cols), cols)
    foam = _likeness(values, model["foam"], range(len(values)), read.gain)
    if foam.mean() < LEAST_SCORE or float(np.mean(foam > 0)) < LEAST_FOAM_SHARE:
        return None
    if model.get("faces"):
        start, end = _taught_faces(maps, read, model["faces"])
    else:
        start, end = _faces(p.strip_straight, read, maps.half)
        curves = [np.round(_face_curves(maps, read, x), 1) for x in (start, end)]
        if all(_plain_step(c) for c in curves):
            model = dict(model, faces=[c.tolist() for c in curves])
    centre = float(read.at(int(0.5 * (s + e)))) - p.straight_half
    return Found(start, end, centre, maps.half, float(foam.mean()), model)


def _cable_row(p: AxialProfiles, s: float) -> float:
    """The row the cable's traced line is on at ``s``: right near the cap."""
    return p.straight_half + (0.0 if p.bend is None else float(np.interp(s, np.arange(len(p.bend)), p.bend)))


def find_foam(p: AxialProfiles, model: dict, s_from: float, cfg: DetectionSettings) -> Found | None:
    """The taught foam, wherever along the cable past ``s_from`` it lies."""
    lo, hi = max(0, int(np.ceil(s_from))), p.strip_straight.shape[1]
    maps = _Maps(p.strip_straight, model["half"])
    read = _search(maps, model, lo, hi, _cable_row(p, lo + 5), GAINS)
    return _checked(maps, p, read, model, cfg, lo, hi)


def teach_foam(p: AxialProfiles, box: tuple[float, float, float, float], w: float, s_from: float,
               cfg: DetectionSettings) -> Found | None:
    """The foam in the box drawn round it (first s, last s, top t, bottom t),
    and its surface and the cable's, to find it by on the line."""
    outline = _outline(p.strip_straight, p.straight_half, box, w)
    if outline is None:
        return None
    centre, slope, half = outline
    b0, b1 = box[0], box[1]
    lo, hi = max(0, int(np.ceil(s_from))), p.strip_straight.shape[1]
    maps = _Maps(p.strip_straight, half)
    # At first: the middle of the box, on its outline's line, and the cable
    # between the cap and the box, where its traced line is right
    away = 0.15 * (b1 - b0)     # the box may be drawn a little inside the foam
    foam = np.arange(int(np.ceil(b0 + 0.25 * (b1 - b0))), int(np.floor(b1 - 0.25 * (b1 - b0))))
    foam_rows = p.straight_half + centre + slope * (foam - 0.5 * (b0 + b1))
    cable = np.arange(lo, max(lo, int(b0 - away)))
    cable = cable[-int(8 * half):]
    if len(cable) < 10:
        cable = np.arange(min(hi, int(b1 + away)), min(hi, int(b1 + away + 8 * half)))
    cable_rows = np.array([_cable_row(p, s) for s in cable])
    read = None
    for _ in range(4):
        if len(foam) < 5 or len(cable) < 5:
            return None
        model = {"foam": _surface(maps.along(foam_rows, foam)), "cable": _surface(maps.along(cable_rows, cable)),
                 "half": round(float(half), 1)}
        last, read = read, _search(maps, model, lo, hi, _cable_row(p, lo + 5))
        if read is None:
            return None
        s, e = read.start, read.end
        if last is not None and abs(last.start - s) <= 1 and abs(last.end - e) <= 1:
            break
        inside, beside = int(0.08 * (e - s)), int(round(0.5 * half))
        foam = np.arange(s + inside, e - inside)
        cable = np.concatenate([np.arange(max(lo, s - int(8 * half)), max(lo, s - beside)),
                                np.arange(min(hi, e + beside), min(hi, e + int(8 * half)))])
        foam_rows, cable_rows = read.at(foam), read.at(cable)
    found = _checked(maps, p, read, model, cfg, lo, hi)
    if found is None or found.start < b0 - PAST_BOX * half or found.end > b1 + PAST_BOX * half:
        return None
    # Something short inside the box isn't what it was drawn round
    return found if found.end - found.start >= 0.4 * (b1 - b0) else None
