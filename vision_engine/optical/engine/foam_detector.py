"""Locate the foam sleeve (P2 = foam start, P3 = foam end) along the axis.

The foam is markedly thicker than the conduit it sits on and usually has a
rough, textured surface. The per-column foam score is led by the width
relative to the conduit (so it does not depend on absolute grey levels or on
the image scale) and supported by the texture.

The conduit width is not known in advance: a long visible inner wire, or the
cap, can be the most common width in the ROI. The foam is the one section
that is flanked by the conduit, which continues after it, so each width level
found in the profile is tried as the conduit, thinnest first, and the first
one that gives a foam candidate followed by conduit of that width is kept.

Where a box was drawn round the foam when the part was taught, the foam is
found by its look in that box instead (see foam_in_box): what lies behind
the cable can make its width look like the foam's well past the foam.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .boundary_detector import (STRAIGHT_EXTRA, AxialProfiles, _face_peak, close_gaps, fill_gaps, nan_median_filter,
                                refine_end_face, refine_step, remove_short, runs, smooth, step_contrast)
from .component_detector import DetectionError
from .config import DetectionSettings


@dataclass
class FoamCandidate:
    start: float  # P2, strip column (sub-pixel)
    end: float  # P3
    strength: float
    contrast_start: float
    contrast_end: float
    conduit_after: bool  # conduit of the base width visible after the foam
    conduit_before: bool  # ... and before it (absent when the cap adjoins the foam)
    # Columns that look like the foam, its outline seen or not; None when its
    # ends come from the width profile alone
    seen: np.ndarray | None = None
    width: float = 0.0  # its half-width, px
    support: int = 0  # columns its look was taken from (see match_look)
    spread: float = float("inf")  # how far those columns differ from its look, grey levels
    # Found by its look in a taught box (see foam_in_box): its centre line's
    # offset from the straight axis, where P2 and P3 lie; else None
    centre_t: float | None = None
    # ...and its look there: the darkest and lightest tenth of its rows
    look: list[float] | None = None
    # ...and its grain, when its ends were found by that (see _ends_by_grain)
    grain: float | None = None


@dataclass
class FoamAnalysis:
    score: np.ndarray
    threshold: float
    conduit_half_width: float
    texture_base: float
    candidates: list[FoamCandidate]  # best first


def width_levels(p: AxialProfiles) -> list[float]:
    """Distinct silhouette half-widths along the strip (histogram modes), thinnest first."""
    hw = p.half_width[p.valid & ~np.isnan(p.half_width)]
    if len(hw) < 5:
        raise DetectionError("Component silhouette is not visible enough to measure.")
    lo, hi = float(hw.min()), float(hw.max())
    bins = np.arange(lo - 0.25, hi + 0.75, 0.5)
    hist, edges = np.histogram(hw, bins)
    hs = smooth(hist.astype(float), 3)
    centres = (edges[:-1] + edges[1:]) / 2
    min_mass = max(3.0, 0.03 * len(hw))
    levels = []
    for i in range(len(hs)):
        left = hs[i - 1] if i > 0 else -1
        right = hs[i + 1] if i + 1 < len(hs) else -1
        if hs[i] >= left and hs[i] > right:
            near = np.abs(hw - centres[i]) <= max(1.0, 0.15 * centres[i])
            if near.sum() >= min_mass:
                levels.append(float(np.median(hw[near])))
    levels = sorted(set(round(v, 2) for v in levels))
    return levels or [float(np.percentile(hw, 25))]


def conduit_run_after(p: AxialProfiles, pos: float, w_base: float, cfg: DetectionSettings) -> int:
    """Length (px) of the conduit of width ``w_base`` that continues after
    ``pos``, starting within ``max_gap_px`` and bridging gaps up to that long."""
    start = int(np.ceil(pos)) + 1
    if start >= p.length:
        return 0
    ok = p.valid[start:] & ~np.isnan(p.half_width[start:])
    hw = np.nan_to_num(p.half_width[start:])
    cond = close_gaps(ok & (hw >= 0.75 * w_base) & (hw <= 1.25 * w_base), cfg.max_gap_px)
    first = [(s, e) for s, e in runs(cond) if s <= cfg.max_gap_px]
    return int(first[0][1] - first[0][0]) if first else 0


def _conduit_beside(p: AxialProfiles, pos: float, w_base: float, cfg: DetectionSettings, after: bool) -> bool:
    """Is conduit of width ``w_base`` visible just after (or before) ``pos``?"""
    need = max(6, int(round(3 * w_base)))
    reach = cfg.max_gap_px + 3 * need
    if after:
        start = int(np.ceil(pos)) + 1
        stop = min(p.length, start + reach)
    else:
        stop = int(np.floor(pos))
        start = max(0, stop - reach)
    if stop - start < need:
        return False
    ok = p.valid[start:stop] & ~np.isnan(p.half_width[start:stop])
    hw = np.nan_to_num(p.half_width[start:stop])
    cond = ok & (hw >= 0.75 * w_base) & (hw <= 1.25 * w_base)
    cond = close_gaps(cond, 2)
    return any(e - s >= need for s, e in runs(cond))


def _line_after(p: AxialProfiles, pos: float, w_base: float, cfg: DetectionSettings) -> bool:
    """Does a line no thicker than the conduit run on after ``pos`` for most
    of the stretch _conduit_beside looks at? Over a dark background the
    conduit shows only as the shine along it, its width measured in places."""
    need = max(6, int(round(3 * w_base)))
    start = int(np.ceil(pos)) + 1
    stop = min(p.length, start + cfg.max_gap_px + 3 * need)
    if stop - start < need:
        return False
    ok = p.valid[start:stop] & ~np.isnan(p.half_width[start:stop])
    hw = np.nan_to_num(p.half_width[start:stop])
    thin = p.present[start:stop] & (~ok | (hw <= 1.25 * w_base))
    return float(thin.mean()) >= LINE_AFTER_FRACTION


# How much of the stretch after a foam that line must cover
LINE_AFTER_FRACTION = 0.6
# A thick section can hold more than one width (the conduit leading into the
# foam, the foam itself): it is matched on the thickest that covers this many
# conduit half-widths of it
PLATEAU_MIN_WIDTHS = 3.0


def _thickest(p: AxialProfiles, s: int, e: int, w_base: float, cfg: DetectionSettings) -> float | None:
    """The thickest width a thick section from ``s`` to ``e`` holds along a
    good stretch of it, thicker than the conduit by the foam's ratio; None
    when there is none to tell apart.

    The conduit leading into the foam can measure thicker than the conduit
    elsewhere and merge with it into one section; where the foam's width is
    hidden along much of it, the section's median is the conduit's."""
    ok = p.valid[s:e] & ~np.isnan(p.half_width[s:e])
    hw = p.half_width[s:e][ok]
    least = max(cfg.min_segment_px, int(round(PLATEAU_MIN_WIDTHS * w_base)))
    if len(hw) < least:
        return None
    bins = np.arange(float(hw.min()) - 0.25, float(hw.max()) + 0.75, 0.5)
    hist, edges = np.histogram(hw, bins)
    hs = smooth(hist.astype(float), 3)
    centres = (edges[:-1] + edges[1:]) / 2
    found = []
    for i in range(len(hs)):
        left = hs[i - 1] if i > 0 else -1
        right = hs[i + 1] if i + 1 < len(hs) else -1
        if hs[i] >= left and hs[i] > right and centres[i] >= cfg.foam_width_ratio * w_base:
            near = np.abs(hw / centres[i] - 1.0) <= LOOK_WIDTH_TOLERANCE
            if near.sum() >= least:
                level = float(np.median(hw[near]))
                if all(abs(level / f - 1.0) > LOOK_WIDTH_TOLERANCE for f in found):
                    found.append(level)
    return max(found) if found else None


def _analyse(p: AxialProfiles, cfg: DetectionSettings, w_base: float, after: float | None = None,
             taught: bool = False) -> FoamAnalysis:
    """The foam candidates with ``w_base`` as the conduit's half-width.
    ``taught``: the foam is chosen by where it was taught (see pick), so
    candidates that overlap are all kept for that to choose from."""
    ok = p.valid & ~np.isnan(p.half_width)
    t_base = float(np.percentile(p.texture[ok], 40)) + 1e-3
    gap = max(3, int(round(2 * w_base)))
    # Short stretches without a silhouette inside the foam (glare, a dark
    # background behind it) take the width of their neighbours.
    hw = fill_gaps(np.where(ok, p.half_width, np.nan), gap)
    hw = fill_gaps(hw, cfg.max_gap_px, bridgeable=~p.present, max_rel_step=0.35)
    hw = np.where(np.isnan(hw), w_base, hw)
    w_term = np.clip((hw / w_base - 1.0) / (cfg.foam_width_ratio - 1.0), 0, 3.0)
    t_term = np.clip((p.texture / t_base - 1.0) / (cfg.foam_texture_ratio - 1.0), 0, 1.5)
    # Texture only strengthens a section that is already thicker than the
    # conduit: on its own it also fires on labels, marks and edge clutter.
    score = smooth(w_term + 0.5 * t_term * np.minimum(w_term, 1.0), 3)
    thr = 0.75 + (0.5 - float(np.clip(cfg.sensitivity, 0, 1))) * 0.5

    mask = score >= thr
    if after is not None:
        # A located cap: nothing before its tail is foam, and what looks thick
        # between cap and foam (bands, fixtures) must not join them.
        mask[: max(0, int(np.floor(after)))] = False
    mask = close_gaps(mask, gap)
    mask = remove_short(mask, cfg.min_segment_px)
    win = max(4, int(round(2 * w_base)))
    cands = []
    for s, e in runs(mask):
        if s <= cfg.edge_margin_px or e >= p.length - cfg.edge_margin_px:
            continue  # touches the ROI end: not the whole foam
        start0 = refine_step(score, s - 0.5, win, rising=True)
        end0 = refine_step(score, e - 0.5, win, rising=False)
        face_win = max(3, int(round(0.5 * w_base)))
        r_ref = _thickest(p, s, e, w_base, cfg)
        r_foam = float(np.median(hw[s:e])) if r_ref is None else r_ref
        start, _ = refine_end_face(p, start0, w_base, r_foam, face_win)
        end, _ = refine_end_face(p, end0, w_base, r_foam, face_win)
        look_ends = match_look(p, start, end, w_base, r_ref)
        seen, support, spread = None, 0, float("inf")
        if look_ends is not None:
            # The foam reaches as far as it looks like foam, whatever the
            # background does to its width there (a shadow, a dark slot)
            o_start, o_end, seen, support, spread = look_ends
            start, _ = refine_end_face(p, o_start, w_base, r_foam, face_win)
            end, _ = refine_end_face(p, o_end, w_base, r_foam, face_win)
            if abs(start - o_start) > 2 * face_win:
                start = o_start
            if abs(end - o_end) > 2 * face_win:
                end = o_end
            look, moved = None, (False, False)
        else:
            start, end, look, moved = check_ends(p, start, end, w_base)
        if end - start < cfg.min_segment_px:
            continue
        if any(abs(c.start - start) < win and abs(c.end - end) < win for c in cands):
            continue    # the same foam, reached from another piece of it
        span = max(3, min(int(round(0.5 * (end - start))), 2 * win))
        # A moved end may have no width step: rate it on what moved it, and
        # an end found by the foam's look on where the look changes.
        sig_s = look if moved[0] and look is not None else score
        sig_e = look if moved[1] and look is not None else score
        if seen is not None:
            sig_s = sig_e = smooth(seen.astype(float), 3)
        a, b = max(0, int(np.ceil(start))), min(p.length, int(np.floor(end)) + 1)
        conduit_after = _conduit_beside(p, end, w_base, cfg, after=True)
        if not conduit_after and seen is not None:
            conduit_after = _line_after(p, end, w_base, cfg)
        cands.append(FoamCandidate(
            start=start, end=end,
            strength=float(score[a:b].sum()) if r_ref is not None else float(score[s:e].sum()),
            contrast_start=step_contrast(sig_s, start, span, rising=True),
            contrast_end=step_contrast(sig_e, end, span, rising=False),
            conduit_after=conduit_after,
            conduit_before=_conduit_beside(p, start, w_base, cfg, after=False),
            seen=seen,
            width=r_foam,
            support=support,
            spread=spread,
        ))
    if not taught:
        cands = _one_each(cands)
    # A small fraction of the strongest section is a blip (a fitting, a mark,
    # a fixture edge), not a foam, however clean its surroundings look.
    if cands:
        top = max(c.strength for c in cands)
        cands = [c for c in cands if c.strength >= 0.2 * top]
    # The foam sits on the conduit, which continues after it (always) and
    # before it (unless the cap adjoins the foam directly).
    cands.sort(key=lambda c: (c.conduit_after, c.conduit_before, c.strength), reverse=True)
    return FoamAnalysis(score, thr, w_base, t_base, cands)


# The stretch the foam's look is taken from: its width within this fraction
LOOK_WIDTH_TOLERANCE = 0.2
# Rows compared, as a fraction of the foam's radius about its centre: inside
# its outline, so what lies behind the part plays no part
LOOK_BAND = 0.85
# A column may be this fraction of the foam's radius off the straight axis
# (a sagging cable) and still be compared at the foam's centre
LOOK_SHIFT = 0.25
# A column is foam when its difference from the foam's look is within this
# many times the foam's own (its texture), or this many grey levels above it
LOOK_RATIO = 4.0
LOOK_MARGIN = 12.0


def _one_each(cands: list[FoamCandidate]) -> list[FoamCandidate]:
    """One candidate for each stretch of the part. The foam's width is seen
    in pieces, and each piece matched on its own look reaches over much the
    same stretch. Of two that overlap by most of the shorter:

    * one much thinner than the other is a piece inside it (the foam's shine,
      its texture where its outline is hidden), and the thicker is kept;
    * else the one whose look was taken from more columns, unless its look
      varies far more along them (the foam is one even cylinder; a fixture
      behind the cable is not).
    """
    def better(c, d):
        if min(c.width, d.width) < THIN_PIECE * max(c.width, d.width):
            return c.width > d.width
        if c.spread > UNEVEN * d.spread or d.spread > UNEVEN * c.spread:
            return c.spread < d.spread
        return (c.support, c.end - c.start) > (d.support, d.end - d.start)

    kept = []
    for c in sorted(cands, key=lambda c: c.start):
        for i, d in enumerate(kept):
            overlap = min(c.end, d.end) - max(c.start, d.start)
            if overlap > 0.5 * min(c.end - c.start, d.end - d.start):
                if better(c, d):
                    kept[i] = c
                break
        else:
            kept.append(c)
    return kept


# A section under this fraction of another's width, inside it, is a piece of it
THIN_PIECE = 0.6
# A look this many times as uneven as another's is not the foam's
UNEVEN = 2.0


def match_look(p: AxialProfiles, start: float, end: float, w_base: float,
               r_ref: float | None = None) -> tuple[float, float, np.ndarray] | None:
    """Where the foam found between ``start`` and ``end`` really begins and ends.

    Its width needs both of its edges, and what lies behind the part can hide
    one of them for most of the foam: the foam's own shadow below it, a dark
    slot above it. Across its width, though, the foam looks the same all
    along: lit from the same side, with the same texture. Its cross-section
    is taken from the stretch where its width is clear, and the foam is every
    column next to it, on either side, whose cross-section matches it; the
    conduit, or the background beyond its ends, does not. The comparison is
    made on the straight axis, so a traced centre line that strays off the
    part where its width is not seen does not move it.

    ``r_ref``: the width of the section to match, when it holds more than
    one (see _plateaus); by default the median of its width.

    Returns (start, end, the columns that matched, the number of columns its
    look was taken from, how far those differ from it), or None when the
    candidate has no stretch of clear foam width to take its look from.
    """
    a, b = int(np.ceil(start)), int(np.floor(end))
    if b - a < 8:
        return None
    ok = p.valid & ~np.isnan(p.half_width)
    hw = np.nan_to_num(p.half_width)
    if r_ref is not None:
        r_foam = r_ref
    else:
        r_foam = float(np.median(hw[a:b][ok[a:b]])) if ok[a:b].any() else 0.0
    if r_foam <= 1.25 * w_base:
        return None
    core = ok & (np.abs(hw / r_foam - 1.0) <= LOOK_WIDTH_TOLERANCE)
    core[:a] = False
    core[b:] = False
    idx = np.nonzero(core)[0]
    if len(idx) < max(5, int(round(w_base))):
        return None
    strip = p.strip_straight
    c0, n_rows = p.half_height, strip.shape[0]
    h = int(LOOK_BAND * r_foam)
    shift = max(2, int(round(LOOK_SHIFT * r_foam)))
    shift = min(shift, c0 - h, n_rows - 1 - c0 - h)
    if shift < 0:
        return None
    shifts = range(-shift, shift + 1)

    def diff(template):
        """Mean absolute difference of each column from ``template``, at the
        shift that fits it best, and that shift."""
        best = np.full(p.length, np.inf, np.float32)
        at = np.zeros(p.length, int)
        for k in shifts:
            d = np.abs(strip[c0 + k - h: c0 + k + h + 1] - template[:, None]).mean(axis=0)
            better = d < best
            best[better], at[better] = d[better], k
        return best, at

    # The foam's cross-section, from its clear stretch, each column at its own centre
    _, at = diff(np.median(strip[c0 - h: c0 + h + 1, idx], axis=1))
    rows = np.arange(-h, h + 1)[:, None]
    template = np.median(strip[c0 + at[idx][None, :] + rows, idx[None, :]], axis=1)
    d, _ = diff(template)
    d = nan_median_filter(d, 5)
    ref = float(np.median(d[idx]))
    foam = d <= max(LOOK_RATIO * ref, ref + LOOK_MARGIN)
    foam = close_gaps(foam, max(3, int(round(0.5 * r_foam))))
    for s0, e0 in runs(foam):
        if s0 <= idx[len(idx) // 2] < e0:
            seen = np.zeros(p.length, bool)
            seen[s0:e0] = True
            return s0 - 0.5, e0 - 0.5, seen, len(idx), ref
    return None


# A foam end moves inwards past the conduit, or past a part of another
# lightness (L* units), found within this many conduit widths of it.
END_CHECK_WIDTHS = 3.0
LIGHTNESS_STEP = 25.0


def check_ends(p: AxialProfiles, start: float, end: float,
               w_base: float) -> tuple[float, float, np.ndarray | None, tuple[bool, bool]]:
    """Move a foam candidate's ends inwards past what is clearly not foam.

    The width profile is disturbed by what lies behind the part, and the foam
    mask bridges short gaps, so a candidate can begin with a stretch that is
    not foam:

    * a dark gap between fixture blocks makes the conduit look thick for a few
      columns, followed by plain conduit and then the foam: a stretch measuring
      conduit width near an end means the foam starts after it;
    * a bright bar with a dark gap beside it makes the conduit's silhouette as
      wide as the foam's right up to the foam: on the centre line the part
      itself is seen there, and a light foam differs from a black conduit by
      far more than glare or shading changes the foam's own lightness.

    Returns (start, end, signal to rate a moved end on or None, (start moved, end moved)).
    """
    a, b = int(np.ceil(start)), int(np.floor(end))
    n = b - a
    if n < 8:
        return start, end, None, (False, False)
    reach = max(3, int(round(END_CHECK_WIDTHS * w_base)))
    ok = p.valid & ~np.isnan(p.half_width)
    hw = np.nan_to_num(p.half_width)
    conduit = remove_short(ok & (np.abs(hw / w_base - 1.0) <= 0.2), 3)
    k = max(3, int(round(w_base)) | 1)
    look = None
    other = np.zeros(p.length, bool)
    if p.core_lightness is not None:
        look = nan_median_filter(p.core_lightness, k)
        m0, m1 = a + int(0.3 * n), b - int(0.3 * n)
        lf = float(np.median(look[m0:m1]))
        mid_w = float(np.median(hw[m0:m1][ok[m0:m1]])) if ok[m0:m1].any() else 0.0
        foam_w = ok & (np.abs(hw / mid_w - 1.0) <= 0.25) if mid_w > 0 else np.zeros(p.length, bool)
        other = (np.abs(look - lf) > LIGHTNESS_STEP) & ~foam_w
    not_foam = conduit | other
    # Walk in from each end while non-foam columns keep turning up within
    # ``reach`` of each other.
    moved = [False, False]
    j = a
    while True:
        hit = np.nonzero(not_foam[j:min(b, j + reach)])[0]
        if not hit.size:
            break
        j += int(hit[-1]) + 1
    if j > a:
        start, moved[0] = j - 0.5, True
    j = b
    while True:
        lo = max(a, j - reach)
        hit = np.nonzero(not_foam[lo:j + 1])[0]
        if not hit.size:
            break
        j = lo + int(hit[0]) - 1
    if j < b:
        end, moved[1] = j + 0.5, True
    if start >= end:
        return float(a), float(b), None, (False, False)
    # An end moved past plain conduit has a width step there; one moved by
    # lightness is rated on the change of what the part is.
    signal = None
    if (other[a:b + 1].any()) and look is not None:
        signal = smooth((~not_foam).astype(float), 3)
    return start, end, signal, (moved[0], moved[1])


def first_after(cands: list[FoamCandidate], pos: float, w_base: float) -> FoamCandidate | None:
    """The first foam that starts after ``pos`` (a located cap's tail).

    A section that runs straight into a thicker one (within that one's
    diameter) leads into it, as a stretch of thicker conduit leads into the
    foam, and is passed over for it.
    """
    after = sorted((c for c in cands if c.start >= pos - 2 * w_base), key=lambda c: c.start)
    for c in after:
        thicker = (1.0 + LOOK_WIDTH_TOLERANCE) * c.width
        if not any(d.start > c.start + 1 and d.width > thicker and d.start - c.end <= 2 * d.width
                   for d in after):
            return c
    return after[0] if after else None


# What a candidate's length outside the taught foam counts against its
# length inside it, when it is matched to where the foam was taught
HINT_OUTSIDE_WEIGHT = 0.5


def pick(cands: list[FoamCandidate], after: float | None, w_base: float,
         hint: tuple[float, float] | None = None) -> FoamCandidate | None:
    """The foam among ``cands``: with ``hint`` (where the foam was taught,
    from P2 to P3 along the axis), the candidate that lies most on it, or
    None when none does; else the first after a located cap's tail ``after``
    (see first_after), or the best.

    The hint only tells which thick stretch is the foam, not how long it is:
    a foam shorter or longer than the one taught (a bad part, or the same
    part number with another foam) lies on it as well and is measured as it
    is. Only how far a candidate reaches outside the taught foam counts
    against it, half as much as what lies on it, so that a thick stretch
    the foam has merged with (conduit, a fitting) loses to the foam alone,
    and one that lies off the foam never matches."""
    if hint is not None:
        lo, hi = hint

        def fit(c):
            on = min(c.end, hi) - max(c.start, lo)
            if on <= 0:
                return -np.inf
            return on - HINT_OUTSIDE_WEIGHT * ((c.end - c.start) - on)
        on_it = [c for c in cands if fit(c) > 0]
        if not on_it:
            return None
        best = max(on_it, key=fit)
        # A piece of the foam can lie on the taught stretch better than the
        # whole of a foam longer than taught: of the candidates on the same
        # stretch at the foam's width, the one whose look was taken from the
        # most columns is the whole foam.
        same = [c for c in on_it
                if min(c.end, best.end) - max(c.start, best.start)
                > 0.5 * min(c.end - c.start, best.end - best.start)]
        # what is much thinner than the thickest there is a piece inside it
        # (its shine, its texture where its outline is hidden)
        thickest = max(c.width for c in same)
        same = [c for c in same if c.width >= THIN_PIECE * thickest]
        return max(same, key=lambda c: (c.support, fit(c)))
    if after is None:
        return cands[0] if cands else None
    return first_after(cands, after, w_base)


# The rows compared, as a fraction of the foam's half-thickness about its
# centre, and how far, in pixels, a column may lie off that centre
BOX_LOOK_BAND = 0.5
BOX_LOOK_SAG = 2
# Of the rows compared in a column, the darkest and the lightest tenth
BOX_LOOK_PERCENTILES = (10.0, 90.0)
# A column is foam when it differs from the foam's look by at most this many
# times the foam's own variation, or this many grey levels more
BOX_LOOK_RATIO = 3.0
BOX_LOOK_MARGIN = 15.0
# ...and, judged against what lies past its ends, at most this many times
BOX_LOOK_FAR = 12.0
# A column plainly isn't foam this many times as far from its look as the
# foam's own variation, when there is too little else along the cable to
# go by (and BOX_LOOK_MARGIN grey levels more)
BOX_LOOK_PLAIN = 6.0


# A foam found differs from the taught foam's thickness by at most this
# fraction, and from its look as _looks_taught allows
TAUGHT_HALF_TOL = 0.2
# Places across the cable tried for the taught foam
MAX_OUTLINES = 8
# How far the foam's centre may lie off its middle's at either end, as a share
# of its half-thickness
STRAIGHT_TOL = 0.5
TAUGHT_LIGHT = 2.0
TAUGHT_SHADE_TOL = 0.2
# Grey levels added to both before comparing them, so a dark foam's look
# isn't compared on a few levels of noise
LOOK_FLOOR = 10.0
# How far, as a fraction of the box's middle half, the foam found may fall
# short of covering it
MIDDLE_SLACK = 0.05
# The box's middle half varies along it by at most this fraction of how far
# the rest of the cable looks from it
MIDDLE_UNEVEN = 0.25
# Each end is put on the strongest change along the cable within this
# fraction of the foam's half-thickness of where its look changes, if that
# is this many times the changes round it
FACE_WINDOW = 0.5
FACE_OVER_BASE = 1.5
# A foam's ends are found by its grain (see _ends_by_grain) when that is at
# least GRAIN_LEAST grey levels per pixel and GRAIN_OVER_CABLE times the
# cable's, read over GRAIN_BAND of the cable's thickness. A smooth black foam
# is 2 to 4 times as grainy as its cable, a grey grainy one 5 to 14 times. A
# part taught by its grain needs less of both (GRAIN_AS_TAUGHT), for pictures
# softer or darker than the taught one.
GRAIN_LEAST = 3.0
GRAIN_OVER_CABLE = 4.0
GRAIN_AS_TAUGHT = (1.0, 2.5)
GRAIN_BAND = 0.7
# The change at the foam's end face, over its grain, that is no grain itself
FACE_OVER_GRAIN = 2.5
# How far past the box drawn round it a taught foam may end, as a share of its
# half-thickness: the box is drawn a little past both ends
BOX_ENDS_TOL = 0.25
# The foam's outline is at least this many times as strong an edge as the
# median across the rows searched for it
OUTLINE_OVER_TEXTURE = 1.5


def _outline_in_box(strip: np.ndarray, c0: int, a: int, b: int, t0: float,
                    t1: float, taught_half: float | None = None) -> list[tuple[float, float]]:
    """(centre t, half-thickness) of the foam across the box, from its top
    and bottom outlines along the box's middle columns ``a``..``b``; the
    clearest first, none when two aren't seen. With ``taught_half`` only
    outlines as far apart as the taught foam's, looked for further off the
    box: the box is kept from the cable's straight line, and where that runs
    depends on how the cable happens to bend. The outlines are the two strongest edges across
    the cable at least half the box's height apart, in the box or a little
    past it: the box is drawn round the foam, if not exactly."""
    n_rows = strip.shape[0]
    gy = np.abs(cv2.Sobel(cv2.GaussianBlur(strip[:, a:b], (0, 0), 1.0), cv2.CV_32F, 0, 1, ksize=3) / 8.0)
    g = np.median(gy, axis=1)
    pad = 0.15 * (t1 - t0) if not taught_half else max(0.15 * (t1 - t0), STRAIGHT_EXTRA)
    r0 = max(1, int(np.floor(c0 + t0 - pad)))
    r1 = min(n_rows - 2, int(np.ceil(c0 + t1 + pad)))
    peaks = [r for r in range(r0, r1 + 1) if g[r] >= g[r - 1] and g[r] >= g[r + 1]]
    apart = 0.5 * (t1 - t0)
    pairs = [(min(g[i], g[j]), i, j) for i in peaks for j in peaks if j - i >= apart
             and (not taught_half or abs(0.5 * (j - i) / taught_half - 1.0) <= TAUGHT_HALF_TOL)]
    # Each a clear edge, above the foam's own texture and shading and what
    # lies either side of it
    least = OUTLINE_OVER_TEXTURE * float(np.median(g[r0:r1 + 1]))
    pairs = sorted((p for p in pairs if p[0] >= least), reverse=True)
    outlines = [(0.5 * (i + j) - c0, 0.5 * (j - i)) for _, i, j in pairs]
    if not taught_half:
        return outlines[:1]
    # One for each place across the cable, the nearest to the taught foam's
    # thickness: a slot's edges make many pairs hardly apart
    places: list[tuple[float, float]] = []
    for c, half in sorted(outlines, key=lambda o: abs(o[1] - taught_half)):
        if all(abs(c - q) > 0.15 * taught_half for q, _ in places):
            places.append((c, half))
    return places[:MAX_OUTLINES]


def _looks_taught(look: np.ndarray, taught: list) -> bool:
    """True if a foam's look (its darkest and lightest tenth) is the taught
    foam's, in light that may be brighter or dimmer than at teach: its
    lightest as bright within TAUGHT_LIGHT times, and its darkest the same
    share of that within TAUGHT_SHADE_TOL. A plain cable over a light bench
    has a lightest as bright as foam, but its darkest is the black cable."""
    dark, light = (float(v) + LOOK_FLOOR for v in look)
    t_dark, t_light = (float(v) + LOOK_FLOOR for v in taught)
    if not 1.0 / TAUGHT_LIGHT <= light / t_light <= TAUGHT_LIGHT:
        return False
    return abs(dark / light - t_dark / t_light) <= TAUGHT_SHADE_TOL


def foam_in_box(p: AxialProfiles, box: tuple[float, float, float, float], w_base: float,
                cfg: DetectionSettings, taught: dict | None = None) -> FoamCandidate | None:
    """The foam where it was taught, found by how it looks, or None.

    ``box``: the taught foam box along the straight axis, (first s, last s,
    top t, bottom t), drawn round the foam a little past both its ends.

    The foam's width needs both of its outlines, and what lies behind the
    cable can hide one of them well past the foam: a black slot in the bench
    with the black cable along its edge measures as thick as the foam. Its
    look doesn't change, though: the middle half of the box is foam on every
    good part, so the foam's look is taken from there, on each picture.
    Compared on the darkest and the lightest of the box's middle rows, the
    foam differs from all round it: a thin black cable over a bench as light
    as the foam shows in its darkest rows, a black slot in all of them.

    Each end is where the look changes from the foam's to what lies past
    it, put on the strongest change along the cable in the foam's rows.

    ``taught``: the foam as found on the good part taught (its ``look`` and
    ``half`` thickness). A box
    without the foam in it, or with something else, can be just as even (a
    plain stretch of cable over the bench); what's found there is the foam
    only if it looks and measures like the taught foam.
    """
    strip = p.strip_straight
    if strip is None:
        return None
    lo, hi, t0, t1 = box
    a, b = int(np.ceil(lo + 0.25 * (hi - lo))), int(np.floor(hi - 0.25 * (hi - lo)))
    if b - a < 5:
        return None
    for outline in _outline_in_box(strip, p.straight_half, a, b, t0, t1, (taught or {}).get("half")):
        found = _foam_in_outline(p, box, outline, a, b, w_base, cfg, taught)
        if found is not None:
            return found
    return None


def _ends_by_grain(strip: np.ndarray, rc: int, half: float, w_base: float, a: int, b: int, lo: float,
                   hi: float, least: tuple[float, float]) -> tuple[float, float, float] | None:
    """(start, end, grain) of the foam from its grainy surface, or None when
    it isn't clearly grainier than the cable.

    A foam as grey as its cable can't be told from it by brightness, but its
    surface changes all along it and a cable's doesn't. Only the rows the
    cable itself fills past the foam (``w_base``, its half-width) are read,
    so the bench beside it, grainy or not, has no say. ``rc``: the foam's
    centre row; ``a``..``b``: columns that are foam; ``lo``..``hi``: its box;
    ``least``: the grain it has to have, and how many times the cable's.
    """
    n = strip.shape[1]
    band = max(2, int(min(GRAIN_BAND * w_base, 0.6 * half)))
    rows = strip[max(0, rc - band): rc + band + 1]
    raw = np.abs(cv2.Sobel(rows, cv2.CV_32F, 1, 0, ksize=3) / 8.0).mean(axis=0)
    size = max(5, int(round(0.4 * half)) | 1)
    level = cv2.blur(raw.reshape(1, -1).astype(np.float32), (size, 1), borderType=cv2.BORDER_REPLICATE).ravel()
    # Medians: stripes and what the lamp or a bar behind the cable does to it
    # are a few columns among many
    foam = float(np.median(level[a:b]))
    reach = max(4, int(round(half)))
    past = np.concatenate([level[max(0, int(lo) - 6 * reach): max(0, int(lo) - reach)],
                           level[min(n, int(hi) + reach): min(n, int(hi) + 6 * reach)]])
    if len(past) < 5:
        return None
    cable = float(np.median(past))
    if foam < least[0] or foam < least[1] * cable:
        return None
    # Halfway on a log scale: grain varies by its own size along the foam
    grainy = close_gaps(level > np.sqrt(foam * max(cable, 0.5)), size)
    mid = (a + b) // 2
    run = next(((s0, e0) for s0, e0 in runs(grainy) if s0 <= mid < e0), None)
    if run is None:
        return None
    side = max(4, int(round(0.4 * half)))
    capped = np.minimum(raw, 1.5 * foam)    # one strong edge is not grain
    total = np.concatenate([[0.0], np.cumsum(capped)])
    face = cv2.GaussianBlur(raw.reshape(1, -1).astype(np.float32), (0, 0), 0.7).ravel()
    ends = []
    for at, sign in ((run[0], 1.0), (run[1], -1.0)):
        # Where the grain on one side differs most from that on the other
        x = np.arange(max(side, at - size), min(n - side, at + size + 1))
        if len(x) == 0:
            return None
        step = sign * ((total[x + side] - total[x]) - (total[x] - total[x - side]))
        at = int(x[int(np.argmax(step))])
        # and there on its end face, if that shows. The cable can end in a
        # dark line a few pixels before it: the foam's own is the stronger
        near = max(3, int(round(0.3 * half)))
        i0, i1 = max(1, at - near), min(n - 2, at + near)
        j = i0 + int(np.argmax(face[i0:i1 + 1]))
        ends.append(float(j) if face[j] >= FACE_OVER_GRAIN * foam else at - 0.5)
    return ends[0], ends[1], round(foam, 2)


def _foam_in_outline(p: AxialProfiles, box, outline: tuple[float, float], a: int, b: int, w_base: float,
                     cfg: DetectionSettings, taught: dict | None) -> FoamCandidate | None:
    """foam_in_box, for the foam's outline across the box (its centre and
    half-thickness) along the box's middle columns ``a``..``b``."""
    strip = p.strip_straight
    n_rows, n = strip.shape
    lo, hi = box[:2]
    centre, half = outline
    # Rows well inside its outline, the same on every part whatever lies
    # behind the foam
    h = max(2, int(BOX_LOOK_BAND * half))
    rc = int(round(p.straight_half + centre))

    def look(k):
        r0, r1 = rc + k - h, rc + k + h + 1
        if r0 < 0 or r1 > n_rows:
            return None
        return np.percentile(strip[r0:r1], BOX_LOOK_PERCENTILES, axis=0)

    looks = {k: look(k) for k in range(-BOX_LOOK_SAG, BOX_LOOK_SAG + 1)}
    looks = {k: v for k, v in looks.items() if v is not None}
    if 0 not in looks:
        return None
    def unlike(cols: slice) -> np.ndarray | None:
        """How far each column looks from the median of ``cols``, each a
        little off the foam's centre for a cable that sags; no more, or the
        rows compared could slide off a thin cable and miss it."""
        if cols.stop - cols.start < 3:
            return None
        ref = np.median(looks[0][:, cols], axis=1)
        d = np.full(n, np.inf, np.float32)
        for v in looks.values():
            d = np.minimum(d, np.abs(v - ref[:, None]).max(axis=0))
        return nan_median_filter(d, 5)

    reach = max(4, int(round(half)))
    diff = unlike(slice(a, b))
    own = float(np.median(diff[a:b]))
    # What lies past each end of the foam, taken from the nearest columns
    # either side that plainly aren't foam: a column is foam if it looks
    # more like the foam than like those. The light can fall off along the
    # foam, so how far it may differ from the middle's look isn't fixed; but
    # plain cable, or a slot behind it, looks much more like what lies past
    # the ends. The foam needn't lie where it was taught to the pixel, so
    # those columns aren't taken at the box's ends.
    # (halfway from the foam's look to what lies along the rest of the cable)
    rest = np.ones(n, bool)
    rest[max(0, int(np.floor(lo)) - reach): int(np.ceil(hi)) + reach + 1] = False
    rest &= np.isfinite(diff)
    elsewhere = float(np.median(diff[rest])) if rest.sum() >= 5 else BOX_LOOK_PLAIN * own
    plainly_not = diff > max(0.5 * (own + elsewhere), own + BOX_LOOK_MARGIN)
    foam_look = np.median(looks[0][:, a:b], axis=1)
    if taught and taught.get("look") is not None and not _looks_taught(foam_look, taught["look"]):
        return None     # doesn't look like the taught foam
    slack = int(np.ceil(MIDDLE_SLACK * (b - a)))
    # When teaching, by its grain where that is plain; on the line, the way
    # it was taught. A part taught before grain was kept has none on record,
    # and is not judged by it: marks on a bare cable could pass for grain
    grain = None
    if not taught:
        grain = _ends_by_grain(strip, rc, half, w_base, a, b, lo, hi, (GRAIN_LEAST, GRAIN_OVER_CABLE))
    elif taught.get("grain"):
        grain = _ends_by_grain(strip, rc, half, w_base, a, b, lo, hi, GRAIN_AS_TAUGHT)
        if grain is None:
            return None     # the taught foam is grainy, and this isn't
    if grain is not None:
        start, end, level = grain
        s0, e0 = max(0, int(np.ceil(start))), min(n, int(np.floor(end)) + 1)
        if s0 <= cfg.edge_margin_px or e0 >= n - cfg.edge_margin_px:
            return None     # runs out of the inspection area: not the whole foam
    else:
        level = None
        if plainly_not[a + slack:b - slack].any() or own > MIDDLE_UNEVEN * elsewhere:
            # The foam is one even cylinder: a box's middle half that doesn't
            # look the same all along, or hardly more like itself than like the
            # rest of the cable, isn't all foam, and its look not the foam's
            return None
        # (stretches at least the foam's half-thickness long: the foam's own
        # darker end can pass for a few columns)
        plain_runs = [(s0, e0) for s0, e0 in runs(plainly_not) if e0 - s0 >= max(3, reach)]
        mid = (a + b) // 2
        before = [r for r in plain_runs if r[1] <= mid]
        after = [r for r in plain_runs if r[0] > mid]
        past = []
        if before:
            e0 = before[-1][1]
            past.append(unlike(slice(max(before[-1][0], e0 - reach), e0)))
        if after:
            s0 = after[0][0]
            past.append(unlike(slice(s0, min(after[0][1], s0 + reach))))
        past = [d for d in past if d is not None]
        if past:
            margin = np.minimum.reduce([d - diff for d in past])
            # Nor anything unlike the foam and those both, by far
            margin = np.minimum(margin, BOX_LOOK_FAR * max(own, 1.0) - diff)
        else:
            margin = max(BOX_LOOK_RATIO * own, own + BOX_LOOK_MARGIN) - diff
        is_foam = close_gaps(margin > 0, max(3, int(0.5 * half)))
        run = next(((s0, e0) for s0, e0 in runs(is_foam) if s0 <= mid < e0), None)
        if run is None:
            return None
        s0, e0 = run
        if s0 <= cfg.edge_margin_px or e0 >= n - cfg.edge_margin_px:
            return None     # runs out of the inspection area: not the whole foam

        def crossing(i: int, j: int) -> float:
            """Where the margin falls to nothing, between column i (foam) and j."""
            m0, m1 = float(margin[i]), float(margin[j])
            f = 0.5 if not (np.isfinite(m0) and np.isfinite(m1)) or m0 == m1 else \
                float(np.clip(m0 / (m0 - m1), 0, 1))
            return i + (j - i) * f

        start, end = crossing(s0, s0 - 1), crossing(e0 - 1, e0)
        # On the strongest change along the cable in the foam's rows near there.
        # The nearest isn't always the end: a foam's end is ragged, and where
        # the cable goes into it there can be two changes a few pixels apart,
        # the cable's end and the foam's; the nearer of the two would change
        # with how the part lies, the stronger doesn't.
        rows = strip[max(0, rc - h): rc + h + 1]
        gx = np.abs(cv2.Sobel(cv2.GaussianBlur(rows, (0, 0), 0.7), cv2.CV_32F, 1, 0, ksize=3) / 8.0).mean(axis=0)
        window = max(3, int(round(FACE_WINDOW * half)))
        ends = []
        for pos in (start, end):
            i0, i1 = max(1, int(np.floor(pos - window))), min(n - 2, int(np.ceil(pos + window)))
            if i1 <= i0:
                ends.append(pos)
                continue
            j = i0 + int(np.argmax(gx[i0:i1 + 1]))
            y0, y1, y2 = float(gx[j - 1]), float(gx[j]), float(gx[j + 1])
            base = float(np.median(gx[max(0, i0 - 3 * window): i1 + 3 * window])) + 1e-6
            if y1 < FACE_OVER_BASE * base or not (y1 >= y0 and y1 >= y2):
                ends.append(pos)    # no clear end face: where the look changes
                continue
            denom = y0 - 2 * y1 + y2
            ends.append(j + (float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)) if denom else 0.0))
        start, end = ends
    if start > a + slack or end < b - slack:
        # Its look was taken from the box's middle half, which this isn't
        # all of: the foam lies too far from where it was taught to be told
        # by that look
        return None
    if end - start < cfg.min_segment_px:
        return None
    if not taught and (start < lo - BOX_ENDS_TOL * half or end > hi + BOX_ENDS_TOL * half):
        return None     # the box was drawn past both ends of the foam
    if taught and taught.get("half"):
        # A straight cylinder: its outline is as thick and as high at both
        # ends as in the middle. A patch of the bench that looks like foam
        # isn't, nor is the foam's edge where the cable lies too steeply
        third = max(5, int(round(0.3 * (end - start))))
        for i0 in (int(np.ceil(start)), int(np.floor(end)) - third):
            if not any(abs(c - centre) <= STRAIGHT_TOL * half for c, _ in _outline_in_box(
                    strip, p.straight_half, i0, i0 + third, centre - half, centre + half, half)):
                return None
    seen = np.zeros(n, bool)
    seen[max(0, int(np.floor(start))): min(n, int(np.ceil(end)) + 1)] = True
    sig = smooth(seen.astype(float), 3)
    span = max(3, min(int(round(0.5 * (end - start))), 2 * reach))
    # The cable goes on past the foam: measured as the conduit, or, along a
    # dark background, a line seen there
    after = _conduit_beside(p, end, w_base, cfg, after=True)
    if not after:
        lo_a = int(np.ceil(end)) + 1
        stretch = p.present[lo_a: lo_a + cfg.max_gap_px + 3 * max(6, int(round(3 * w_base)))]
        after = stretch.size > 0 and float(stretch.mean()) >= LINE_AFTER_FRACTION
    return FoamCandidate(
        start=float(start), end=float(end), strength=float(np.sum(diff[s0:e0] <= own * BOX_LOOK_RATIO)),
        contrast_start=step_contrast(sig, start, span, rising=True),
        contrast_end=step_contrast(sig, end, span, rising=False),
        conduit_after=bool(after),
        conduit_before=_conduit_beside(p, start, w_base, cfg, after=False),
        seen=seen, width=half, support=b - a, spread=own, centre_t=centre,
        look=[round(float(v), 1) for v in foam_look], grain=level)


def analyse_foam(p: AxialProfiles, cfg: DetectionSettings, after: float | None = None,
                 hint: tuple[float, float] | None = None) -> FoamAnalysis:
    """``after``: position of a located cap's tail; the conduit width is then
    the one that makes the first foam after the cap a complete foam (the
    bare wire between cap and foam can be thinner than the conduit).
    ``hint``: where the foam was taught (see pick).

    Each width level is tried as the conduit, thinnest first. The conduit
    runs on after the foam, while a level thinner than the conduit finds its
    "conduit" only in scraps (a fixture edge, glare) and takes the conduit
    itself for foam: the level is kept only if a substantial stretch of its
    conduit follows the foam (``CONDUIT_RUN_RATIO`` half-widths, or most of
    what is left of the ROI when the foam ends near it).
    """
    fallback = found = None
    for w_base in width_levels(p):
        a = _analyse(p, cfg, w_base, taught=hint is not None)
        c = pick(a.candidates, after, w_base, hint)
        if after is not None and c is None:
            # The cap and the foam may have merged into one thick stretch
            # (bands and fixtures between them): cut it at the cap's tail.
            # Only then: a cap longer than the taught one continues past the
            # tail, and that piece must not become a foam.
            a = _analyse(p, cfg, w_base, after, taught=hint is not None)
            c = pick(a.candidates, after, w_base, hint)
        if c is not None and c.conduit_after:
            left = p.length - cfg.edge_margin_px - c.end
            need = min(CONDUIT_RUN_RATIO * w_base, 0.8 * left)
            if conduit_run_after(p, c.end, w_base, cfg) >= need:
                return a
        if found is None and c is not None:
            found = a       # a foam, if not one followed by conduit
        if fallback is None or (a.candidates and not fallback.candidates):
            fallback = a
    return found if hint is not None and found is not None else fallback


CONDUIT_RUN_RATIO = 10.0
