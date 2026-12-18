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
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .boundary_detector import (AxialProfiles, close_gaps, fill_gaps, nan_median_filter, refine_end_face,
                                    refine_step, remove_short, runs, smooth, step_contrast)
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


def _analyse(p: AxialProfiles, cfg: DetectionSettings, w_base: float, after: float | None = None) -> FoamAnalysis:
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
        start = refine_step(score, s - 0.5, win, rising=True)
        end = refine_step(score, e - 0.5, win, rising=False)
        r_foam = float(np.median(hw[s:e]))
        face_win = max(3, int(round(0.5 * w_base)))
        start, _ = refine_end_face(p, start, w_base, r_foam, face_win)
        end, _ = refine_end_face(p, end, w_base, r_foam, face_win)
        look_ends = match_look(p, start, end, w_base)
        seen = None
        if look_ends is not None:
            # The foam reaches as far as it looks like foam, whatever the
            # background does to its width there (a shadow, a dark slot)
            o_start, o_end, seen = look_ends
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
        cands.append(FoamCandidate(
            start=start, end=end,
            strength=float(score[s:e].sum()),
            contrast_start=step_contrast(sig_s, start, span, rising=True),
            contrast_end=step_contrast(sig_e, end, span, rising=False),
            conduit_after=_conduit_beside(p, end, w_base, cfg, after=True),
            conduit_before=_conduit_beside(p, start, w_base, cfg, after=False),
            seen=seen,
        ))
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


def match_look(p: AxialProfiles, start: float, end: float,
               w_base: float) -> tuple[float, float, np.ndarray] | None:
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

    Returns (start, end, the columns that matched), or None when the
    candidate has no stretch of clear foam width to take its look from.
    """
    a, b = int(np.ceil(start)), int(np.floor(end))
    if b - a < 8:
        return None
    ok = p.valid & ~np.isnan(p.half_width)
    hw = np.nan_to_num(p.half_width)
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
            return s0 - 0.5, e0 - 0.5, seen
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
    """The first foam that starts after ``pos`` (a located cap's tail) and
    is followed by the conduit; else the first after it. A thicker stretch
    of conduit can lie between the cap and the foam, and ends at the foam,
    not at more conduit."""
    after = [c for c in cands if c.start >= pos - 2 * w_base]
    if not after:
        return None
    followed = [c for c in after if c.conduit_after]
    return min(followed or after, key=lambda c: c.start)


def analyse_foam(p: AxialProfiles, cfg: DetectionSettings, after: float | None = None) -> FoamAnalysis:
    """``after``: position of a located cap's tail; the conduit width is then
    the one that makes the first foam after the cap a complete foam (the
    bare wire between cap and foam can be thinner than the conduit).

    Each width level is tried as the conduit, thinnest first. The conduit
    runs on after the foam, while a level thinner than the conduit finds its
    "conduit" only in scraps (a fixture edge, glare) and takes the conduit
    itself for foam: the level is kept only if a substantial stretch of its
    conduit follows the foam (``CONDUIT_RUN_RATIO`` half-widths, or most of
    what is left of the ROI when the foam ends near it).
    """
    fallback = None
    for w_base in width_levels(p):
        a = _analyse(p, cfg, w_base)
        if not a.candidates:
            c = None
        else:
            c = a.candidates[0] if after is None else first_after(a.candidates, after, w_base)
        if after is not None and c is None:
            # The cap and the foam may have merged into one thick stretch
            # (bands and fixtures between them): cut it at the cap's tail.
            # Only then: a cap longer than the taught one continues past the
            # tail, and that piece must not become a foam.
            a = _analyse(p, cfg, w_base, after)
            c = first_after(a.candidates, after, w_base) if a.candidates else None
        if c is not None and c.conduit_after:
            left = p.length - cfg.edge_margin_px - c.end
            need = min(CONDUIT_RUN_RATIO * w_base, 0.8 * left)
            if conduit_run_after(p, c.end, w_base, cfg) >= need:
                return a
        if fallback is None or (a.candidates and not fallback.candidates):
            fallback = a
    return fallback


CONDUIT_RUN_RATIO = 10.0
