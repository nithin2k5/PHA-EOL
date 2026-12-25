"""Locate the cap start (P1) given the foam start (P2).

From the foam back towards the cap, the component is a continuous chain:
conduit, then the cap. The chain is followed while a silhouette is visible,
bridging stretches of up to ``max_gap_px`` where the component is hidden or
has no contrast (a fixture crossing in front of it, a dark background).

The cap is a thick section (wider than the conduit) on that chain, and P1 is
its outer end. The bare inner wire beyond the cap may still give a faint
silhouette and keep the chain going, so the outermost substantial thick
section is taken, not the end of the chain. Thick sections that touch the
edge of the ROI are not caps (the part continues beyond the ROI). If tolerance
limits and a calibration are available, candidates whose cap length is far
outside the limits are skipped. If the cap is no thicker than the conduit, P1
falls back to the outer end of the body adjoining the foam.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .boundary_detector import AxialProfiles, close_gaps, refine_end_face, remove_short, runs, smooth, step_contrast
from .component_detector import DetectionError
from .config import DetectionSettings


@dataclass
class CapDetection:
    start: float  # P1, strip column (sub-pixel)
    contrast: float  # 0..1 sharpness of the cap-tip step
    hidden_fraction: float  # part of [P1, P2] without a visible silhouette
    tip_unseen: float  # part of the stretch just outside P1 where nothing is visible
    tip_ambiguous: bool  # more thick structure lies beyond an unseen stretch outside P1
    thick_section: tuple[float, float] | None  # extent of the cap's thick section
    method: str  # "thick-section" | "body-run"
    plausible: bool | None  # None when no length prior was available


def detect_cap(p: AxialProfiles, foam_start: float, w_base: float, cfg: DetectionSettings,
               expected_px: tuple[float, float] | None = None) -> CapDetection:
    ok = p.valid & ~np.isnan(p.half_width)
    hw = np.nan_to_num(p.half_width)
    end = int(np.floor(foam_start))
    if end <= cfg.edge_margin_px:
        raise DetectionError("Foam starts at the edge of the ROI: the cap is not visible.")

    # Columns where nothing is visible may hide the part (low contrast against
    # the background, glare); columns showing only a thin line are the bare
    # wire, a real separation. Only the former are bridged.
    unseen = ~p.present[:end]
    thick = ok[:end] & (hw[:end] >= cfg.cap_width_ratio * w_base)
    thick = close_gaps(thick, max(2, int(round(w_base))))
    thick = close_gaps(thick, cfg.max_gap_px, bridgeable=unseen)
    thick = remove_short(thick, cfg.min_segment_px)

    # Chain of visible structure ending at the foam.
    chain = close_gaps(p.present[:end] | thick, cfg.max_gap_px)
    attached = [r for r in runs(chain) if r[1] >= end - max(2, cfg.max_gap_px // 2)]
    if not attached:
        raise DetectionError("No cap or conduit found before the foam.")
    chain_start = attached[-1][0]

    body = ok & (hw >= cfg.body_width_ratio * w_base)
    body_signal = smooth(np.where(body, hw, 0.0), 3)
    face_win = max(3, int(round(0.5 * w_base)))
    span = max(4, int(round(3 * w_base)))

    cands = [(s, e) for s, e in runs(thick) if s >= chain_start and s > cfg.edge_margin_px]

    # A clearly visible stretch of bare wire (thinner than the conduit) ends the
    # part: anything thick beyond it (an eyelet or terminal, a fixture) is not
    # the cap. Cut there only if a thick section remains between the wire and
    # the foam, so a stretch of conduit that merely looks thin cannot remove
    # the real cap.
    wire = ok[:end] & p.present[:end] & (hw[:end] < cfg.body_width_ratio * w_base)
    wire = remove_short(close_gaps(wire, 2), max(cfg.min_segment_px, int(round(2 * w_base))))
    for ws, we in reversed(runs(wire)):
        inside = [c for c in cands if c[0] >= we]
        if inside:
            cands = inside
            break

    plausible = None
    chosen = None
    method = "thick-section"
    if cands:
        if expected_px is not None:
            lo, hi = expected_px
            ok_c = [c for c in cands if lo <= foam_start - c[0] <= hi]
            plausible = bool(ok_c)
            pool = ok_c or cands
        else:
            pool = cands
        chosen = min(pool, key=lambda c: c[0])
        r_cap = float(np.median(hw[chosen[0]:chosen[1]][ok[chosen[0]:chosen[1]]]))
        start, _ = refine_end_face(p, chosen[0] - 0.5, 0.0, r_cap, face_win)
    else:
        method = "body-run"
        bridged = close_gaps(body[:end], cfg.max_gap_px, bridgeable=unseen)
        segs = [r for r in runs(bridged) if r[1] >= end - max(2, cfg.max_gap_px // 2)]
        if not segs:
            raise DetectionError("No cap found before the foam.")
        s0 = segs[-1][0]
        if s0 <= cfg.edge_margin_px:
            raise DetectionError("The cap extends beyond the region of interest: P1 is not visible. "
                                 "Enlarge the ROI or reposition the part.")
        r_body = float(np.median(hw[s0:end][ok[s0:end]])) if ok[s0:end].any() else w_base
        start, _ = refine_end_face(p, s0 - 0.5, 0.0, r_body, face_win)
        if expected_px is not None:
            plausible = expected_px[0] <= foam_start - start <= expected_px[1]

    contrast = step_contrast(body_signal, start, span, rising=True)
    lo_i = int(np.ceil(start))
    hidden = float(1.0 - p.present[lo_i:end].mean()) if end > lo_i else 1.0
    out_lo = max(0, lo_i - cfg.max_gap_px)
    tip_unseen = float(unseen[out_lo:lo_i].mean()) if lo_i > out_lo else 1.0
    # Walk outwards from the cap's outer end over columns where nothing is visible.
    unseen_all = ~p.present
    outer = chosen[0] if chosen else lo_i
    j, skipped = min(outer, p.length) - 1, 0
    while j >= 0 and unseen_all[j] and skipped <= 2 * cfg.max_gap_px:
        j -= 1
        skipped += 1
    # More than a few unseen columns, with something visible again further out
    # (the wire or more thick body): the wire does not vanish by itself, so a
    # low-contrast part of the cap is probably covering it there.
    ambiguous = bool(skipped > max(3, w_base) and j >= 0 and skipped <= 2 * cfg.max_gap_px
                     and p.present[j])
    return CapDetection(start, contrast, hidden, tip_unseen, ambiguous,
                        (float(chosen[0]), float(chosen[1])) if chosen else None, method, plausible)


# Least part of a taught-cap match that must be thicker than the conduit.
MIN_THICK_FRACTION = 0.2
# A match this good is the cap, whether or not its outline can be measured
# (against a dark slot, or a little out of focus, it can't); what isn't a cap
# matches well below this.
SURE_MATCH = 0.8
# Strength of the change at the cap's end face, over what is usual along the
# cable, that counts as plainly seen, and the contrast it is then worth.
CLEAR_FACE = 3.0
CLEAR_FACE_CONTRAST = 0.6
SURE_MATCH_CONTRAST = 0.45  # ... and what a sure match is worth, its end face faint


def cap_from_match(p: AxialProfiles, s_tip: float, s_tail: float, foam_start: float, w_base: float,
                   cfg: DetectionSettings, expected_px: tuple[float, float] | None = None,
                   score: float = 0.0, tip_offset: float | None = None) -> CapDetection:
    """P1 from a taught-cap match: refine the tip on its end face. With
    ``tip_offset``, how far from the match's tip that was on the part taught,
    P1 lies that far from it: another edge of the fixture may be nearer now."""
    if s_tail > s_tip:
        lo_s, hi_s = s_tip, s_tail
    else:
        raise DetectionError("The located cap points away from the foam: check the cap -> foam direction "
                             "setting and the taught cap.")
    if s_tip <= cfg.edge_margin_px:
        raise DetectionError("The cap tip is at the edge of the region of interest: enlarge the ROI.")
    ok = p.valid & ~np.isnan(p.half_width)
    hw = np.nan_to_num(p.half_width)
    a, b = int(np.ceil(lo_s)), int(np.floor(hi_s))
    sel = ok[a:b]
    # The match compares outlines only (caps come in any colour), and a plate
    # edge beside bare conduit has a cap-like outline. A cap is thicker than
    # the conduit in every colour: require that of a good part of the matched
    # section (not all of it: against a bright block, part of a cap's outline
    # can be lost and measure thinner).
    min_ratio = 0.5 * (1.0 + cfg.cap_width_ratio)
    thick = hw[a:b][sel] >= min_ratio * w_base
    if score < SURE_MATCH and (not sel.any() or thick.mean() < MIN_THICK_FRACTION):
        raise DetectionError("Cap not found: the section that best matches the taught cap is no thicker "
                             "than the conduit. Check that the cap is inside the ROI and visible.")
    r_cap = float(np.median(hw[a:b][sel][thick])) if thick.any() else cfg.cap_width_ratio * w_base
    win = max(3, int(round(0.5 * w_base)))  # the match already places the tip within a few px
    start, face = refine_end_face(p, s_tip, 0.0, r_cap, win)
    if tip_offset is not None:
        start = s_tip + tip_offset
    body = ok & (hw >= cfg.body_width_ratio * w_base)
    body_signal = smooth(np.where(body, hw, 0.0), 3)
    contrast = step_contrast(body_signal, start, max(4, int(round(3 * w_base))), rising=True)
    # The fixture beside the wire can measure as thick as the cap, and no
    # step in width is left at the tip; its end face is seen all the same
    contrast = max(contrast, CLEAR_FACE_CONTRAST * float(np.clip((face - 1.0) / (CLEAR_FACE - 1.0), 0, 1)))
    if score >= SURE_MATCH:
        # Its place is known from the whole of its outline, the tip's included
        contrast = max(contrast, SURE_MATCH_CONTRAST)
    end = int(np.floor(foam_start))
    # The cap itself has been seen: only the cable after it can be hidden
    lo_i = max(int(np.ceil(start)), b)
    hidden = float((~p.present[lo_i:end]).sum()) / max(1.0, end - start) if end > lo_i else 0.0
    plausible = None
    if expected_px is not None:
        plausible = expected_px[0] <= foam_start - start <= expected_px[1]
    return CapDetection(start, contrast, hidden, 0.0, False, (float(lo_s), float(hi_s)), "taught", plausible)
