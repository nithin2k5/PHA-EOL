"""Colour bands (painted rings) on the black conduit, read along a user-drawn guide line.

Uses the same cable tracking as the guide-line measurement. Bands are read on the cable centre line, so
the background does not matter (white bands in front of a light steel bar are still clear against the
black conduit).

The whole line is searched. A band is a short stretch (BAND_MIN_MM..BAND_MAX_MM) whose colour differs clearly from the conduit,
covers enough of the cable width (a ring, not a glint or printed text) and has thin conduit on both sides
(so paint on the fitting or the foam does not count).
Colour names come from hue / saturation ranges (COLOUR_HUES, WHITE_SAT).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import cv2
import numpy as np

from .line_profile import CONDUIT_MM, _bridge, _runs, _track

BAND_DIFF = 45.0            # colour distance (BGR) from the conduit that counts as paint
BAND_PEAK = 70.0            # a band's strongest colour distance must reach this
BAND_MIN_MM = 0.3
BAND_MAX_MM = 8.0           # longer coloured stretches are reported as unclear marks
BAND_GAP_MM = 0.25          # shorter gaps inside one band are bridged
CROSS_FILL = 0.4            # fraction of the visible cable width the paint must cover (paint may be one-sided)
CONTEXT_MM = 1.0            # conduit must be visible this close on both sides of a band
CONDUIT_FIT = 1.35          # cable beside a band must be at most this x the conduit width (not the fitting)
CONDUIT_THIN = 0.6          # ... and at least this x (not the bare wire or the eyelet)

WHITE_SAT = 60              # HSV saturation (0-255) below this: white / grey
GREY_VAL = 150              # unsaturated and darker than this: grey - not reported as a band, because on
                            # the black conduit it cannot be told from gloss on a fitting rib or the conduit
COLOUR_HUES = [             # OpenCV hue 0-180
    ("red", 0, 8), ("orange", 8, 20), ("yellow", 20, 35), ("green", 35, 85),
    ("blue", 85, 130), ("pink", 130, 165), ("red", 165, 181),
]
_HUE_BOUNDS = [8, 20, 35, 85, 130, 165]
_UNSURE_HUE = 3
_UNSURE_SAT = 12


@dataclass
class Band:
    u0: float                       # start / end along the guide line (px)
    u1: float
    colour: str
    bgr: tuple[int, int, int]
    hsv: tuple[int, int, int]
    point: tuple[float, float]      # band centre in the image
    width_mm: float
    certain: bool = True
    note: str = ""


@dataclass
class BandResult:
    bands: list[Band] = field(default_factory=list)
    mm_per_px: float = 0.0
    region: tuple[float, float] | None = None     # searched stretch along the guide line (px)
    region_note: str = ""
    conduit_px: float = 0.0
    error: str = ""
    centre: object = None                          # tracked centre line (for drawing)

    @property
    def ok(self) -> bool:
        return not self.error

    @property
    def colours(self) -> list[str]:
        return [b.colour for b in self.bands]

    def summary(self) -> str:
        if self.error:
            return self.error
        if not self.bands:
            return "No bands found"
        names = ", ".join(b.colour + ("" if b.certain else "?") for b in self.bands)
        return f"{len(self.bands)} band{'s' if len(self.bands) != 1 else ''}: {names}"


def classify(bgr) -> tuple[str, bool, tuple[int, int, int]]:
    """(colour name, certain, hsv) for a BGR colour."""
    px = np.uint8([[np.clip(np.round(bgr), 0, 255)]])
    h, s, v = (int(x) for x in cv2.cvtColor(px, cv2.COLOR_BGR2HSV)[0, 0])
    if s < WHITE_SAT:
        return ("white" if v >= GREY_VAL else "grey"), WHITE_SAT - s >= _UNSURE_SAT, (h, s, v)
    name = next(n for n, lo, hi in COLOUR_HUES if lo <= h < hi)
    certain = s - WHITE_SAT >= _UNSURE_SAT and min(abs(h - b) for b in _HUE_BOUNDS) >= _UNSURE_HUE
    return name, certain, (h, s, v)


def _dark_run(col: np.ndarray, j: int, dark_val: float, bg: float) -> tuple[int, int]:
    """Outer extent (a, b) of the dark cable around row j. The threshold sits nearer the background and
    short lighter gaps are bridged, so a glossy highlight along the conduit does not split it."""
    thr = bg - 0.35 * (bg - dark_val)
    gap = 3
    a = b = j
    i, miss = j, 0
    while i > 0 and miss <= gap:
        i -= 1
        miss = 0 if col[i] < thr else miss + 1
        if miss == 0:
            a = i
    i, miss = j, 0
    while i < len(col) - 1 and miss <= gap:
        i += 1
        miss = 0 if col[i] < thr else miss + 1
        if miss == 0:
            b = i
    return a, b


def _centre_on_conduit(gray: np.ndarray, p0: np.ndarray, d: np.ndarray, length: float):
    """Tracked centre line, re-centred on the cable axis; returns (centre, conduit width px).

    The general tracker can settle on a cable edge (glossy conduit, long foam pad, dark surroundings).
    Conduit, fitting and foam are coaxial: the middles of their dark cross-sections lie on one straight
    line, found robustly (RANSAC); eyelet holes, grooves and shadows are outliers. The conduit width is
    the narrowest width common among the samples on that line.
    """
    centre, k, conduit_px = _track(gray, p0, d, length)
    r = max(k // 2, 20)                                    # wide enough for the cable on short lines
    strip = centre.sample(gray, r)                         # rows -r..r around the rough centre
    rows = strip.shape[0]
    us, mids, ws = [], [], []
    for u in range(0, strip.shape[1], 2):
        col = strip[:, u]
        j = int(np.argmin(col[r - 6:r + 7])) + r - 6 if rows > 13 else int(np.argmin(col))
        dark_val, bg = float(col[j]), float(np.percentile(col, 80))
        if bg - dark_val < 60:
            continue
        a, b = _dark_run(col, j, dark_val, bg)
        if a == 0 or b == rows - 1 or b - a + 1 < 3:
            continue
        us.append(u)
        mids.append(0.5 * (a + b) - r)
        ws.append(b - a + 1)
    if len(us) < 10:
        return centre, conduit_px
    u_a, m_a, w_a = np.array(us, float), np.array(mids, float), np.array(ws, float)
    tol = np.maximum(1.5, 0.08 * w_a)
    rng = np.random.default_rng(0)
    best, best_in = None, None
    for _ in range(300):
        i, j = rng.choice(len(u_a), 2, replace=False)
        if abs(u_a[j] - u_a[i]) < 0.1 * length:
            continue
        slope = (m_a[j] - m_a[i]) / (u_a[j] - u_a[i])
        inl = np.abs(m_a - (m_a[i] + slope * (u_a - u_a[i]))) <= tol
        if best_in is None or inl.sum() > best_in.sum():
            best, best_in = (i, slope), inl
    if best_in is None or best_in.sum() < 10:
        return centre, conduit_px
    coef = np.polyfit(u_a[best_in], m_a[best_in], 1)
    centre.v = centre.v + np.polyval(coef, np.arange(len(centre.v)))
    w_in = w_a[best_in]
    support = max(5, int(0.1 * len(w_in)))
    for cand in np.unique(w_in):                           # narrowest common width on the axis
        near = np.abs(w_in - cand) <= max(1.5, 0.15 * cand)
        if near.sum() >= support:
            return centre, float(np.median(w_in[near]))
    return centre, float(np.median(w_in))


def _split_runs(diff: np.ndarray, runs) -> list[tuple[int, int]]:
    """Split runs at clear dips between two peaks (close bands blurred together in small images)."""
    out = []
    for a, b in runs:
        a, b = int(a), int(b)
        seg = diff[a:b]
        cuts = []
        i = 1
        while i < len(seg) - 1:
            if seg[i] <= seg[i - 1] and seg[i] <= seg[i + 1]:
                left_peak, right_peak = seg[:i].max(), seg[i + 1:].max()
                if seg[i] < 0.3 * min(left_peak, right_peak):      # as dark as "conduit beside"
                    cuts.append(i)
            i += 1
        # keep one cut per valley (the lowest point of each dip)
        merged = []
        for c in cuts:
            if merged and c - merged[-1] <= 1:
                if seg[c] < seg[merged[-1]]:
                    merged[-1] = c
            else:
                merged.append(c)
        edges = [a] + [a + c for c in merged] + [b]
        out.extend((edges[k] + (1 if k else 0), edges[k + 1]) for k in range(len(edges) - 1))
    return out


def _cable_widths(gray: np.ndarray, centre, cw: float, edges: bool = False):
    """Outer width (px) of the dark cable at each position of the centre line; NaN where unclear.
    With `edges`, also the top / bottom edge rows (offsets from the centre line)."""
    r = max(3, int(round(1.5 * cw)))
    strip = centre.sample(gray, r)
    rows, n = strip.shape
    out = np.full(n, np.nan)
    top, bot = np.full(n, np.nan), np.full(n, np.nan)
    c0, c1 = max(0, r - int(0.5 * cw)), min(rows, r + int(0.5 * cw) + 1)
    for u in range(n):
        col = strip[:, u]
        j = c0 + int(np.argmin(col[c0:c1]))
        dark_val, bg = float(col[j]), float(np.percentile(col, 80))
        if bg - dark_val < 40:
            continue
        a, b = _dark_run(col, j, dark_val, bg)
        if a > 0 and b < rows - 1:
            out[u] = b - a + 1
            top[u], bot[u] = a - r, b - r
    return (out, top, bot) if edges else out


def _inner_rows(top: np.ndarray, bot: np.ndarray, cw: float, r: int, rows: int, px: float) -> np.ndarray:
    """Rows (of a strip with half height r) inside the cable at each position: conduit-like edges, smoothed
    over +-1.5 mm and interpolated across bands, fitting and foam; inner 70% of the width."""
    n = len(top)
    ok = ~np.isnan(top) & ((bot - top + 1) >= 0.6 * cw) & ((bot - top + 1) <= 1.4 * cw)
    if ok.sum() >= 3:
        u = np.nonzero(ok)[0]
        h = max(1, int(round(1.5 * px)))
        t_s = np.array([np.median(top[u[np.abs(u - i) <= h]]) for i in u])
        b_s = np.array([np.median(bot[u[np.abs(u - i) <= h]]) for i in u])
        t = np.interp(np.arange(n), u, t_s)
        b = np.interp(np.arange(n), u, b_s)
    else:
        t, b = np.full(n, -cw / 2), np.full(n, cw / 2)
    inset = 0.15 * (b - t)
    v = np.arange(rows)[:, None] - r
    return (v >= (t + inset)[None, :]) & (v <= (b - inset)[None, :])


def _local_recentre(gray: np.ndarray, centre, cw: float, px: float) -> None:
    """Small local corrections of the centre line: running median of the conduit middle over +-3 mm,
    interpolated across bands and other bright parts. Changes `centre.v` in place."""
    r = max(3, int(round(2 * cw)))
    strip = centre.sample(gray, r)
    rows, n = strip.shape
    lo_w, hi_w = max(2.0, 0.5 * cw), 1.6 * cw
    us, mids = [], []
    for u in range(n):
        col = strip[:, u]
        c0, c1 = max(0, r - int(0.5 * cw)), min(rows, r + int(0.5 * cw) + 1)
        j = c0 + int(np.argmin(col[c0:c1]))
        dark_val, bg = float(col[j]), float(np.percentile(col, 80))
        if bg - dark_val < 40:
            continue
        a, b = _dark_run(col, j, dark_val, bg)
        if a == 0 or b == rows - 1 or not (lo_w <= b - a + 1 <= hi_w):
            continue
        us.append(u)
        mids.append(0.5 * (a + b) - r)
    if len(us) < 5:
        return
    us_a, mids_a = np.array(us), np.array(mids)
    win = max(2, int(round(3.0 * px)))
    grid = np.arange(0, n, max(1, win // 3))
    off_u, off_v = [], []
    for g in grid:
        sel = np.abs(us_a - g) <= win
        if sel.sum() >= 3:
            off_u.append(g)
            off_v.append(float(np.median(mids_a[sel])))
    if not off_u:
        return
    off = np.clip(np.interp(np.arange(n), off_u, off_v), -0.5 * cw, 0.5 * cw)
    centre.v = centre.v + off


def detect_bands(image: np.ndarray, line: tuple[float, float, float, float], mm_per_px: float | None = None,
                 debug: dict | None = None) -> BandResult:
    """Find the colour bands along the guide line, in order from the line start (fitting side)."""
    res = BandResult()
    p0 = np.array(line[:2], np.float64)
    p1 = np.array(line[2:], np.float64)
    length = float(np.linalg.norm(p1 - p0))
    try:
        if length < 50:
            raise ValueError("Guide line too short - drag it along the cable from before the fitting past the foam")
        d = (p1 - p0) / length
        # Brightest channel: any coloured background (blue paper, green mat) is light there, the black cable dark.
        brightest = cv2.GaussianBlur(image.max(axis=2), (3, 3), 0).astype(np.float32)
        centre, conduit_px = _centre_on_conduit(brightest, p0, d, length)
        res.centre = centre
        n = len(centre.v)

        scale = mm_per_px or (CONDUIT_MM / conduit_px if conduit_px else 400.0 / length)
        px = 1.0 / scale
        cw = conduit_px or CONDUIT_MM * px
        _local_recentre(brightest, centre, cw, px)
        # The whole line is searched: paint on the fitting or the foam is rejected because the cable beside
        # it is thicker than the conduit (more reliable than locating the fitting end first, which bright
        # bands next to a light jig part can confuse).
        lo, hi = 0, n
        res.region = (float(lo), float(hi))
        res.region_note = "whole line, conduit only"
        res.mm_per_px, res.conduit_px = scale, float(cw)

        # Colour across the inner part of the cable at each position. The cable edges come from the dark
        # conduit beside the bands (interpolated across them), so an off-centre line or paint on one side
        # only still falls inside.
        widths, top, bot = _cable_widths(brightest, centre, cw, edges=True)
        r_s = max(3, int(round(1.5 * cw)))
        strip = centre.sample(cv2.GaussianBlur(image, (3, 3), 0).astype(np.float32), r_s)   # rows x n x 3
        inner = _inner_rows(top, bot, cw, r_s, strip.shape[0], px)                        # rows x n bool
        # Reference per row: the conduit's own colour in that row along the cable (darker half of the row),
        # so a glossy highlight running along the conduit cancels out.
        seg = strip[:, lo:hi]
        bright = seg.max(axis=2)
        dark_half = bright <= np.median(bright, axis=1, keepdims=True)
        ref = np.array([np.median(seg[v][dark_half[v]], axis=0) for v in range(seg.shape[0])])   # rows x 3
        conduit = np.median(ref[inner[:, lo:hi].any(axis=1)], axis=0)
        diff_rows = np.where(inner, np.linalg.norm(strip - ref[:, None, :], axis=2), np.nan)
        # Minus each row's level on the bare conduit (texture, edge rows), so bare conduit reads ~0.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # rows / columns outside the cable: all NaN
            base = np.nanpercentile(diff_rows[:, lo:hi], 25, axis=1)   # conduit level (fitting, foam brighter)
            diff_rows = np.clip(diff_rows - np.nan_to_num(base, nan=0.0)[:, None], 0, None)
            diff = np.nan_to_num(np.nanpercentile(diff_rows, 75, axis=0), nan=0.0)

        paint = np.zeros(n, bool)
        paint[lo:hi] = diff[lo:hi] > BAND_DIFF
        paint = _bridge(paint, max(1, int(round(BAND_GAP_MM * px)))) & (np.arange(n) >= lo) & (np.arange(n) < hi)
        ctx = max(1, int(round(CONTEXT_MM * px)))
        min_len = max(1, int(round(BAND_MIN_MM * px)))
        rejected = []                       # (start, end, reason) - for tuning
        for a, b in _split_runs(diff, _runs(paint)):
            if b - a < min_len:
                rejected.append((a, b, "short"))
                continue
            # Conduit on both sides (not the tail of the fitting / start of the foam). Relative to the band's
            # own contrast: in blurred images the gap between close bands never gets fully dark.
            j = a + int(np.argmax(diff[a:b]))
            if diff[j] < BAND_PEAK:
                rejected.append((a, b, f"weak ({diff[j]:.0f})"))
                continue
            dark_enough = max(0.5 * BAND_DIFF, 0.3 * diff[j])
            left, right = diff[max(a - ctx, 0):a], diff[b:b + ctx]
            if not (len(left) and len(right) and left.min() < dark_enough and right.min() < dark_enough):
                rejected.append((a, b, "no conduit beside"))
                continue
            # On the conduit: the cable on each side has conduit width - not thicker (ribbed fitting, foam)
            # and not thinner or missing (bare wire, eyelet). Quartiles, because things crossing behind the
            # cable (grid lines, shadows) only add width and neighbouring bands only remove it.
            why = ""
            for side in (widths[max(a - 3 * ctx, 0):a], widths[b:b + 3 * ctx]):
                side = side[~np.isnan(side)]
                if len(side) == 0:
                    why = why or "no cable beside"
                elif float(np.percentile(side, 75)) < CONDUIT_THIN * cw:
                    why = why or "cable beside too thin (wire / eyelet)"
                elif float(np.percentile(side, 25)) > CONDUIT_FIT * cw:
                    why = why or "cable beside too thick"
            if why:
                rejected.append((a, b, why))
                continue
            # A ring covers the conduit width; glints and printed text do not.
            rows_in = inner[:, j]
            fill = (np.nanmedian(diff_rows[rows_in][:, a:b], axis=1) > 0.5 * BAND_DIFF).mean()
            if fill < CROSS_FILL:
                rejected.append((a, b, f"fill {fill:.2f}"))
                continue
            # Colour from the painted pixels of the strongest columns (thin bands are blurred into the black
            # conduit at their ends; paint may cover only part of the visible width).
            block = strip[:, max(j - 1, a):min(j + 2, b)]
            dblock = diff_rows[:, max(j - 1, a):min(j + 2, b)]
            painted = np.nan_to_num(dblock, nan=0.0) >= 0.6 * diff[j]
            bgr = np.median(block[painted], axis=0) if painted.sum() >= 2 else block[rows_in].reshape(-1, 3).mean(0)
            name, certain, hsv = classify(bgr)
            if name == "grey":
                rejected.append((a, b, "dull, no colour (gloss)"))
                continue
            width = float((diff[a:b] >= 0.5 * diff[j]).sum()) / px        # at half height
            note = ""
            if width > BAND_MAX_MM:
                rejected.append((a, b, "wide"))
                continue              # a light fitting, foam or jig part, not a painted ring
            pt = centre.point(0.5 * (a + b) - 0.5)
            res.bands.append(Band(a - 0.5, b - 0.5, name, tuple(int(c) for c in bgr), hsv,
                                  (float(pt[0]), float(pt[1])), width, certain, note))
        if debug is not None:
            debug.update(diff=diff, diff_rows=diff_rows, inner=inner, conduit_bgr=conduit, region=(lo, hi),
                         widths=widths, rejected=rejected)
    except ValueError as exc:
        res.error = str(exc)
    return res


def draw_bands(image: np.ndarray, res: BandResult) -> np.ndarray:
    """Overlay: searched region, a box per band, numbered labels and the summary line."""
    out = image.copy()
    s = max(min(image.shape[0], image.shape[1]) / 900.0, 0.45)
    thick = max(1, int(round(2 * s)))
    font = cv2.FONT_HERSHEY_SIMPLEX

    def text(t, org, colour, size=0.8):
        cv2.putText(out, t, org, font, size * s, (0, 0, 0), thick + 3, cv2.LINE_AA)
        cv2.putText(out, t, org, font, size * s, colour, thick, cv2.LINE_AA)

    c = res.centre
    if c is not None and res.region is not None:
        n_vec = c.n
        cw = res.conduit_px
        for u in res.region:                                   # region ends: cyan ticks
            p = c.point(u)
            a, b = p - 1.5 * cw * n_vec, p + 1.5 * cw * n_vec
            cv2.line(out, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (255, 255, 0), thick, cv2.LINE_AA)
        # Labels fanned out beside the cable so close bands stay readable.
        label_gap = 2.2 * cv2.getTextSize("8", font, 0.8 * s, thick)[0][0]
        us = [0.5 * (b.u0 + b.u1) for b in res.bands]
        if us:
            span = max(us[-1] - us[0], label_gap * (len(us) - 1))
            start = 0.5 * (us[0] + us[-1]) - span / 2
        for i, band in enumerate(res.bands):
            pa, pb = c.point(band.u0), c.point(band.u1)
            box = np.array([pa - 0.7 * cw * n_vec, pb - 0.7 * cw * n_vec,
                            pb + 0.7 * cw * n_vec, pa + 0.7 * cw * n_vec], np.int32)
            colour = (0, 170, 255) if not band.certain else (60, 200, 60)
            cv2.polylines(out, [box], True, colour, max(1, thick // 2), cv2.LINE_AA)
            u_lab = start + i * (span / max(len(us) - 1, 1)) if len(us) > 1 else us[0]
            lab = c.point(u_lab) - 4.0 * cw * n_vec
            mid = 0.5 * (pa + pb) - 0.8 * cw * n_vec
            cv2.line(out, (int(mid[0]), int(mid[1])), (int(lab[0]), int(lab[1])), colour, 1, cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(str(i + 1), font, 0.8 * s, thick)
            text(str(i + 1), (int(lab[0] - tw / 2), int(lab[1] - 2)), colour)

    lines = [res.summary()]
    lines += [f"{i + 1}: {b.colour}{'' if b.certain else '?'}  {b.width_mm:.1f} mm  {b.note}".rstrip()
              for i, b in enumerate(res.bands)]
    if res.region_note and not res.error:
        lines.append(f"searched: {res.region_note}")
    y = int(30 * s)
    for i, t in enumerate(lines):
        text(t, (int(10 * s), y), (0, 170, 255) if res.error else (255, 255, 255), 0.9 if i == 0 else 0.7)
        y += int(32 * s)
    return out
