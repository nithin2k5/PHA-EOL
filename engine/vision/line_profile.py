"""Background-independent detection along a user-drawn guide line (test photos on bare steel etc.).

The guide line only needs to be roughly along the cable. The cable is located as the straight, thin,
dark line with the most evidence near it (black-hat filter; wide dark gaps and holes do not count) and
centred on the clearly visible stretches of conduit.

Along the centre line:
- fitting: thin wire -> part as thick as the conduit for longer than an eyelet (brightness fallback);
- foam: votes from thickness (foam ~2x conduit, measured where the background is lighter, using the
  smaller half-width so one-sided shadows do not count) and texture (porous foam vs smooth conduit;
  immune to glare). Paint marks give no vote. A pad ends only at clear conduit evidence.
Limitation: a smooth black foam on a black conduit over a dark background gives no evidence.
"""
from __future__ import annotations

import cv2
import numpy as np

from .axis import Axis
from .edges import Edge, EdgeError, refine_edge
from .pipeline import Detection, EdgePoint
from .profiles import nan_median_filter

CONDUIT_MM = 5.0            # typical conduit diameter, used to estimate the scale when none is given
WIRE_MIN_MM = 3.0           # bare wire between eyelet and fitting is at least this long
MIN_FITTING_MM = 8.0         # longer than an eyelet, shorter than any fitting
MIN_FOAM_MM = 15.0
OBJECT_DIFF = 25.0          # colour difference from the background that counts as "part" (thickness)
TRACK_K = 0.08              # black-hat filter height, fraction of the guide line length
TRACK_HALF = 0.04           # search band half width, fraction of the guide line length
MAX_GAP_MM = 1.0            # short dips inside the fitting (grooves) or foam (texture) are bridged
CONDUIT_BLOCK_MM = 2.0      # clear conduit evidence needed to end a foam pad


def _robust_poly(u: np.ndarray, v: np.ndarray, w: np.ndarray, degree: int) -> np.ndarray:
    keep = np.ones(len(u), bool)
    coef = np.array([0.0] * degree + [float(np.median(v))])
    for _ in range(5):
        if keep.sum() < 3 * (degree + 1):
            break
        coef = np.polyfit(u[keep], v[keep], degree, w=w[keep])
        res = np.abs(v - np.polyval(coef, u))
        keep = res < max(2.0, 3.0 * np.median(res[keep]))
    return coef


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) of True runs, end exclusive."""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def _bridge(mask: np.ndarray, max_gap: int) -> np.ndarray:
    """Fill False gaps up to `max_gap` long that lie between True runs."""
    out = mask.copy()
    runs = _runs(mask)
    for (_, e0), (s1, _) in zip(runs, runs[1:]):
        if s1 - e0 <= max_gap:
            out[e0:s1] = True
    return out


def _otsu(values: np.ndarray) -> float:
    v = np.clip(values[~np.isnan(values)], 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(v.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t)


def _dark_widths(strip: np.ndarray) -> np.ndarray:
    """Width (px) of the dark cable across each column of a centred grey strip; NaN where the background is
    not clearly lighter than the cable (dark gaps, black jig parts) or the run reaches the strip edge.

    Uses twice the smaller half-width: a shadow or dark gap on one side does not make the cable look thick.
    """
    rows = strip.shape[0]
    c = rows // 2
    # Sums in float64, compared in the strip's own type, as one column at a time with Python floats would
    mid = np.median(strip[c - 1:c + 2], axis=0).astype(np.float64)
    bg = np.percentile(strip, 85, axis=0).astype(np.float64)
    thr = 0.5 * (mid + bg)
    dark = strip < (thr.astype(strip.dtype) if np.issubdtype(strip.dtype, np.floating) else thr)
    up, down = _run_from_centre(dark, c)
    ok = (bg - mid >= 25) & (up < c) & (down < rows - 1 - c)
    return np.where(ok, 2 * np.minimum(up, down) + 1, np.nan)


def _run_from_centre(mask: np.ndarray, c: int) -> tuple[np.ndarray, np.ndarray]:
    """Per column, how many rows in a row are True going up from row c (not counting it) and going down."""
    up = np.cumprod(mask[c - 1::-1], axis=0).sum(axis=0) if c > 0 else np.zeros(mask.shape[1], int)
    down = np.cumprod(mask[c + 1:], axis=0).sum(axis=0)
    return up, down


def _object_widths(strip: np.ndarray) -> np.ndarray:
    """Width (px) of the part across each column of a centred colour strip (rows x cols x 3).

    The part is whatever differs in colour from the local background, measured separately above and below
    the cable (light fitting on a dark slot, black conduit on steel, white fitting on blue paper...).
    Twice the smaller half-width is used, so a shadow on one side does not make the part look thick.
    0 where the centre looks like the background (nothing there); NaN where the part reaches the strip edge.
    """
    rows = strip.shape[0]
    c = rows // 2
    m = max(2, rows // 6)
    d_top = np.linalg.norm(strip - np.median(strip[:m], axis=0)[None], axis=2)
    d_bot = np.linalg.norm(strip - np.median(strip[-m:], axis=0)[None], axis=2)
    top, bot = d_top[c], d_bot[c]
    up = _run_from_centre(d_top > 0.5 * top, c)[0]
    down = _run_from_centre(d_bot > 0.5 * bot, c)[1]
    out = np.where((up < c) & (down < rows - 1 - c), 2 * np.minimum(up, down) + 1, np.nan)
    out[(top < OBJECT_DIFF) | (bot < OBJECT_DIFF)] = 0.0
    return out


def _local_std(values: np.ndarray, h: int) -> np.ndarray:
    k = 2 * h + 1
    v = values.astype(np.float64)
    mean = np.convolve(v, np.ones(k) / k, mode="same")
    mean_sq = np.convolve(v * v, np.ones(k) / k, mode="same")
    return np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))


def _texture_edge(prof: np.ndarray, u0: int, rising: bool, px: float) -> Edge:
    """Edge between smooth conduit and textured foam: where one-sided texture (plus brightness) changes most."""
    w = max(3, int(round(1.5 * px)))
    search = int(round(3.0 * px))
    lo, hi = max(u0 - search, w), min(u0 + search, len(prof) - w)
    if hi - lo < 3:
        raise EdgeError("Foam edge too close to the end of the guide line")
    us = np.arange(lo, hi)
    score = np.empty(len(us))
    for i, u in enumerate(us):
        left, right = prof[u - w:u], prof[u:u + w]
        diff = (right.std() - left.std()) + 0.1 * (right.mean() - left.mean())
        score[i] = diff if rising else -diff
    i = int(np.argmax(score))
    offset = 0.0
    if 0 < i < len(score) - 1:                      # parabolic sub-pixel peak
        a, b, c = score[i - 1], score[i], score[i + 1]
        if a - 2 * b + c != 0:
            offset = 0.5 * (a - c) / (a - 2 * b + c)
    u = us[i] + offset - 0.5                         # boundary lies between samples u-1 and u
    smooth = prof[max(0, int(u) - w):int(u)] if rising else prof[int(u) + 1:int(u) + 1 + w]
    rough = prof[int(u) + 1:int(u) + 1 + w] if rising else prof[max(0, int(u) - w):int(u)]
    return Edge(u=float(u), low_mm=float(np.mean(smooth)), high_mm=float(np.mean(rough)))


def _thick_end(w: np.ndarray, start: int, cw: float, px: float) -> int:
    """End of the fitting: first >= CONDUIT_BLOCK_MM stretch after it where the part is conduit-thin."""
    first = start + int(MIN_FITTING_MM * px)
    narrow = np.nan_to_num(w, nan=np.inf) < 1.15 * cw
    for s0, s1 in _runs(narrow):
        if s0 >= first and s1 - s0 >= CONDUIT_BLOCK_MM * px:
            return s0
    return first


def _thick_follows(w: np.ndarray, u: int, cw: float, px: float) -> bool:
    after = w[u:u + int(MIN_FITTING_MM * px)]
    known = ~np.isnan(after)
    return len(after) > 0 and known.mean() >= 0.6 and (after[known] >= 0.9 * cw).mean() >= 0.85


def _find_fitting(p: np.ndarray, w: np.ndarray, cw: float, px: float) -> tuple[Edge, int]:
    """Fitting start and end along the profile.

    p: brightness (darkest channel), w: part thickness (colour difference, may be NaN), cw: conduit width.
    1. First bright section longer than an eyelet.
    2. If it contains a thin stretch (a bare wire that looks bright, e.g. over blue paper), the fitting
       starts where the last thin stretch ends - provided a thick part follows.
    3. No bright section at all (black fitting): first thin -> thick transition that stays thick.
    """
    w0 = np.nan_to_num(w, nan=np.inf)
    thin = _bridge(w0 < 0.6 * cw, int(MAX_GAP_MM * px))                   # thin or nothing
    wire = _bridge((w0 > 0) & (w0 < 0.6 * cw), int(MAX_GAP_MM * px))      # a real thin object
    min_thin = int(1.5 * px)
    conduit_level = float(np.percentile(p, 15))
    bright_level = float(np.percentile(p, 90))
    runs = []
    if bright_level - conduit_level >= 40:
        bright = _bridge(p > 0.5 * (conduit_level + bright_level), int(MAX_GAP_MM * px))
        runs = [r for r in _runs(bright) if r[1] - r[0] >= MIN_FITTING_MM * px]

    if runs:
        r0, r1 = runs[0]
        # A bare wire is a long thin stretch (an eyelet may come before it); the fitting starts after the
        # last one that is followed by a thick part. Short thin readings inside a fitting are noise.
        # (0 = part looks like the background, e.g. a white fitting on bright steel: unknown, not wire)
        wires = [t for t in _runs(wire[r0:r1]) if t[1] - t[0] >= WIRE_MIN_MM * px]
        for t0, t1 in reversed(wires):
            u = r0 + t1
            if _thick_follows(w, u, cw, px):
                edge = refine_edge(w, u, True, 0.4 * px, 2.0 * px, "Fitting")
                return edge, max(r1, _thick_end(w, u, cw, px))
        if r0 <= 1:
            raise EdgeError("Fitting reaches the start of the guide line - start the line before the fitting")
        return refine_edge(p, r0, True, 0.4 * px, 2.0 * px, "Fitting"), r1

    for t0, t1 in _runs(thin):
        if t1 - t0 >= min_thin and _thick_follows(w, t1, cw, px):
            return refine_edge(w, t1, True, 0.4 * px, 2.0 * px, "Fitting"), _thick_end(w, t1, cw, px)
    raise EdgeError("Fitting: start of fitting not found")


class _Centreline:
    """Cable centre as an offset v(u) from the guide line, sampled per pixel along it."""

    def __init__(self, p0: np.ndarray, d: np.ndarray, offsets: np.ndarray):
        self.p0, self.d, self.v = p0, d, offsets
        self.n = np.array([-d[1], d[0]])

    def point(self, u: float) -> np.ndarray:
        v = float(np.interp(u, np.arange(len(self.v)), self.v))
        return self.p0 + u * self.d + v * self.n

    def sample(self, image: np.ndarray, half: int) -> np.ndarray:
        """Resample `image` along the centre line: rows = offset -half..half, columns = u."""
        u = np.arange(len(self.v), dtype=np.float32)
        rows = np.arange(-half, half + 1, dtype=np.float32)[:, None]
        off = self.v.astype(np.float32)[None, :] + rows
        mx = (self.p0[0] + u * self.d[0] + off * self.n[0]).astype(np.float32)
        my = (self.p0[1] + u * self.d[1] + off * self.n[1]).astype(np.float32)
        return cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _track(gray: np.ndarray, p0: np.ndarray, d: np.ndarray, length: float
           ) -> tuple[_Centreline, int, float | None]:
    """Find the cable near the guide line.

    Cables are straight in the jig: search the straight line with the most thin-dark-line evidence over
    its whole length (fitting and foam are short interruptions), then centre it on the conduit.
    """
    k = int(max(15, TRACK_K * length)) | 1
    half = int(max(12, TRACK_HALF * length))
    strip = Axis(p0, d, length, half).warp(gray)
    rows, cols = strip.shape
    blackhat = cv2.morphologyEx(strip, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
    if float(np.percentile(blackhat.max(axis=0), 50)) < 10:
        raise ValueError("Cable not found along the guide line - draw it closer to the cable")
    # Thin dark lines only (black-hat), boosted when really dark like the conduit; wide dark areas score ~0.
    score = np.minimum(blackhat, 80.0) * (1.0 + np.clip(110.0 - strip, 0, 100) / 100.0)

    # 1. Best straight line, start/end offsets searched over the whole strip.
    sub = np.arange(0, cols, 2)
    t = sub / max(cols - 1, 1)
    ends = np.arange(rows)[:, None]
    best, best_v0, best_v1 = -np.inf, half, half
    for v0 in range(rows):
        vi = np.clip(np.rint(v0 + (ends - v0) * t[None, :]).astype(np.int64), 0, rows - 1)
        sums = score[vi, sub[None, :]].sum(axis=1)
        j = int(np.argmax(sums))
        if sums[j] > best:
            best, best_v0, best_v1 = sums[j], v0, j
    line_v = best_v0 + (best_v1 - best_v0) * np.arange(cols) / max(cols - 1, 1)

    # 2. Centre on the conduit: middle of the dark run near the line, where the cable is clearly dark.
    #    Every second column at once: a window of k rows about the line, cut off at the strip's edges.
    r = 6
    us = np.arange(0, cols, 2)
    c = np.rint(line_v[us]).astype(np.int64)
    lo = np.maximum(c - k // 2, 0)
    hi = np.minimum(c + k // 2 + 1, rows)
    # The darkest pixel within r of the line (the first of equals, as argmin gives)
    near = c[None, :] + np.arange(-r, r + 1)[:, None]
    inside = (near >= lo) & (near < hi)
    vals = np.where(inside, strip[np.clip(near, 0, rows - 1), us], np.inf)
    j = near[np.argmin(vals, axis=0), np.arange(len(us))]
    dark_val = strip[j, us]
    # The window's 80th percentile, taken together for the windows of the same height
    bg = np.empty(len(us), dtype=np.result_type(strip.dtype, np.float32))
    for n in np.unique(hi - lo):
        sel = np.nonzero(hi - lo == n)[0]
        bg[sel] = np.percentile(strip[lo[sel][None, :] + np.arange(n)[:, None], us[sel]], 80, axis=0)
    thr = 0.5 * (dark_val + bg)
    # The dark run through that pixel, kept inside the window
    reach = max(int((j - lo).max()), int((hi - 1 - j).max()), 0) + 1
    steps = np.arange(1, reach)[:, None]
    above, below = j - steps, j + steps
    up = np.cumprod((above >= lo) & (strip[np.clip(above, 0, rows - 1), us] < thr), axis=0).sum(axis=0)
    down = np.cumprod((below < hi) & (strip[np.clip(below, 0, rows - 1), us] < thr), axis=0).sum(axis=0)
    a, b = j - up, j + down
    keep = (inside.sum(axis=0) >= 3) & (bg - dark_val >= 50)     # weak contrast (dark surroundings): unreliable
    keep &= (a > lo) & (b < hi - 1) & (b - a + 1 <= k // 2)      # touches the window or too wide: not the conduit
    us, ws = us[keep], (b - a + 1)[keep]
    mids = (lo + 0.5 * ((a - lo) + (b - lo)))[keep]
    typical = None
    if len(us) >= 20:
        # Keep only samples whose width matches the typical conduit width, then one straight fit: it
        # extends safely over the eyelet, wire and fitting, where there is no conduit to see.
        us_a, mids_a, w_a = np.array(us, float), np.array(mids, float), np.array(ws, float)
        typical = float(np.median(w_a))
        same = np.abs(w_a - typical) <= max(2.0, 0.25 * typical)
        if same.sum() >= 20:
            us_a, mids_a = us_a[same], mids_a[same]
        coef = _robust_poly(us_a, mids_a, np.ones(len(us_a)), 1)
        centre_v = np.polyval(coef, np.arange(cols))
    else:
        centre_v = line_v
    return _Centreline(p0, d, centre_v - half), k, typical


def detect_on_line(image: np.ndarray, line: tuple[float, float, float, float], foam_index: int = 1,
                   mm_per_px: float | None = None, debug: dict | None = None) -> tuple[Detection, float]:
    """Return (detection, mm_per_px used internally). The scale is estimated from the conduit if not given.

    `debug`, if given, receives the intermediate profiles (for tuning).
    """
    det = Detection(ok=False)
    p0 = np.array(line[:2], np.float64)
    p1 = np.array(line[2:], np.float64)
    length = float(np.linalg.norm(p1 - p0))
    scale = mm_per_px or 0.25
    try:
        if length < 50:
            raise ValueError("Guide line too short - drag it along the cable from before the fitting past the foam")
        darkest = cv2.GaussianBlur(image.min(axis=2), (3, 3), 0).astype(np.float32)
        d = (p1 - p0) / length

        # 1. Follow the cable centre.
        centre, k, conduit_px = _track(darkest, p0, d, length)

        # 2. Thickness along the cable. Dark-cable width in the brightest channel (coloured paper and paint
        #    are light there) for the foam; colour-difference width for light parts (fitting fallback).
        brightest = cv2.GaussianBlur(image.max(axis=2), (3, 3), 0).astype(np.float32)
        widths = _dark_widths(centre.sample(brightest, k))
        part_widths = _object_widths(centre.sample(cv2.GaussianBlur(image, (3, 3), 0).astype(np.float32), k))
        if conduit_px is None:
            valid = widths[~np.isnan(widths)]
            conduit_px = float(np.percentile(valid, 30)) if len(valid) >= 10 else None
        if mm_per_px is None:
            scale = CONDUIT_MM / conduit_px if conduit_px else 400.0 / length
        px = 1.0 / scale

        # 3. Brightness profile on the centre line.
        band = max(1, int(round(0.2 * (conduit_px or CONDUIT_MM * px))))
        prof = np.median(centre.sample(darkest, band), axis=0).astype(np.float64)
        p = nan_median_filter(prof, int(round(0.5 * px)))
        det.widths_mm = p           # (brightness here, kept for debugging)

        # Straight axis through the centre line - used for drawing the overlay.
        pts = np.array([centre.point(u) for u in np.linspace(0, len(p) - 1, 50)])
        vx, vy, cx, cy = cv2.fitLine(pts.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        axis_d = np.array([vx, vy]) * (1 if np.dot([vx, vy], d) >= 0 else -1)
        axis_o = np.array([cx, cy]) + (np.dot(pts[0] - [cx, cy], axis_d)) * axis_d
        det.axis = axis = Axis(axis_o, axis_d, float(np.dot(pts[-1] - axis_o, axis_d)), band)

        def edge_point(name, e):
            pt = centre.point(e.u)
            return EdgePoint(name, axis.to_axis(pt)[0], (float(pt[0]), float(pt[1])), e.low_mm, e.high_mm)

        cw = conduit_px or CONDUIT_MM * px
        w_s = nan_median_filter(widths, int(round(0.5 * px)))

        # 4. Fitting (brightness + thickness, see _find_fitting).
        fit, fit_end = _find_fitting(p, nan_median_filter(part_widths, int(round(0.5 * px))), cw, px)
        det.fitting = edge_point("fitting", fit)
        fit_end = min(fit_end, len(p) - 1)
        if fit_end >= len(p) - MIN_FOAM_MM * px:
            raise EdgeError("Nothing after the fitting - extend the guide line past the foam")

        # 5. Foam: votes per position. Thickness (foam ~2x conduit) counts fully where the background is
        #    lighter than the cable; texture (porous foam vs smooth conduit, glare-proof) adds weight.
        #    Without any of these (e.g. dark background everywhere) brightness is the fallback.
        w_v = nan_median_filter(widths, int(round(1.5 * px)))         # single bad samples must not vote
        vote_w = np.where(np.isnan(w_v), 0.0, np.where(w_v > 1.6 * cw, 1.0, np.where(w_v < 1.3 * cw, -1.0, 0.0)))
        tex = _local_std(prof, max(2, int(round(0.5 * px))))
        n = max(3, int(round(3.0 * px)))
        tex_s = np.convolve(tex, np.ones(n) / n, mode="same")      # foam texture is patchy: average it
        # Smoothness of the bare conduit, measured where the thickness says "conduit".
        known = (vote_w < 0) & (np.arange(len(p)) > fit_end)
        smooth = float(np.median(tex_s[known])) if known.sum() >= 10 else float(np.percentile(tex_s[fit_end:], 25))
        vote_t = np.where(tex_s > max(1.5, 3.0 * smooth), 1.0, np.where(tex_s < 1.5 * smooth, -1.0, 0.0))
        # Coloured paint marks (yellow/red bands, dabs) carry no foam/conduit information.
        img_f = image.astype(np.float32)
        chroma = cv2.GaussianBlur(img_f.max(axis=2) - img_f.min(axis=2), (3, 3), 0)
        paint = np.median(centre.sample(chroma, band), axis=0) > 60
        paint = np.convolve(paint.astype(float), np.ones(n), mode="same") > 0     # plus a small margin
        vote_t[paint] = 0.0
        m = max(3, int(round(2.0 * px)))
        votes = np.convolve(vote_w + 0.7 * vote_t, np.ones(m) / m, mode="same")
        if debug is not None:
            debug.update(profile=p, widths=w_s, texture=tex_s, vote_w=vote_w, vote_t=vote_t, votes=votes,
                         conduit_px=cw, fit_end=fit_end, centre=centre)
        # A pad only ends at >= 2 mm of clear conduit evidence; weak or neutral patches inside it don't split it.
        conduit = np.zeros(len(p), bool)
        for s0, s1 in _runs(votes < -0.2):
            if s1 - s0 >= CONDUIT_BLOCK_MM * px:
                conduit[s0:s1] = True
        conduit[:fit_end] = True
        foams = []
        for s0, s1 in _runs(~conduit):
            positive = np.nonzero(votes[s0:s1] > 0.2)[0]
            if len(positive):
                a, b = s0 + positive[0], s0 + positive[-1] + 1
                if a > fit_end + 2 * px and b - a >= MIN_FOAM_MM * px:
                    foams.append((a, b))
        brightness_only = False
        if not foams:
            rest = p[fit_end:]
            thr = _otsu(rest)
            darker, lighter = rest[rest < thr], rest[rest >= thr]
            if len(darker) and len(lighter) and lighter.mean() - darker.mean() >= 40:
                brightness_only = True
                foams = [(s0, s1) for s0, s1 in _runs(_bridge(p > thr, int(MAX_GAP_MM * px)))
                         if s0 > fit_end + 2 * px and s1 - s0 >= MIN_FOAM_MM * px]
        det.foam_count = len(foams)
        if len(foams) < foam_index:
            raise EdgeError(f"Foam pad {foam_index} not found ({len(foams)} pad(s) along the line)")
        f0, f1 = foams[foam_index - 1]
        if f1 >= len(p) - 2 * px:
            raise EdgeError("Foam runs to the end of the guide line - extend the line past the foam")

        def foam_edge(u0: int, rising: bool, name: str) -> Edge:
            if brightness_only:
                return refine_edge(p, u0, rising, 1.0 * px, 4.0 * px, name)
            try:                                    # thickness step, where the background allows it
                return refine_edge(w_s, u0, rising, 1.0 * px, 4.0 * px, name)
            except EdgeError:
                return _texture_edge(prof, u0, rising, px)

        near = foam_edge(f0, True, "Foam start")
        far = foam_edge(f1, False, "Foam end")
        det.foam_near = edge_point("foam_near", near)
        det.foam_far = edge_point("foam_far", far)
        det.ok = True
    except (EdgeError, ValueError) as exc:
        det.error = str(exc)
    return det, scale
