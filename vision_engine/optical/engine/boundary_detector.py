"""Profiles along the component axis and boundary localisation helpers.

The component is resampled into a straight strip (columns = position along
the axis, rows = distance across it). For every column we measure:

* half-width   - radius of the silhouette from the symmetric edge pair
* edge score   - strength of that silhouette (low = hidden / low contrast)
* texture      - mean |Laplacian| inside the silhouette (foam is textured)
* lightness    - L* inside the silhouette (from LAB)
* chroma       - colour saturation inside the silhouette (from LAB)

Cap, conduit and foam differ in a combination of these, so boundaries are
found as steps in the combined profiles rather than from any single colour.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .component_detector import Axis, edge_threshold, sample_strip, vertical_gradient
from .config import DetectionSettings


@dataclass
class AxialProfiles:
    half_width: np.ndarray  # px, NaN where no silhouette was found
    edge_score: np.ndarray
    offset: np.ndarray  # centre offset of the silhouette from the axis, px
    texture: np.ndarray
    lightness: np.ndarray
    chroma: np.ndarray
    valid: np.ndarray  # silhouette with a measurable width
    present: np.ndarray  # some line-like structure on the axis (may be too thin to measure)
    edge_thr: float
    strip_gray: np.ndarray  # enhanced (contrast-normalised) strip, for detection
    strip_linear: np.ndarray  # linear greyscale strip, for sub-pixel localisation
    half_height: int
    # Lightness (L*, 0..100) of the component's surface on its centre line,
    # in a band narrower than the conduit: what the part itself looks like
    # there, whatever the silhouette width says (fixtures behind it disturb it).
    core_lightness: np.ndarray | None = None
    # strip_linear sampled on the straight axis, without the traced bend:
    # where the part's outline is hidden the traced line can stray off it
    strip_straight: np.ndarray | None = None
    straight_half: int = 0  # its rows either side of the axis
    bend: np.ndarray | None = None  # the traced centre line off that axis

    @property
    def length(self) -> int:
        return len(self.half_width)


def nan_median_filter(x: np.ndarray, size: int) -> np.ndarray:
    if size <= 1:
        return x.copy()
    pad = size // 2
    xp = np.pad(x, pad, mode="edge")
    win = sliding_window_view(xp, size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows stay NaN
        return np.nanmedian(win, axis=1)


def fill_gaps(x: np.ndarray, max_gap: int, bridgeable: np.ndarray | None = None,
              max_rel_step: float | None = None) -> np.ndarray:
    """Linearly interpolate NaN runs of at most ``max_gap`` between finite values.

    With ``bridgeable``, only gaps made entirely of bridgeable columns are
    filled; with ``max_rel_step``, only gaps whose two sides differ by at most
    that fraction (i.e. gaps inside one homogeneous section).
    """
    out = x.astype(float).copy()
    for s, e in runs(np.isnan(out)):
        if s == 0 or e == len(out) or e - s > max_gap:
            continue
        if bridgeable is not None and not bridgeable[s:e].all():
            continue
        a, b = out[s - 1], out[e]
        if max_rel_step is not None and abs(a - b) > max_rel_step * max(a, b):
            continue
        out[s:e] = np.linspace(a, b, e - s + 2)[1:-1]
    return out


def smooth(x: np.ndarray, size: int) -> np.ndarray:
    if size <= 1:
        return x.astype(float).copy()
    k = np.ones(size) / size
    return np.convolve(np.pad(x.astype(float), size // 2, mode="edge"), k, mode="valid")[: len(x)]


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of True runs."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.nonzero(d == 1)[0].tolist(), np.nonzero(d == -1)[0].tolist()))


def close_gaps(mask: np.ndarray, max_gap: int, bridgeable: np.ndarray | None = None) -> np.ndarray:
    """Fill False gaps of at most ``max_gap`` between True runs.

    With ``bridgeable``, only gaps made entirely of bridgeable columns are filled.
    """
    out = mask.astype(bool).copy()
    r = runs(out)
    for (s0, e0), (s1, _) in zip(r, r[1:]):
        if s1 - e0 <= max_gap and (bridgeable is None or bridgeable[e0:s1].all()):
            out[e0:s1] = True
    return out


def remove_short(mask: np.ndarray, min_len: int) -> np.ndarray:
    out = mask.astype(bool).copy()
    for s, e in runs(out):
        if e - s < min_len:
            out[s:e] = False
    return out


def refine_step(signal: np.ndarray, coarse: float, window: int, rising: bool) -> float:
    """Sub-pixel position of the steepest rise (or fall) near ``coarse``.

    Positions are in column units where a step between columns i-1 and i
    is reported as i - 0.5.
    """
    d = np.gradient(signal.astype(float))
    if not rising:
        d = -d
    n = len(d)
    lo = max(1, int(np.floor(coarse - window)))
    hi = min(n - 2, int(np.ceil(coarse + window)))
    if hi < lo:
        return float(coarse)
    j = lo + int(np.argmax(d[lo: hi + 1]))
    if d[j] <= 0:
        return float(coarse)
    y0, y1, y2 = d[j - 1], d[j], d[j + 1]
    denom = y0 - 2 * y1 + y2
    delta = 0.0 if abs(denom) < 1e-12 else float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    return j + delta


def refine_end_face(prof: "AxialProfiles", coarse: float, r_small: float, r_big: float,
                    window: int) -> tuple[float, float]:
    """Locate the end face of a thick section (cap tip, foam ends) precisely.

    Where a thick section ends, the image changes along the axis in the band
    between the thin radius (conduit or wire) and the thick radius. The mean
    |d/ds| over that band peaks at the physical end face. Returns
    (position, peak strength relative to the band's median); keeps
    ``coarse`` when no clear peak is found.
    """
    strip = prof.strip_linear
    gx = np.abs(cv2.Sobel(cv2.GaussianBlur(strip, (0, 0), 0.7), cv2.CV_32F, 1, 0, ksize=3) / 8.0)
    span = r_big - r_small
    r_in, r_out = r_small + 0.25 * span, r_big - 0.15 * span
    t = np.arange(strip.shape[0]) - prof.half_height
    band = (np.abs(t) >= r_in) & (np.abs(t) <= r_out)
    if band.sum() < 2:
        return float(coarse), 0.0
    both = _face_peak(gx[band].mean(axis=0), coarse, window)
    # A face cut at a slant meets the upper and lower silhouette at different
    # positions: locate it in each half and take the middle, so the result
    # does not jump between the two ends of the slant.
    upper = band & (t < 0)
    lower = band & (t > 0)
    if upper.any() and lower.any():
        w_half = max(window, int(round(0.5 * r_big)))  # a slant can reach about one radius
        a = _face_peak(gx[upper].mean(axis=0), coarse, w_half)
        b = _face_peak(gx[lower].mean(axis=0), coarse, w_half)
        if a[1] >= 1.5 and b[1] >= 1.5 and abs(a[0] - b[0]) <= max(2.0 * window, r_big):
            return 0.5 * (a[0] + b[0]), min(a[1], b[1])
    return both


def _face_peak(sig: np.ndarray, coarse: float, window: int) -> tuple[float, float]:
    n = len(sig)
    lo = max(1, int(np.floor(coarse - window)))
    hi = min(n - 2, int(np.ceil(coarse + window)))
    if hi < lo:
        return float(coarse), 0.0
    seg = sig[lo:hi + 1]
    base = float(np.median(sig[max(0, lo - 3 * window): min(n, hi + 3 * window)])) + 1e-6
    # Strong local maxima; the one nearest the coarse estimate wins, so marks
    # or holes inside a section cannot pull the boundary away from its edge.
    peaks = [lo + i for i in range(1, len(seg) - 1)
             if seg[i] >= 0.6 * seg.max() and seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1]]
    j = min(peaks, key=lambda k: abs(k - coarse)) if peaks else lo + int(np.argmax(seg))
    strength = float(sig[j] / base)
    if strength < 1.5:
        return float(coarse), strength
    y0, y1, y2 = sig[j - 1], sig[j], sig[j + 1]
    denom = y0 - 2 * y1 + y2
    delta = 0.0 if abs(denom) < 1e-12 else float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    return j + delta, strength


def step_contrast(signal: np.ndarray, pos: float, width: int, rising: bool) -> float:
    """0..1 contrast between the mean of ``signal`` on both sides of ``pos``."""
    p = int(round(pos))
    a = signal[max(0, p - width): p]
    b = signal[p: min(len(signal), p + width)]
    if len(a) == 0 or len(b) == 0:
        return 0.0
    lo, hi = (a.mean(), b.mean()) if rising else (b.mean(), a.mean())
    return float(np.clip((hi - lo) / (abs(hi) + abs(lo) + 1e-6), 0, 1))


# Rows more that the straight strip takes in either side: a bent cable's foam
# lies that much off the straight line, and not the same on every part
STRAIGHT_EXTRA = 16


def compute_profiles(gray: np.ndarray, lab: np.ndarray, axis: Axis, cfg: DetectionSettings,
                     linear: np.ndarray | None = None) -> AxialProfiles:
    """``gray`` is the enhanced image used for detection; ``linear`` the plain
    greyscale used to place edges (tone mapping such as CLAHE shifts the
    gradient peak of a blurred edge)."""
    d_max = cfg.max_center_offset_px
    radii = np.arange(cfg.min_half_width_px, cfg.max_half_width_px + 1)
    half = int(cfg.max_half_width_px + d_max + 3)
    bend = axis.bend
    strip = sample_strip(gray, axis.origin, axis.u, axis.n, axis.length, -half, half, bend=bend,
                         joint=axis.joint)
    lab_strip = sample_strip(lab, axis.origin, axis.u, axis.n, axis.length, -half, half, bend=bend,
                             joint=axis.joint)
    lin_strip = strip if linear is None else sample_strip(linear, axis.origin, axis.u, axis.n, axis.length,
                                                          -half, half, bend=bend, joint=axis.joint)
    straight_half = half + STRAIGHT_EXTRA
    straight = sample_strip(
        gray if linear is None else linear, axis.origin, axis.u, axis.n, axis.length,
        -straight_half, straight_half, joint=axis.joint)
    gy = vertical_gradient(strip, 0.8)
    thr = edge_threshold(gy, cfg.sensitivity)
    c0 = half
    width = strip.shape[1]

    # scores[d, r, x] for silhouette centre offset d and radius r
    offs = np.arange(-d_max, d_max + 1)
    top = np.stack([gy[c0 + offs - r] for r in radii], axis=1)  # (nd, nr, W)
    bot = np.stack([gy[c0 + offs + r] for r in radii], axis=1)
    scores = np.sqrt(np.maximum(-top * bot, 0.0))
    per_r = scores.max(axis=0)  # (nr, W)
    best_d = offs[scores.argmax(axis=0)]  # (nr, W)
    peak = per_r.max(axis=0)
    # Outermost local maximum (over radius) that is nearly as strong as the
    # strongest one: the silhouette, not inner texture or highlights, and the
    # edge itself rather than its blurred shoulder.
    padded = np.pad(per_r, ((1, 1), (0, 0)), constant_values=-1.0)
    local_max = (per_r >= padded[:-2]) & (per_r >= padded[2:])
    strong = local_max & (per_r >= 0.6 * peak[None, :])
    idx = len(radii) - 1 - np.argmax(strong[::-1], axis=0)
    cols = np.arange(width)
    r_px = radii[idx].astype(float)
    inner = (idx > 0) & (idx < len(radii) - 1)
    y0 = per_r[np.clip(idx - 1, 0, len(radii) - 1), cols]
    y1 = per_r[idx, cols]
    y2 = per_r[np.clip(idx + 1, 0, len(radii) - 1), cols]
    denom = y0 - 2 * y1 + y2
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.where(inner & (np.abs(denom) > 1e-9), np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5), 0.0)
    r_px += delta
    offset = best_d[idx, cols].astype(float)
    # A radius pinned at the lower search bound is not resolved (bare wire,
    # a highlight stripe): there is a line there, but no measurable body.
    valid = (peak >= thr) & (idx > 0)
    half_width = np.where(valid, r_px, np.nan)
    half_width = nan_median_filter(half_width, 5)

    # Inner band (the component's own surface) for texture and colour.
    typical = np.nanmedian(half_width) if np.any(valid) else cfg.min_half_width_px
    band_r = np.where(valid, 0.6 * r_px, 0.6 * typical)
    band_r = np.maximum(band_r, 1.0)
    t = np.arange(strip.shape[0])[:, None] - c0
    mask = np.abs(t - offset[None, :]) <= band_r[None, :]
    msum = np.maximum(mask.sum(axis=0), 1)
    lap = np.abs(cv2.Laplacian(strip, cv2.CV_32F, ksize=3))
    texture = (lap * mask).sum(axis=0) / msum
    L = lab_strip[..., 0] * (100.0 / 255.0)
    chroma = np.hypot(lab_strip[..., 1] - 128.0, lab_strip[..., 2] - 128.0)
    lightness = (L * mask).sum(axis=0) / msum
    chroma_p = (chroma * mask).sum(axis=0) / msum

    # Centre-line band, narrower than the thinnest common width (the conduit).
    hw_ok = half_width[~np.isnan(half_width)]
    core_r = max(1.0, 0.4 * float(np.percentile(hw_ok, 20))) if hw_ok.size else 1.0
    core = np.abs(t[:, 0]) <= core_r
    core_l = lab_strip[core][..., 0].mean(axis=0) * (100.0 / 255.0)

    win = max(3, int(round(typical)) | 1)
    return AxialProfiles(
        half_width=half_width,
        edge_score=peak,
        offset=offset,
        texture=smooth(texture, win),
        lightness=smooth(lightness, 3),
        chroma=smooth(chroma_p, 3),
        valid=valid,
        present=peak >= thr,
        edge_thr=thr,
        strip_gray=strip,
        strip_linear=lin_strip,
        half_height=half,
        core_lightness=core_l,
        strip_straight=straight,
        straight_half=straight_half,
        bend=bend,
    )
