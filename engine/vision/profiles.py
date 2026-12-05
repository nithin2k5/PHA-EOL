"""Thickness profile of the part along the cable axis."""
from __future__ import annotations

import numpy as np


def width_profile(strip_score: np.ndarray, strip_ignore: np.ndarray, centre_tol: int) -> np.ndarray:
    """Width (px, sub-pixel) of the part run crossing the axis, for every strip column.

    NaN = unknown: the column is in an ignore zone, or the part run touches the strip border
    (background not visible, e.g. bare steel behind the cable).
    0 = no part on the axis.
    """
    rows, cols = strip_score.shape
    c = rows // 2
    binary = strip_score > 0.5
    out = np.zeros(cols, np.float64)
    for u in range(cols):
        col = binary[:, u]
        if strip_ignore[c, u]:
            out[u] = np.nan
            continue
        if col[c]:
            seed = c
        else:
            lo, hi = max(c - centre_tol, 0), min(c + centre_tol + 1, rows)
            hits = np.nonzero(col[lo:hi])[0]
            if len(hits) == 0:
                continue
            seed = lo + hits[np.argmin(np.abs(hits + lo - c))]
        a = seed
        while a > 0 and col[a - 1]:
            a -= 1
        b = seed + 1
        while b < rows and col[b]:
            b += 1
        if a == 0 or b == rows or strip_ignore[a:b, u].any():
            out[u] = np.nan
            continue
        out[u] = float(strip_score[max(a - 2, 0):min(b + 2, rows), u].sum())
    return out


def nan_median_filter(values: np.ndarray, size: int) -> np.ndarray:
    """1-D median filter that ignores NaN (result is NaN where the window is mostly NaN)."""
    size = max(1, int(size) | 1)
    if size == 1:
        return values.copy()
    half = size // 2
    padded = np.pad(values, half, mode="constant", constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, size)
    valid = np.sum(~np.isnan(windows), axis=1)
    out = np.full(values.shape, np.nan)
    ok = valid > half
    if ok.any():
        out[ok] = np.nanmedian(windows[ok], axis=1)
    return out
