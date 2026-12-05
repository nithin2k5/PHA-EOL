"""Edge finding on the 1-D thickness profile (all values in mm, positions in strip px)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class EdgeError(Exception):
    """An edge could not be located reliably."""


@dataclass
class Edge:
    u: float            # sub-pixel position along the axis (px)
    low_mm: float       # width level on the thin side
    high_mm: float      # width level on the thick side

    @property
    def step_mm(self) -> float:
        return self.high_mm - self.low_mm


@dataclass
class Segment:
    start: int          # first thick column
    end: int            # last thick column


def _region_median(w: np.ndarray, a: float, b: float) -> float:
    a, b = int(round(max(a, 0))), int(round(min(b, len(w))))
    if b - a < 2:
        return np.nan
    region = w[a:b]
    if np.mean(np.isnan(region)) > 0.3:
        return np.nan
    return float(np.nanmedian(region))


def refine_edge(w: np.ndarray, u0: float, rising: bool, inner: float, outer: float, name: str) -> Edge:
    """Sub-pixel 50 % crossing between the local width levels either side of `u0`."""
    left = _region_median(w, u0 - outer, u0 - inner)
    right = _region_median(w, u0 + inner, u0 + outer)
    if np.isnan(left) or np.isnan(right):
        raise EdgeError(f"{name}: view around the edge is blocked or background not visible")
    low, high = (left, right) if rising else (right, left)
    if high - low <= 0:
        raise EdgeError(f"{name}: no thickness step found")
    mid = 0.5 * (low + high)
    a, b = int(max(u0 - outer, 0)), int(min(u0 + outer, len(w) - 1))
    best = None
    for i in range(a, b):
        w0, w1 = w[i], w[i + 1]
        if np.isnan(w0) or np.isnan(w1) or w0 == w1:
            continue
        crosses = (w0 < mid <= w1) if rising else (w0 >= mid > w1)
        if crosses:
            u = i + (mid - w0) / (w1 - w0)
            if best is None or abs(u - u0) < abs(best - u0):
                best = u
    if best is None:
        raise EdgeError(f"{name}: edge crossing not found")
    return Edge(u=float(best), low_mm=low, high_mm=high)


def thick_segments(w: np.ndarray, threshold: float, min_len: int, max_gap: int) -> list[Segment]:
    """Runs where width > threshold. Short gaps and gaps of unknown (NaN) columns are bridged."""
    thick = np.nan_to_num(w, nan=-1.0) > threshold
    unknown = np.isnan(w)
    n = len(w)
    segs: list[Segment] = []
    i = 0
    while i < n:
        if not thick[i]:
            i += 1
            continue
        start = i
        end = i
        j = i + 1
        while j < n:
            if thick[j]:
                end = j
                j += 1
                continue
            k = j
            while k < n and not thick[k]:
                k += 1
            gap_unknown = unknown[j:k].all()
            if k < n and (k - j <= max_gap or gap_unknown):
                j = k
                continue
            break
        segs.append(Segment(start, end))
        i = end + 1
    return [s for s in segs if s.end - s.start + 1 >= min_len]


def find_rising_step(
    w: np.ndarray,
    threshold: float,
    sustain_level: float,
    sustain_len: int,
    before_level: float,
    before_len: int,
    window: tuple[int, int],
    expected: float | None,
) -> int:
    """Rising crossing of `threshold` that stays thick afterwards and was thin before.

    Picks the candidate nearest `expected`, or the first one if no expectation.
    """
    a, b = max(window[0], 1), min(window[1], len(w) - 1)
    candidates: list[int] = []
    for i in range(a, b):
        w0, w1 = w[i - 1], w[i]
        if np.isnan(w0) or np.isnan(w1) or not (w0 < threshold <= w1):
            continue
        after = w[i:i + sustain_len]
        if len(after) < sustain_len or np.mean(np.nan_to_num(after, nan=0.0) > sustain_level) < 0.85:
            continue
        before = w[max(i - before_len, 0):i]
        if len(before) == 0 or np.all(np.isnan(before)) or np.nanmedian(before) >= before_level:
            continue
        candidates.append(i)
    if not candidates:
        raise EdgeError("Fitting: start of fitting not found")
    if expected is None:
        return candidates[0]
    return min(candidates, key=lambda c: abs(c - expected))
