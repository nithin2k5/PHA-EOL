"""Find the component and its longitudinal axis.

A cylinder seen from the side has two silhouette edges that are symmetric
about its axis, with opposite gradient signs (dark-on-light or light-on-dark,
either way). ``edge_pair_map`` scores every point by how strongly it is the
midpoint of such a pair; a line search over the allowed tilt range then picks
the straight line that is supported along most of its length, and a robust
fit at full resolution refines it.

A cable is rarely perfectly straight. Within ``max_bend_px`` of that line the
actual centre line is then traced (a smooth path through the edge-pair
scores), and the axis carries it as a per-position offset ("bend"): points,
profiles and projections all follow the part, not the chord.

A cap needn't lie in line with its cable either: it can turn at its sleeve,
where the cable goes into it. The cable's line is then found from the cable
alone, and from the sleeve outwards the axis runs along the located cap (its
"joint"), so the cap is measured straight whichever way it points.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import DetectionSettings


class DetectionError(Exception):
    """Raised when the component or a boundary cannot be found reliably."""


@dataclass
class Joint:
    """Where the axis turns from the cable's direction to the cap's."""
    s: float  # position along the axis: the cap lies before it
    point: np.ndarray  # image point of the cap's centre line there
    u: np.ndarray  # unit vector along the cap, from its tip towards the cable

    @property
    def n(self) -> np.ndarray:
        return np.array([-self.u[1], self.u[0]])


@dataclass
class Axis:
    origin: np.ndarray  # image point at s = 0
    u: np.ndarray  # unit vector along the axis, from cap towards foam
    length: float  # usable length in px (s in [0, length])
    bend: np.ndarray | None = None  # centre-line offset along n at s = 0, 1, 2, ... (None = straight)
    joint: Joint | None = None  # the cap's own direction (None = in line with the cable)

    def offset(self, s):
        if self.bend is None:
            return np.zeros_like(np.asarray(s, float))
        return np.interp(s, np.arange(len(self.bend), dtype=float), self.bend)

    @property
    def n(self) -> np.ndarray:
        return np.array([-self.u[1], self.u[0]])

    @property
    def angle_deg(self) -> float:
        return math.degrees(math.atan2(self.u[1], self.u[0]))

    def normal(self, s: float) -> np.ndarray:
        """Unit vector across the part at ``s``."""
        return self.joint.n if self.joint is not None and s < self.joint.s else self.n

    def point(self, s: float, t: float = 0.0) -> np.ndarray:
        if self.joint is not None and s < self.joint.s:
            return self.joint.point + (s - self.joint.s) * self.joint.u + t * self.joint.n
        return self.origin + s * self.u + (t + float(self.offset(s))) * self.n

    def project(self, p) -> tuple[float, float]:
        d = np.asarray(p, float) - self.origin
        s = float(d @ self.u)
        if self.joint is not None and s < self.joint.s:
            d = np.asarray(p, float) - self.joint.point
            along = float(d @ self.joint.u)
            return self.joint.s + min(along, 0.0), float(d @ self.joint.n)
        return s, float(d @ self.n) - float(self.offset(s))


def sample_strip(image: np.ndarray, origin, u, n, length: float, t_min: float, t_max: float,
                 interp: int = cv2.INTER_LINEAR, bend: np.ndarray | None = None,
                 joint: Joint | None = None) -> np.ndarray:
    """Resample ``image`` on the grid origin + s*u + (t + bend(s))*n (rows = t, columns = s);
    before ``joint``, along the cap instead."""
    s = np.arange(0.0, max(1.0, length), 1.0, dtype=np.float32)
    t = np.arange(t_min, t_max + 1e-6, 1.0, dtype=np.float32)
    S, T = np.meshgrid(s, t)
    if bend is not None:
        T = T + np.interp(s, np.arange(len(bend), dtype=float), bend).astype(np.float32)[None, :]
    mx = (origin[0] + S * u[0] + T * n[0]).astype(np.float32)
    my = (origin[1] + S * u[1] + T * n[1]).astype(np.float32)
    cap = 0 if joint is None else int(np.clip(np.ceil(joint.s), 0, len(s)))
    if cap:
        S, T = np.meshgrid(s[:cap] - np.float32(joint.s), t)
        mx[:, :cap] = joint.point[0] + S * joint.u[0] + T * joint.n[0]
        my[:, :cap] = joint.point[1] + S * joint.u[1] + T * joint.n[1]
    # Only the part of the picture the strip lies on is converted, unless it
    # reaches past the picture's edges, where the picture is mirrored
    x0, y0 = int(np.floor(mx.min())) - 1, int(np.floor(my.min())) - 1
    x1, y1 = int(np.ceil(mx.max())) + 2, int(np.ceil(my.max())) + 2
    if x0 >= 0 and y0 >= 0 and x1 <= image.shape[1] and y1 <= image.shape[0]:
        image = image[y0:y1, x0:x1]
        mx, my = mx - np.float32(x0), my - np.float32(y0)
    src = np.ascontiguousarray(image, dtype=np.float32)
    return cv2.remap(src, mx, my, interp, borderMode=cv2.BORDER_REFLECT)


def vertical_gradient(strip: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """d/dt of the strip in grey levels per pixel."""
    sm = cv2.GaussianBlur(strip, (0, 0), sigma) if sigma > 0 else strip
    return cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3) / 8.0


def edge_pair_map(gy: np.ndarray, radii) -> tuple[np.ndarray, np.ndarray]:
    """Score of each pixel being the centre of an opposite-signed edge pair.

    Returns (score, radius) arrays; score is the geometric mean of the two
    edge strengths for the best radius.
    """
    radii = list(radii)
    h = gy.shape[0]
    rmax = max(radii)
    pad = np.pad(gy, ((rmax, rmax), (0, 0)))
    best = np.zeros_like(gy, dtype=np.float32)
    best_r = np.zeros(gy.shape, np.int16)
    for r in radii:
        prod = -pad[rmax - r: rmax - r + h] * pad[rmax + r: rmax + r + h]
        better = prod > best
        best[better] = prod[better]
        best_r[better] = r
    return np.sqrt(best), best_r


def _pair_products(gy: np.ndarray, centre: int, reach: int, radii) -> np.ndarray:
    """The strongest opposite-signed edge pair, over ``radii``, about each of
    the rows ``centre - reach`` to ``centre + reach``: the product of the two."""
    lo, hi = centre - reach, centre + reach + 1
    best = np.zeros((hi - lo, gy.shape[1]), np.float32)
    prod = np.empty_like(best)
    minus = -gy
    for r in radii:
        np.multiply(minus[lo - r:hi - r], gy[lo + r:hi + r], out=prod)
        np.maximum(best, prod, out=best)
    return best


def edge_threshold(gy: np.ndarray, sensitivity: float) -> float:
    """Minimum edge-pair score counted as a real silhouette edge."""
    noise = 1.4826 * float(np.median(np.abs(gy))) + 1e-3
    k = 6.0 - 4.0 * float(np.clip(sensitivity, 0, 1))
    return max(3.0, k * noise)


def _robust_line(x: np.ndarray, y: np.ndarray, w: np.ndarray, tol: float, iters: int = 4):
    keep = np.ones_like(x, dtype=bool)
    m, b = 0.0, float(np.median(y))
    for _ in range(iters):
        if keep.sum() < 5:
            break
        m, b = np.polyfit(x[keep], y[keep], 1, w=np.sqrt(w[keep]))
        res = np.abs(y - (m * x + b))
        new_keep = res <= max(tol, 2.5 * float(np.median(res[keep])))
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    return float(m), float(b), keep


def _best_line(csum: np.ndarray, angles, xc: float, through=None) -> tuple[float, float, int]:
    """Best straight line through a score map for each candidate angle.

    ``csum`` is the column-wise cumulative sum of the map (with a leading
    zero column). Columns that share the same integer row shift form
    contiguous blocks, so each block's contribution is a difference of two
    cumulative columns. ``through``: optional (x, y, tol); only lines passing
    within ``tol`` rows of (x, y) are considered. Returns (score, angle_deg,
    row at the centre column).
    """
    h = csum.shape[0]
    w = csum.shape[1] - 1
    xs = np.arange(w)
    best = (-1.0, 0.0, 0)
    for ang in angles:
        shift = np.round(math.tan(math.radians(ang)) * (xs - xc)).astype(int)
        change = np.nonzero(np.diff(shift))[0] + 1
        starts = np.concatenate([[0], change])
        ends = np.concatenate([change, [w]])
        k = shift[starts]
        blocks = csum[:, ends] - csum[:, starts]  # (h, nb)
        K = int(np.abs(k).max())
        padded = np.pad(blocks, ((K, K), (0, 0)))
        rows = np.arange(h)[:, None] + k[None, :] + K
        line = padded[rows, np.arange(len(k))[None, :]].sum(axis=1)
        if through is not None:
            px, py, tol = through
            row_at_p = np.arange(h) + math.tan(math.radians(ang)) * (px - xc)
            line = np.where(np.abs(row_at_p - py) <= tol, line, -1.0)
        i = int(np.argmax(line))
        if line[i] > best[0]:
            best = (float(line[i]), float(ang), i)
    return best


@dataclass
class AxisResult:
    axis: Axis
    tilt_deg: float
    support: float  # fraction of the strip length with a detected silhouette
    roi_px: tuple[int, int, int, int]


class ComponentDetector:
    SEARCH_MAX_DIM = 700  # coarse line search runs on a strip at most this long
    MIN_SUPPORT = 0.2

    def __init__(self, settings: DetectionSettings):
        self.cfg = settings

    def find_axis(self, gray: np.ndarray, roi_px: tuple[int, int, int, int], anchor=None) -> AxisResult:
        """``anchor``: optional (tip, tail) image points of a located cap. The
        cable's line is made to pass through its tail, where the cable goes
        into it, and the axis runs along the cap from there to its tip."""
        cfg = self.cfg
        x0, y0, x1, y1 = roi_px
        if x1 - x0 < 20 or y1 - y0 < 10:
            raise DetectionError("Region of interest is too small.")
        a0 = math.radians(cfg.expected_angle_deg)
        u0 = np.array([math.cos(a0), math.sin(a0)])
        n0 = np.array([-u0[1], u0[0]])
        c = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0])
        corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], float) - c
        s_vals, t_vals = corners @ u0, corners @ n0
        s_min, s_max, t_min, t_max = s_vals.min(), s_vals.max(), t_vals.min(), t_vals.max()
        origin0 = c + s_min * u0
        length = float(s_max - s_min)

        # --- coarse search on a down-scaled strip covering the whole ROI
        strip = sample_strip(gray, origin0, u0, n0, length, t_min, t_max)
        f = min(1.0, self.SEARCH_MAX_DIM / max(strip.shape))
        small = cv2.resize(strip, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else strip
        r_lo = max(1, int(round(cfg.min_half_width_px * f)))
        r_hi = max(r_lo + 1, int(round(cfg.max_half_width_px * f)))
        gy = vertical_gradient(small, 1.0)
        score, _ = edge_pair_map(gy, range(r_lo, r_hi + 1))
        thr = edge_threshold(gy, cfg.sensitivity)
        sat = np.clip(score / (2.0 * thr), 0, 1)
        h, w = sat.shape
        xs = np.arange(w)
        xc = (w - 1) / 2.0
        # Search wider than the allowed tilt so an over-tilted part is reported as such.
        search = max(2 * cfg.max_tilt_deg, 20.0)
        csum = np.concatenate([np.zeros((h, 1), np.float32), np.cumsum(sat, axis=1, dtype=np.float32)], axis=1)
        through = None
        if anchor is not None:
            # A located cap: in a busy frame the strongest straight line may be
            # another cable or a fixture edge, so consider only lines through the cap's
            # tail. Not through its middle: the cap may be turned.
            end = np.asarray(anchor[1], float) - origin0
            through = (float(end @ u0) * f, float(end @ n0 - t_min) * f, max(2.0, cfg.max_center_offset_px * f))
            # Only the cable past it has a say in the cable's direction
            sat[:, :int(np.clip(through[0], 0, w - 1))] = 0.0
        best = _best_line(csum, np.arange(-search, search + 1e-9, 1.0), xc, through)
        fine = np.arange(best[1] - 1.0, best[1] + 1.0 + 1e-9, 0.125)
        best = max(best, _best_line(csum, fine, xc, through))
        if best[0] <= 0:
            raise DetectionError("No component found in the region of interest.")
        _, ang, row0 = best
        m_s = math.tan(math.radians(ang))
        line_y = row0 + m_s * (xs - xc)
        # per-column centre near the coarse line, then robust fit
        win = 2
        cols, cents, wts = [], [], []
        for x in range(0 if through is None else int(np.clip(through[0], 0, w - 1)), w):
            yc = int(round(line_y[x]))
            lo, hi = max(0, yc - win), min(h, yc + win + 1)
            if hi <= lo:
                continue
            j = lo + int(np.argmax(score[lo:hi, x]))
            if score[j, x] >= thr:
                cols.append(x); cents.append(j); wts.append(score[j, x])
        if len(cols) < max(5, 0.1 * w):
            raise DetectionError("Component silhouette not found: check lighting, focus and the ROI.")
        m, b, _ = _robust_line(np.array(cols, float), np.array(cents, float), np.array(wts, float), 1.5)
        # back to full-resolution strip coordinates, then to the image
        m_full, b_full = m, b / f
        origin = origin0 + (t_min + b_full) * n0
        u = u0 + m_full * n0
        u /= np.linalg.norm(u)
        axis = Axis(origin, u, length)

        # --- refinement at full resolution around the coarse axis
        axis, support = self._refine(gray, axis, anchor)
        if anchor is not None:
            tip, tail = (np.asarray(p, float) for p in anchor)
            along = (tail - tip) / max(1e-6, float(np.linalg.norm(tail - tip)))
            axis.joint = Joint(axis.project(tail)[0], tail, along)
        tilt = (axis.angle_deg - cfg.expected_angle_deg + 180.0) % 360.0 - 180.0
        if abs(tilt) > cfg.max_tilt_deg and anchor is not None:
            # The line was made to pass through the located cap: a steep line
            # means the match is not on the cable (a fixture or another part).
            raise DetectionError(
                "Cap not found on the cable: the best match to the taught cap is not on a cable at the "
                "expected orientation. Check that the cap is visible and that the taught cap is for "
                "this part type.")
        if abs(tilt) > cfg.max_tilt_deg:
            raise DetectionError(
                f"Component is tilted {tilt:+.1f} deg from the expected orientation "
                f"(limit {cfg.max_tilt_deg:.1f} deg). Reposition the part.")
        if support < self.MIN_SUPPORT:
            raise DetectionError(
                f"Component could not be identified reliably (silhouette visible along "
                f"{support:.0%} of the ROI). Check focus, lighting and the ROI.")
        return AxisResult(axis, tilt, support, roi_px)

    def _centre_scores(self, gray: np.ndarray, axis: Axis):
        """Best edge-pair score within +-max_center_offset of the axis, per column."""
        cfg = self.cfg
        d = cfg.max_center_offset_px
        radii = np.arange(cfg.min_half_width_px, cfg.max_half_width_px + 1)
        half = cfg.max_half_width_px + d + 3
        strip = sample_strip(gray, axis.origin, axis.u, axis.n, axis.length, -half, half)
        gy = vertical_gradient(strip, 1.0)
        thr = edge_threshold(gy, cfg.sensitivity)
        offs = np.arange(-d, d + 1)
        best = np.sqrt(_pair_products(gy, half, d, radii))
        return (offs[np.argmax(best, axis=0)]).astype(float), best.max(axis=0), thr

    def _refine(self, gray: np.ndarray, axis: Axis, anchor=None) -> tuple[Axis, float]:
        offsets, best, thr = self._centre_scores(gray, axis)
        ok = best >= thr
        if anchor is not None:
            start = int(np.clip(axis.project(anchor[1])[0], 0, len(ok) - 1))
            support = float(ok[start:].mean())
            ok[:start] = False
        else:
            support = float(ok.mean())
        if ok.sum() < 5:
            return axis, support
        s = np.nonzero(ok)[0].astype(float)
        m, b, _ = _robust_line(s, offsets[ok], best[ok], 1.0)
        origin = axis.point(0.0, b)
        u = axis.u + m * axis.n
        u /= np.linalg.norm(u)
        straight = Axis(origin, u, axis.length)
        bend, bent_support = self._trace_bend(gray, straight, anchor)
        if bend is None:
            return straight, support
        if anchor is not None:
            # The straight line through the whole of the traced cable: the
            # one fitted above follows whichever stretch of a bent cable
            # shows best, and that changes from picture to picture
            start = int(np.clip(straight.project(anchor[1])[0], 0, len(bend) - 2))
            at = np.arange(len(bend), dtype=float)
            m, b = np.polyfit(at[start:], bend[start:], 1)
            origin, u = straight.point(0.0) + b * straight.n, straight.u + m * straight.n
            bend = bend - (m * at + b)
            u = u / np.linalg.norm(u)
        return Axis(origin, u, axis.length, bend), max(support, bent_support)

    BEND_MIN_PX = 1.0  # smaller deviations are left to the straight axis

    def _trace_bend(self, gray: np.ndarray, axis: Axis, anchor=None) -> tuple[np.ndarray | None, float]:
        """Smooth centre-line offset from the straight axis, or None if straight.

        Dynamic programming finds the path through the edge-pair scores that
        collects the most support while moving at most 1 px sideways per px
        along the axis and paying for every move, so it follows the cable and
        stays put where nothing is visible instead of chasing clutter.
        """
        cfg = self.cfg
        D = int(cfg.max_bend_px)
        if D <= cfg.max_center_offset_px:
            return None, 0.0
        radii = np.arange(cfg.min_half_width_px, cfg.max_half_width_px + 1)
        half = cfg.max_half_width_px + D + 3
        strip = sample_strip(gray, axis.origin, axis.u, axis.n, axis.length, -half, half)
        gy = vertical_gradient(strip, 1.0)
        thr = edge_threshold(gy, cfg.sensitivity)
        offs = np.arange(-D, D + 1)
        best = _pair_products(gy, half, D, radii)
        sat = np.clip(np.sqrt(best) / (2.0 * thr), 0, 1)
        sat[sat < 0.5] = 0.0  # below the detection threshold
        n_off, width = sat.shape
        if anchor is not None:
            # A located cap: the cable goes into it at its tail. What lies
            # before that is the cap, which may be turned.
            s_tail, t_tail = axis.project(anchor[1])
            if abs(t_tail) > D - 2:
                raise DetectionError("The located cap is not on the cable line found in the image. "
                                     "Check the ROI and the taught cap.")
            first = int(np.clip(np.ceil(s_tail), 0, width - 1))
            near = np.abs(offs - t_tail) <= cfg.max_center_offset_px
            sat[:, :first] = 0.0
            sat[:, first:first + 5] = np.where(near, 3.0, 0.0)[:, None]
        move, drift = 0.15, 0.004 * np.abs(offs)
        acc = sat[:, 0] - drift
        back = np.zeros((n_off, width), np.int8)
        up, down = np.full(n_off, -np.inf), np.full(n_off, -np.inf)
        gain = sat.T
        for x in range(1, width):
            np.subtract(acc[:-1], move, out=up[1:])  # came from offset - 1
            np.subtract(acc[1:], move, out=down[:-1])  # came from offset + 1
            top = np.maximum(acc, up)
            choice = (up > acc).astype(np.int8)
            choice[down > top] = 2
            acc = np.maximum(top, down) + gain[x] - drift
            back[:, x] = choice
        k = int(np.argmax(acc))
        path = np.empty(width, int)
        for x in range(width - 1, -1, -1):
            path[x] = k
            k += (0, -1, 1)[back[k, x]]
        on = sat[path, np.arange(width)] > 0
        if on.sum() < max(5, 0.1 * width):
            return None, 0.0
        # Weighted smoothing over the supported columns only.
        w = on.astype(np.float32)
        sig = 15.0
        num = cv2.GaussianBlur((offs[path] * w).reshape(1, -1).astype(np.float32), (0, 0), sig).ravel()
        den = cv2.GaussianBlur(w.reshape(1, -1), (0, 0), sig).ravel()
        good = den > 1e-3
        xs = np.arange(width, dtype=float)
        bend = np.interp(xs, xs[good], num[good] / den[good])
        if np.max(np.abs(bend)) < self.BEND_MIN_PX:
            return None, 0.0
        return bend, float(on.mean())
