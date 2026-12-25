"""Find the cap by its taught appearance ("Teach cap").

The operator cuts the cap out of one image once, tightly, starting exactly at
its tip. Each inspection searches the region of interest for the best match
to that reference, over rotations (the cable's allowed tilt, or the cap's own
turn at its sleeve, ``cap_max_turn_deg``) and size changes, with normalised
correlation. A coarse search on a reduced image is followed by a fine one
around the best candidate at full resolution. The region is turned onto a
picture big enough to hold all of it, and the outline of a turned cap is
taken along the cap (see edge_tensor), as the taught cap's is.

Caps come in any colour, and the same part type may be made with differently
coloured caps, so the match does not compare colours or grey levels: a pink
cap is lighter than a black conduit, a black one is not, and a white one may
be lighter than the background where a dark one is darker. It compares the
cap's outline instead: the strength of colour edges (in L*a*b*, so a cap that
differs from its surroundings only in hue still has edges), without their
sign, on a log scale tied to the image's own edge noise so that a strong
black/grey edge and a weaker pink/grey one count alike. Edges across the
cable (the tip, collars, the step to the conduit) and edges along it are kept
apart and the score leans on the former: they come from the cap's shape
alone, while the long edges include the cylinder's colour-dependent shading
and highlights. A cap must also be thicker than the conduit
(``cap_detector.cap_from_match``).

The match gives the cap's tip and tail ends; the boundary detector then
places P1 precisely on the tip's end face. A match below ``cap_match_min``
is reported as "cap not found", never guessed.
"""
from __future__ import annotations

import base64
import math
from dataclasses import dataclass

import cv2
import numpy as np

from .component_detector import DetectionError
from .config import DetectionSettings


# Context kept around the taught box: the tip's end face lies on the box edge,
# and an edge on the border of an image cannot be measured.
CONTEXT_PX = 6
# Only the rows about the cap's middle are matched: this share of the taught
# box's height either side, and at most this share of its length. A fixture's
# blocks close beside the cap would come into the box otherwise, and they don't
# move with it: a cap a few pixels from where it was taught then matches badly,
# or is pulled back towards them.
CORE_HEIGHT, CORE_LENGTH = 0.42, 0.13


@dataclass
class CapReference:
    image: np.ndarray  # BGR uint8 (greyscale for caps taught before colour), cut from the teaching image
    taught_width: int  # width of that image in px
    pad: int = 0  # context around the taught box in ``image``, px each side

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) of the taught box, px."""
        h, w = self.image.shape[:2]
        return w - 2 * self.pad, h - 2 * self.pad

    @classmethod
    def decode(cls, png_b64: str, taught_width: int, pad: int) -> "CapReference":
        try:
            buf = np.frombuffer(base64.b64decode(png_b64), np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        except (ValueError, TypeError):
            img = None
        pad = int(pad)
        if img is None or img.size == 0 or img.ndim not in (2, 3) or min(img.shape[:2]) <= 2 * pad + 2:
            raise DetectionError("A taught cap is unreadable: teach the cap again "
                                 "(Calibration > Cap).")
        if img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return cls(img, int(taught_width), pad)

    @classmethod
    def from_settings(cls, cfg: DetectionSettings) -> "CapReference | None":
        """The single cap taught by earlier versions (``cap_reference``)."""
        if not cfg.cap_reference:
            return None
        return cls.decode(cfg.cap_reference, cfg.cap_reference_width, cfg.cap_reference_pad)

    @classmethod
    def all_from_settings(cls, cfg: DetectionSettings) -> "list[CapReference]":
        """Every taught cap: one per cap design (and zoom) in use."""
        refs = [cls.decode(e.get("image", ""), e.get("width", 0), e.get("pad", 0)) for e in cfg.cap_library]
        old = cls.from_settings(cfg)
        return refs + ([old] if old is not None else [])


def library_entry(crop: np.ndarray, image_width: int) -> dict:
    """Settings entry (``cap_library``) for a crop from ``cut_reference``."""
    return {"image": encode_reference(crop), "width": int(image_width), "pad": CONTEXT_PX}


def encode_reference(crop: np.ndarray) -> str:
    ok, png = cv2.imencode(".png", crop)
    if not ok:
        raise ValueError("Could not encode the cap reference.")
    return base64.b64encode(png.tobytes()).decode("ascii")


def cut_reference(image: np.ndarray, rect) -> np.ndarray:
    """Colour crop of ``rect`` (x0, y0, x1, y1, image px) with ``CONTEXT_PX``
    around it (edge pixels repeated where the box reaches the image border)."""
    h, w = image.shape[:2]
    x0, x1 = sorted((int(round(rect[0])), int(round(rect[2]))))
    y0, y1 = sorted((int(round(rect[1])), int(round(rect[3]))))
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 8 or y1 - y0 < 4:
        raise ValueError("The cap box is too small: draw it around the whole cap.")
    c = CONTEXT_PX
    a0, b0, a1, b1 = max(0, x0 - c), max(0, y0 - c), min(w, x1 + c), min(h, y1 + c)
    crop = image[b0:b1, a0:a1]
    crop = cv2.copyMakeBorder(crop, c - (y0 - b0), c - (b1 - y1), c - (x0 - a0), c - (a1 - x1),
                              cv2.BORDER_REPLICATE)
    return crop.copy()


# Log scale knee as a fraction of the median edge strength. This and the
# weights below were tuned on machine photos: pink and green caps taught on
# one photo and found on another, and one photo with the cap recoloured
# (pink, black, white, green, yellow), taught in one colour, found in others.
OUTLINE_NOISE_FACTOR = 0.3
OUTLINE_BLUR = 1.0  # px
# A window with less outline variance than this fraction of the template's
# holds no cap.
MIN_WINDOW_ENERGY = 0.1
# Weights of the two outline channels (edges across the cable, edges along
# it) in the score, a weighted geometric mean; see the module docstring.
CHANNEL_WEIGHTS = (0.9, 0.1)
# The coarse search only has to find the cap: the dominant channel suffices
# and halves the search time; its template is reduced to this height.
COARSE_WEIGHTS = (1.0, 0.0)
COARSE_TEMPLATE_PX = 8.0


def _colour_gradients(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """|d/dx| and |d/dy| of the image, combined over the L*a*b* channels."""
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (0, 0), 1.0), cv2.COLOR_BGR2LAB).astype(np.float32)
    jx = np.zeros(lab.shape[:2], np.float32)
    jy = np.zeros_like(jx)
    for c in range(3):
        jx += cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0, ksize=3) ** 2
        jy += cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1, ksize=3) ** 2
    return np.sqrt(jx), np.sqrt(jy)


def edge_noise(img: np.ndarray) -> float:
    """Typical colour-edge strength of an image region (its median)."""
    gx, gy = _colour_gradients(img)
    return float(np.median(np.hypot(gx, gy)))


def outline_map(img: np.ndarray, noise: float, angle_deg: float = 0.0) -> np.ndarray:
    """Colour-independent outline of ``img``: 2-channel float32, edges across
    and along the cable direction ``angle_deg``, unsigned and log-compressed
    relative to ``noise`` (see the module docstring)."""
    gx, gy = _colour_gradients(img)
    a = np.deg2rad(angle_deg)
    c, s = abs(float(np.cos(a))), abs(float(np.sin(a)))
    # Change along the cable marks edges across it, and the reverse (the
    # cable is nearly axis-aligned: the allowed tilt is small).
    edges_across, edges_along = c * gx + s * gy, s * gx + c * gy
    k = max(1.0, OUTLINE_NOISE_FACTOR * noise)
    out = np.dstack([np.log1p(edges_across / k), np.log1p(edges_along / k)])
    return cv2.GaussianBlur(out, (0, 0), OUTLINE_BLUR)


def edge_tensor(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which way the colour edges of ``img`` run, at each pixel: the sums over
    the L*a*b* channels of d/dx squared, d/dx d/dy, and d/dy squared. The
    strength of the edges across any direction follows from these, so the
    outline of a turned cap is had without turning the picture first."""
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (0, 0), 1.0), cv2.COLOR_BGR2LAB).astype(np.float32)
    jxx = np.zeros(lab.shape[:2], np.float32)
    jxy = np.zeros_like(jxx)
    jyy = np.zeros_like(jxx)
    for c in range(3):
        gx = cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1, ksize=3)
        jxx += gx * gx
        jxy += gx * gy
        jyy += gy * gy
    return jxx, jxy, jyy


def outline_along(tensor, noise: float, angle_deg: float, both: bool = True) -> np.ndarray:
    """As outline_map, for a cable running at ``angle_deg``, from the
    picture's edge_tensor: change along the cable (edges across it) and
    change across it (edges along it). At the taught cap's own direction it
    is outline_map's, near enough (the same where that is 0 or 90 deg).
    Without ``both`` the second is left empty: the search only uses the first."""
    jxx, jxy, jyy = tensor
    a = np.deg2rad(angle_deg)
    c, s = float(np.cos(a)), float(np.sin(a))
    across = cv2.sqrt(cv2.max(jxx * (c * c) + jxy * (2 * c * s) + jyy * (s * s), 0.0))
    k = max(1.0, OUTLINE_NOISE_FACTOR * noise)
    first = np.log1p(across / k)
    if both:
        along = cv2.sqrt(cv2.max(jxx * (s * s) - jxy * (2 * c * s) + jyy * (c * c), 0.0))
        second = np.log1p(along / k)
    else:
        second = np.zeros_like(first)
    out = np.dstack([first, second])
    return cv2.GaussianBlur(out, (0, 0), OUTLINE_BLUR)


# A plain cylinder correlates almost as well with a slightly shorter copy of
# itself, which would move the estimated tip; with a fixed camera the cap's
# size hardly changes, so departures from the taught size must earn their keep.
SIZE_PENALTY = 0.5
# A coarse match below this, or one turned as far as was searched, is looked
# for again: turned further (up to FAR_TURN times cap_max_turn_deg), and rolled
# over about its own axis, which mirrors its outline.
POOR_MATCH = 0.7
FAR_TURN = 1.6
# The more places and ways are tried, the better a match some fixture edge
# gives by chance: one found only by looking again must be this good.
FAR_MATCH_MIN = 0.7


@dataclass
class CapMatch:
    score: float  # normalised correlation of the best match, 0..1
    tip: np.ndarray  # image point at the cap's outer end (P1 side)
    tail: np.ndarray  # image point at the cap's inner end (towards the foam)
    angle_deg: float  # rotation relative to the taught reference
    scale: float  # size relative to the taught reference
    corners: np.ndarray  # 4x2 outline of the matched cap, for display
    least: float = 0.0  # score it needs to count, if more than cap_match_min


def _rotate(img: np.ndarray, angle: float, centre) -> tuple[np.ndarray, np.ndarray]:
    """``img`` turned by ``angle`` about ``centre``, onto a picture big enough
    to hold all of it, and the transform from that picture back to ``img``.

    The inspection area is long and low: turned onto a picture of its own
    size, a cap far from its middle would be turned out of it by a few
    degrees (480 px from the middle, 50 px up or down at 6 deg)."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((float(centre[0]), float(centre[1])), angle, 1.0)
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], float) @ M.T
    lo = np.floor(corners.min(axis=0))
    hi = np.ceil(corners.max(axis=0))
    M[:, 2] -= lo
    size = (int(hi[0] - lo[0]), int(hi[1] - lo[1]))
    out = cv2.warpAffine(img, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out, cv2.invertAffineTransform(M)


class _Split(np.ndarray):
    """A multi-channel image that carries its channels already split."""
    channels: list


def _split(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    out = img.view(_Split)
    out.channels = cv2.split(img)
    return out


def _best(img: np.ndarray, tmpl: np.ndarray, weights=None) -> tuple[float, tuple[int, int]]:
    """Best normalised correlation of ``tmpl`` in ``img``; for outline maps, a
    geometric mean over the channels with ``weights`` (default
    ``CHANNEL_WEIGHTS``; a zero weight skips the channel)."""
    if tmpl.shape[0] >= img.shape[0] or tmpl.shape[1] >= img.shape[1] or min(tmpl.shape[:2]) < 3:
        return -1.0, (0, 0)
    if img.ndim == 2:
        res = cv2.matchTemplate(img, tmpl, cv2.TM_CCOEFF_NORMED)
    else:
        # Weighted geometric mean over the outline channels.
        imgs = img.channels if isinstance(img, _Split) else cv2.split(img)
        tmpls = cv2.split(tmpl)
        res = None
        for ic, tc, weight in zip(imgs, tmpls, weights or CHANNEL_WEIGHTS):
            if weight == 0.0:
                continue
            r = cv2.max(cv2.matchTemplate(ic, tc, cv2.TM_CCOEFF_NORMED), 0.0)
            if weight != 1.0:
                cv2.pow(r, weight, r)
            res = r if res is None else cv2.multiply(res, r)
        # Correlation is undefined on a featureless window (a flat or blown-out
        # patch has no outline) and OpenCV then reports ~1 there.
        th, tw = tmpl.shape[:2]
        ic = imgs[0]
        mean = cv2.boxFilter(ic, -1, (tw, th), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
        sq = cv2.boxFilter(cv2.multiply(ic, ic), -1, (tw, th), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
        var = cv2.subtract(sq, cv2.multiply(mean, mean))[: res.shape[0], : res.shape[1]]
        res[var < MIN_WINDOW_ENERGY * float(tmpls[0].var())] = 0.0
    _, mx, _, loc = cv2.minMaxLoc(res)
    return float(mx), loc


def _resize(t: np.ndarray, f: float) -> np.ndarray:
    w, h = max(3, int(round(t.shape[1] * f))), max(3, int(round(t.shape[0] * f)))
    return cv2.resize(t, (w, h), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)


def _core(tmpl: np.ndarray, angle_deg: float) -> np.ndarray:
    """The rows of a taught cap's outline about its middle, along the cable."""
    along = abs(math.cos(math.radians(angle_deg))) > 0.5
    height, length = tmpl.shape[:2] if along else tmpl.shape[1::-1]
    c = max(3, int(round(min(CORE_HEIGHT * height, CORE_LENGTH * length))))
    lo, hi = max(0, int(round(height / 2.0)) - c), min(height, int(round(height / 2.0)) + c + 1)
    # The same either side, so its middle stays where it was
    cut = min(lo, height - hi)
    return tmpl[cut:height - cut] if along else tmpl[:, cut:height - cut]


class CapSearch:
    """Search of one image region for taught caps. The region's outline map
    and its rotated, reduced copies are shared by all the caps searched."""

    def __init__(self, image: np.ndarray, roi_px, cfg: DetectionSettings):
        x0, y0, x1, y1 = roi_px
        raw = np.ascontiguousarray(image[y0:y1, x0:x1])
        if raw.dtype != np.uint8:
            raw = np.clip(raw, 0, 255).astype(np.uint8)
        self.raw, self.roi, self.cfg, self.image_width = raw, roi_px, cfg, image.shape[1]
        self._noise: float | None = None
        self._maps: dict = {}
        self._small: dict = {}
        self._tensor = None

    @property
    def noise(self) -> float:
        if self._noise is None:
            self._noise = edge_noise(self.raw)
        return self._noise

    def _map(self, kind: str) -> np.ndarray:
        if kind not in self._maps:
            if kind == "grey":
                raw = self.raw
                self._maps[kind] = raw if raw.ndim == 2 else cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
            else:
                self._maps[kind] = outline_map(self.raw, self.noise, self.cfg.expected_angle_deg)
        return self._maps[kind]

    def _rotated_small(self, kind: str, f: float, angle: float):
        key = (kind, round(f, 4), round(float(angle), 3))
        if key not in self._small:
            if kind == "grey":
                crop = self._map(kind)
                small = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else crop
                c_small = np.array([crop.shape[1] / 2.0, crop.shape[0] / 2.0]) * f
                rot, inv = _rotate(small, angle, c_small)
            else:
                # Edges across and along a turned cap told apart along the
                # cap, not the cable: as the taught cap's are along it
                out = self._outline_for_turn(angle)
                small = cv2.resize(out, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else out
                c_small = np.array([out.shape[1] / 2.0, out.shape[0] / 2.0]) * f
                rot, inv = _rotate(small, angle, c_small)
            self._small[key] = (_split(rot), inv)
        return self._small[key]

    @property
    def tensor(self):
        if self._tensor is None:
            self._tensor = edge_tensor(self.raw)
        return self._tensor

    def _outline_for_turn(self, angle: float, win=None, both: bool = False) -> np.ndarray:
        """The region's outline (or that of its window ``win``, a pair of
        slices) for a cap turned so that turning the picture by ``angle``
        levels it as taught."""
        t = self.tensor if win is None else tuple(m[win] for m in self.tensor)
        # Turning the picture by +angle (cv2's sense, counter-clockwise as
        # seen) levels a cap running at the taught direction plus angle
        return outline_along(t, self.noise, self.cfg.expected_angle_deg + angle, both)

    def find(self, ref: CapReference) -> CapMatch:
        cfg = self.cfg
        x0, y0 = self.roi[0], self.roi[1]
        # The reference was cut at the teaching resolution; bring it to this one.
        base = self.image_width / ref.taught_width if ref.taught_width > 0 else 1.0
        rimg = _resize(ref.image, base) if abs(base - 1) > 1e-3 else ref.image
        if ref.image.ndim == 2:
            # Taught before caps were matched by outline: greyscale, cut without
            # context (its tip edge cannot be measured). Match grey levels, as
            # then; teaching the cap again makes the match independent of colour.
            kind = "grey"
            tmpl0 = rimg
        else:
            kind = "outline"
            pad = int(round(ref.pad * base))
            tmpl0 = outline_map(rimg, self.noise, cfg.expected_angle_deg)
            if pad:
                tmpl0 = tmpl0[pad:-pad, pad:-pad]
        full = tmpl0.shape[:2]
        if kind == "outline":
            tmpl0 = np.ascontiguousarray(_core(tmpl0, cfg.expected_angle_deg))
        crop = self._map(kind)
        th, tw = tmpl0.shape[:2]
        if th >= crop.shape[0] or tw >= crop.shape[1]:
            raise DetectionError("The region of interest is smaller than the taught cap.")

        rng = float(np.clip(cfg.cap_scale_range, 0.0, 0.5))
        # Turns searched: the cable's tilt, or the cap's own turn at its sleeve
        tilt = max(float(cfg.max_tilt_deg), float(cfg.cap_max_turn_deg))

        # --- coarse: reduced image, 2 deg / ~10 % steps (the fine search
        # refines the size in 2.5 % steps within +-5 %)
        f = float(np.clip(COARSE_TEMPLATE_PX / min(th, tw), 0.15, 1.0))
        n_sc = max(1, int(round(2 * rng / 0.1)) + 1)
        scales = np.linspace(1 - rng, 1 + rng, n_sc) if rng > 0 else np.array([1.0])
        angles = np.arange(-tilt, tilt + 1e-9, 2.0)

        def coarse(tmpl, turns, best):
            for a in turns:
                rot, inv = self._rotated_small(kind, f, a)
                for sc in scales:
                    score, loc = _best(rot, _resize(tmpl, f * sc), COARSE_WEIGHTS)
                    if score - SIZE_PENALTY * abs(sc - 1) > best[0]:
                        best = (score - SIZE_PENALTY * abs(sc - 1), a, sc, loc, score, inv, tmpl)
            return best

        first = best = coarse(tmpl0, angles, (-9.0, 0.0, 1.0, (0, 0), -2.0, None, tmpl0))
        if best[4] < POOR_MATCH or abs(best[1]) > tilt - 2.0:
            far = np.arange(tilt + 1.0, FAR_TURN * tilt + 1e-9, 2.0)
            best = coarse(tmpl0, np.concatenate([-far[::-1], far]), best)
            tilt = max(tilt, abs(best[1]))
        if best[4] < POOR_MATCH and kind == "outline":
            across = abs(math.cos(math.radians(cfg.expected_angle_deg))) > 0.5
            rolled = np.ascontiguousarray(tmpl0[::-1] if across else tmpl0[:, ::-1])
            best = coarse(rolled, angles, best)
        least = 0.0 if best is first else FAR_MATCH_MIN
        _, a, sc, loc, score, inv, tmpl0 = best
        if score < 0:
            raise DetectionError("Cap not found in the region of interest.")
        # matched centre back in (unrotated) full-resolution crop coordinates
        t_s = _resize(tmpl0, f * sc)
        cs = inv @ np.array([loc[0] + t_s.shape[1] / 2.0, loc[1] + t_s.shape[0] / 2.0, 1.0])
        cen = cs / f

        # --- fine: full resolution, local window, 0.5 deg / 2.5 % steps
        half = int(max(th, tw) * (1 + rng) * 0.75) + 8
        wx0, wy0 = int(max(0, cen[0] - half - tw)), int(max(0, cen[1] - half - th))
        wx1, wy1 = int(min(crop.shape[1], cen[0] + half + tw)), int(min(crop.shape[0], cen[1] + half + th))
        win = crop[wy0:wy1, wx0:wx1]
        wc = np.array([cen[0] - wx0, cen[1] - wy0])
        # Angle at the coarse size, then size at that angle (the two hardly
        # interact over these small steps), on the dominant channel; the
        # reported score uses all channels, at the result.
        win_slices = (slice(wy0, wy1), slice(wx0, wx1))

        def fine(a2, sc2):
            src = win if kind == "grey" else self._outline_for_turn(a2, win_slices)
            rot, inv = _rotate(src, a2, wc)
            t2 = _resize(tmpl0, sc2)
            s2, l2 = _best(rot, t2, COARSE_WEIGHTS)
            return s2 - SIZE_PENALTY * abs(sc2 - 1), (a2, sc2, l2, t2, rot, inv)

        best_a = max((fine(a2, sc) for a2 in np.arange(a - 1.5, a + 1.5 + 1e-9, 0.5) if abs(a2) <= tilt + 1.0),
                     key=lambda r: r[0])
        a = best_a[1][0]
        best_s = max((fine(a, sc2) for sc2 in np.arange(sc - 0.05, sc + 0.05 + 1e-9, 0.025) if sc2 > 0),
                     key=lambda r: r[0])
        a, sc, _, t2, rot, inv = best_s[1]
        if kind != "grey":
            rot, inv = _rotate(self._outline_for_turn(a, win_slices, both=True), a, wc)
        score, l2 = _best(rot, t2)
        h2, w2 = t2.shape[:2]

        # Tip and tail in the rotated window frame, then back to the image.
        ang = math.radians(cfg.expected_angle_deg)
        u = np.array([math.cos(ang), math.sin(ang)])
        mid = np.array([l2[0] + w2 / 2.0, l2[1] + h2 / 2.0])
        L = abs(w2 * u[0]) + abs(h2 * u[1])
        off = np.array([x0 + wx0, y0 + wy0], float)

        def back(pt):
            return inv @ np.array([pt[0], pt[1], 1.0]) + off

        tip, tail = back(mid - 0.5 * L * u), back(mid + 0.5 * L * u)
        # Shown as it was drawn, not only the rows matched
        ex, ey = 0.5 * sc * full[1], 0.5 * sc * full[0]
        corners = np.array([back(mid + np.array(d)) for d in ((-ex, -ey), (ex, -ey), (ex, ey), (-ex, ey))])
        return CapMatch(float(max(score, 0.0)), tip, tail, float(a), float(sc), corners, least)


def find_cap(image: np.ndarray, roi_px, ref: CapReference, cfg: DetectionSettings) -> CapMatch:
    """``image``: the (colour) image to search, ``roi_px`` the region searched."""
    return CapSearch(image, roi_px, cfg).find(ref)
