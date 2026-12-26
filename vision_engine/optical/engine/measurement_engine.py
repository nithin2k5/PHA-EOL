"""Inspection pipeline: image -> boundaries P1, P2, P3 -> lengths A, B -> verdict.

The engine is GUI-independent; camera frames and uploaded files go through
the same ``inspect`` call. It never raises for a bad image or a failed
detection: it returns an INVALID result that says why, and it never reports
a length it could not measure.
"""
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

import numpy as np

from .boundary_detector import compute_profiles
from .calibration import CalibrationData, CalibrationError
from .cap_detector import SURE_MATCH, cap_from_match, detect_cap
from .cap_reference import POOR_MATCH, CapReference, CapSearch
from .component_detector import Axis, ComponentDetector, DetectionError
from .config import AppSettings, ToleranceSettings
from .foam_detector import analyse_foam, foam_candidate, pick
from .foam_finder import find_foam, teach_foam
from .image_processor import ImageProcessor, roi_to_pixels, to_bgr
from .image_validator import check_image_size, check_quality, validate_boundaries


log = logging.getLogger(__name__)


class Status(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    INVALID = "INVALID"


@dataclass
class InspectionResult:
    timestamp: datetime
    source: str
    image: np.ndarray | None  # corrected image; all coordinates refer to it
    overall: Status = Status.INVALID
    cap_status: Status = Status.INVALID
    foam_status: Status = Status.INVALID
    cap_mm: float | None = None
    foam_mm: float | None = None
    cap_px: float | None = None
    foam_px: float | None = None
    points: dict[str, tuple[float, float]] | None = None  # P1, P2, P3 in image px
    accepted: bool = False  # points passed validation
    axis: Axis | None = None
    marker_half_px: float = 20.0
    confidence: float = 0.0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    calibration_id: str | None = None
    mm_per_pixel: float | None = None
    limits: ToleranceSettings = field(default_factory=ToleranceSettings)
    manual: bool = False
    roi_px: tuple[int, int, int, int] | None = None
    details: dict = field(default_factory=dict)
    record_id: int | None = None
    image_path: str | None = None
    annotated_path: str | None = None

    @property
    def message(self) -> str:
        if self.errors:
            return self.errors[0]
        return self.warnings[0] if self.warnings else ""


def classify(value: float | None, lo: float | None, hi: float | None) -> Status:
    if value is None or lo is None or hi is None:
        return Status.INVALID
    return Status.PASS if lo <= value <= hi else Status.FAIL


# How far across the cable from where it was taught a cap may lie, in cap
# heights, when its match isn't sure. A block of the fixture can pass for a
# cap where there is none, but lies beside the cap's place, not in it.
CAP_PLACE_TOL = 0.75


class MeasurementEngine:
    def __init__(self, settings: AppSettings, calibration: CalibrationData, foam: dict | None = None,
                 cap_place: dict | None = None):
        """``foam``: where the foam is, as taught: {"box": {x, y, width,
        height}} drawn around it in the image, or {"offsets": (to P2, to P3)}
        in px along the cable from the cap's tip. The foam is then the
        candidate that lines up with it, and never another.
        ``cap_place``: the box {x, y, width, height} the cap was taught in."""
        self.foam = foam
        self.cap_place = cap_place
        self.settings = settings
        self.calibration = calibration
        self.cfg = settings.detection
        self.processor = ImageProcessor(settings.detection, calibration)
        self.detector = ComponentDetector(settings.detection)

    # ------------------------------------------------------------ pipeline
    def inspect(self, image: np.ndarray, source: str = "") -> InspectionResult:
        res = InspectionResult(datetime.now(), source, None,
                               limits=copy.deepcopy(self.settings.tolerances),
                               calibration_id=self.calibration.calibration_id,
                               mm_per_pixel=self.calibration.mm_per_pixel)
        if image is None or image.size == 0:
            res.errors.append("Empty image.")
            return res
        err = check_image_size(image)
        if err:
            res.image = to_bgr(image)
            res.errors.append(err)
            return res
        try:
            prep = self.processor.prepare(image)
        except CalibrationError as e:
            res.image = to_bgr(image)
            res.errors.append(str(e))
            return res
        res.image = prep.corrected
        w, h = prep.size
        roi = roi_to_pixels(self.cfg.roi, w, h)
        res.roi_px = roi
        try:
            self._detect(prep, roi, res)
        except DetectionError as e:
            res.errors.append(str(e))
        except Exception as e:  # never let one bad image stop the line
            log.exception("Unexpected error while inspecting %s", source)
            res.points, res.accepted = None, False
            res.errors.append(f"Internal processing error ({type(e).__name__}): {e}")
        self._finish(res)
        return res

    def _detect(self, prep, roi, res: InspectionResult) -> None:
        cfg = self.cfg
        refs = CapReference.all_from_settings(cfg)
        if not refs:
            self._detect_with(prep, roi, res, None)
            return
        matches, last_err = [], None
        # The fixture holds the cap in one place: it is looked for right there,
        # where nothing beside it can be taken for it, then a little round it,
        # and nowhere else
        areas = [a for a in (self._near_cap(roi, close=True), self._near_cap(roi)) if a]
        for area in areas or [roi]:
            search = CapSearch(prep.corrected, area, cfg)
            for ref in refs:
                try:
                    matches.append(search.find(ref))
                except DetectionError as e:
                    last_err = e
            if any(m.score >= max(POOR_MATCH, m.least) and self._in_place(m) for m in matches):
                break
        if not matches:
            raise last_err
        matches.sort(key=lambda m: m.score, reverse=True)
        best = matches[0]
        res.details.update(cap_match_score=best.score, cap_match_corners=best.corners)
        good = [m for m in matches if m.score >= max(cfg.cap_match_min, m.least)]
        if not good:
            which = "the taught cap" if len(refs) == 1 else f"any of the {len(refs)} taught caps"
            raise DetectionError(
                f"Cap not found: the best match to {which} is {best.score:.0%} "
                f"(minimum {max(cfg.cap_match_min, best.least):.0%}). Check that the cap is inside the ROI and visible; "
                "teach this cap (Calibration > Cap) if it is a new cap design or the camera or zoom changed.")
        placed = [m for m in good if m.score >= SURE_MATCH or self._in_place(m)]
        if not placed:
            raise DetectionError(
                f"Cap not found: what looks most like it ({best.score:.0%}) lies beside the cap's place in "
                "the fixture. Check that the part has its cap and lies as it was taught.")
        good = placed
        # Matches in order of score: the first from which a cap thicker than
        # the conduit and a foam after it can be measured. A taught cap of
        # another design (or zoom) can fit a foam end or a fixture well.
        for m in good:
            details, warnings = dict(res.details), list(res.warnings)
            res.details.update(cap_match_score=m.score, cap_match_corners=m.corners)
            try:
                self._detect_with(prep, roi, res, m)
                return
            except DetectionError as e:
                last_err = e
                res.details, res.warnings, res.axis, res.points = details, warnings, None, None
        raise last_err

    def _near_cap(self, roi, close: bool = False):
        """The part of ``roi`` round the cap's taught place, or None; with
        ``close``, with only the room a turned cap needs across the cable."""
        box = self.cap_place
        if not box:
            return None
        x0, y0, w, h = box["x"], box["y"], box["width"], box["height"]
        size = max(w, h)
        dx = dy = size
        if close:
            across = max(0.5 * min(w, h), 0.2 * size)
            dx, dy = (size, across) if w >= h else (across, size)
        near = (max(roi[0], int(x0 - dx)), max(roi[1], int(y0 - dy)),
                min(roi[2], int(x0 + w + dx)), min(roi[3], int(y0 + h + dy)))
        return near if near[2] - near[0] > w and near[3] - near[1] > h else None

    def _in_place(self, match) -> bool:
        """True if the match lies where the cap was taught, across the cable."""
        box = self.cap_place
        if not box:
            return True
        a = np.deg2rad(self.cfg.expected_angle_deg)
        u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        size = np.array([box["width"], box["height"]], float)
        # The end the cable goes into: a turned cap's tip lies elsewhere
        tail = np.array([box["x"], box["y"]], float) + 0.5 * size + 0.5 * abs(float(size @ np.abs(u))) * u
        height = abs(float(size @ np.abs(n)))
        return abs(float((np.asarray(match.tail, float) - tail) @ n)) <= CAP_PLACE_TOL * height

    def _detect_with(self, prep, roi, res: InspectionResult, match) -> None:
        cfg = self.cfg
        ax = self.detector.find_axis(prep.enhanced, roi, None if match is None else (match.tip, match.tail))
        axis = ax.axis
        res.axis = axis
        res.details.update(tilt_deg=ax.tilt_deg, axis_support=ax.support)
        prof = compute_profiles(prep.enhanced, prep.lab, axis, cfg, linear=prep.gray)
        q = check_quality(prof, cfg, taught=match is not None)
        res.details.update(edge_width_px=q.edge_width_px, saturated_fraction=q.saturated_fraction)
        res.warnings.extend(q.warnings)
        if q.errors:
            # Blur or exposure make every boundary unreliable: report that, not
            # whatever detection step would fail next.
            raise DetectionError(" ".join(q.errors))
        s_tip = s_tail = None
        if match is not None:
            s_tip, s_tail = axis.project(match.tip)[0], axis.project(match.tail)[0]
        hint = self._foam_hint(axis, s_tip)
        box = None if match is None else self._foam_box(axis, s_tip)
        # With a foam box, the conduit as measured between the cap's tail and
        # the box, where it is plainly conduit. The width search takes the
        # width it finds the foam by for the conduit's, and what lies behind
        # the cable can make that the foam's: a cap would then seem no
        # thicker than the conduit. Nor is the width search needed then, the
        # foam being found by its look (and it is most of the time taken).
        between = None if box is None else self._conduit_between(prof, s_tail, box[0])
        if between is not None:
            foam, w_base = None, between
        else:
            foam = analyse_foam(prof, cfg, s_tail, hint)
            w_base = foam.conduit_half_width
        res.marker_half_px = float(max(15.0, 4.0 * w_base))
        res.details.update(conduit_half_width_px=w_base, profiles=prof)
        if foam is not None:
            res.details.update(foam_score=foam.score, foam_threshold=foam.threshold)
        # Where a foam box was taught, the foam is found by how it looks
        # there (see foam_finder), not by its width: what lies behind the
        # cable can make it look as thick as the foam well past the foam's
        # ends, and a length measured from that is wrong
        taught = None if box is None else self._taught_foam(prof, box, w_base, s_tail)
        if box is not None:
            if taught is None and (self.foam or {}).get("box"):
                raise DetectionError("The foam was not found in its box: draw the box round the whole foam, "
                                     "a little past both ends, with the cable in view on both sides of it.")
            if taught is None:
                raise DetectionError("The foam was not found where it was taught: check that the part "
                                     "lies in the fixture as taught and the foam is in view.")
            # Kept with the part when it is taught, to find the foam again
            res.details.update(foam_method="look", foam_box_from_tip=[
                round(box[0] - s_tip, 1), round(box[1] - s_tip, 1), round(box[2], 1), round(box[3], 1)],
                foam_look=taught.model)
        if taught is None and not foam.candidates:
            raise DetectionError("Foam section not found completely inside the region of interest. "
                                 "Check the ROI, lighting and the foam detection settings.")
        cap = cand = None
        last_err: DetectionError | None = None
        expected = self._expected_cap_px()
        if match is not None:
            # The measured foam is the first one after the cap.
            cand = taught or pick(foam.candidates, s_tail, w_base, hint)
            if cand is None and hint is not None:
                raise DetectionError("The foam was not found where it was taught: check that the part "
                                     "lies in the fixture as taught and the foam is in view.")
            if cand is None:
                raise DetectionError("No foam found after the cap inside the region of interest.")
            cap = cap_from_match(prof, s_tip, s_tail, cand.start, w_base, cfg, expected,
                                 match.score, (self.foam or {}).get("tip_offset"))
        for c in ([] if match is not None else foam.candidates):
            try:
                cap = detect_cap(prof, c.start, w_base, cfg, expected)
                cand = c
                break
            except DetectionError as e:
                last_err = e
        if cap is None:
            raise last_err or DetectionError("Cap not found.")

        s1, s2, s3 = cap.start, cand.start, cand.end
        res.points = {k: tuple(axis.point(s)) for k, s in (("P1", s1), ("P2", s2), ("P3", s3))}
        if cand.centre_t is not None:
            # On the foam's own centre line, not the traced one: where the
            # cable's outline is hidden that strays off the part
            for k, s in (("P2", s2), ("P3", s3)):
                res.points[k] = tuple(axis.point(s, cand.centre_t - float(axis.offset(s))))
        if s_tip is not None:
            res.details.update(tip_offset=round(float(s1 - s_tip), 2))    # kept when taught
        res.details.update(s=(s1, s2, s3), cap_thick_section=cap.thick_section, cap_method=cap.method)
        if cap.plausible is False:
            res.warnings.append("No cap edge was found at a position consistent with the cap limits; "
                                "verify P1.")
        errors = validate_boundaries(s1, s2, s3, len(prof.half_width), cfg)
        if cap.tip_ambiguous:
            errors.append("The cap tip is not clearly visible (low contrast against the background): "
                          "the cap may extend beyond the detected P1. Improve lighting or set P1 manually.")

        ok = prof.valid & ~np.isnan(prof.half_width)
        lo, hi = int(np.ceil(s1)), int(np.floor(s3))
        # Where the foam looks like foam it counts as visible, its outline hidden or not
        present = prof.present if cand.seen is None else prof.present | cand.seen
        if match is not None:
            present = present.copy()
            present[max(0, lo):max(0, int(np.floor(s_tail)))] = True    # the cap, found by its look
        visible = float(present[lo:hi].mean()) if hi > lo else 0.0
        # With the cap and the foam both found by their look, a cable hard to
        # see between them moves neither end of what is measured
        if taught is None and cap.hidden_fraction > cfg.max_occlusion_fraction:
            errors.append(f"{cap.hidden_fraction:.0%} of the cap section is hidden or has no contrast "
                          f"(limit {cfg.max_occlusion_fraction:.0%}): the part may be obstructed.")
        foam_vis = float(present[int(np.ceil(s2)):hi].mean()) if hi > s2 else 0.0
        if 1.0 - foam_vis > cfg.max_occlusion_fraction:
            errors.append(f"{1 - foam_vis:.0%} of the foam section has no visible outline: "
                          "the part may be obstructed.")
        # The conduit continues past the foam; if nothing is visible there, the
        # apparent foam end is probably an obstruction, not the real end.
        if not errors and not cand.conduit_after:
            errors.append("The conduit is not visible after the foam: the foam end may be obstructed "
                          "or outside the region of interest.")

        edge = min(cap.contrast, cand.contrast_start, cand.contrast_end)
        c_edges = float(np.clip(edge / 0.6, 0, 1))
        conf = 0.55 * c_edges + 0.45 * visible
        if q.warnings:
            conf *= 0.9
        if cap.tip_unseen > 0.5:
            # Nothing visible just outside the cap tip: the cap may continue
            # through a low-contrast stretch, so P1 cannot be confirmed.
            conf *= 1.0 - 0.5 * cap.tip_unseen
            res.warnings.append("Nothing is visible just outside the cap tip; verify P1.")
        if match is not None:
            conf *= float(np.clip(match.score / 0.8, 0, 1))
        res.confidence = float(np.clip(conf, 0, 1))
        res.details.update(edge_contrast=edge, visible_fraction=visible)
        if not errors and res.confidence < cfg.min_confidence:
            errors.append(f"Detection confidence {res.confidence:.0%} is below the minimum "
                          f"{cfg.min_confidence:.0%}. Use manual correction or improve the image.")
        res.errors.extend(errors)
        res.accepted = not errors

    def _taught_foam(self, prof, box, w_base: float, s_tail: float):
        """The foam of a part taught with a foam box, or None: by its taught
        surface; when teaching, or for a part taught before that was kept,
        by what is in the box."""
        model = (self.foam or {}).get("look") or {}
        if model.get("foam"):
            found = find_foam(prof, model, s_tail, self.cfg)
        else:
            found = teach_foam(prof, box, w_base, s_tail, self.cfg)
            half = model.get("half")
            if found is not None and half and abs(found.half / half - 1.0) > 0.25:
                found = None
        return None if found is None else foam_candidate(prof, found, w_base, self.cfg)

    def _foam_hint(self, axis: Axis, s_tip: float | None) -> tuple[float, float] | None:
        """Where the foam was taught, from P2 to P3 along ``axis``, or None."""
        if not self.foam:
            return None
        box = self.foam.get("box")
        if box:
            x0, y0 = box["x"], box["y"]
            x1, y1 = x0 + box["width"], y0 + box["height"]
            s = [axis.project((x, y))[0] for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
            return min(s), max(s)
        offsets = self.foam.get("offsets")
        if offsets and s_tip is not None:
            return s_tip + float(offsets[0]), s_tip + float(offsets[1])
        return None

    @staticmethod
    def _conduit_between(prof, s_from: float, s_to: float) -> float | None:
        """The conduit's half-width between ``s_from`` and ``s_to``: the
        commonest of the widths measured there, or None if too few are."""
        a, b = max(0, int(np.ceil(s_from))), min(prof.length, int(np.floor(s_to)))
        if b - a < 10:
            return None
        hw = prof.half_width[a:b][prof.valid[a:b] & ~np.isnan(prof.half_width[a:b])]
        if len(hw) < max(10, 0.3 * (b - a)):
            return None
        # The commonest, to the half pixel: a fitting or a shadow along the
        # way measures thicker for a stretch
        bins = np.round(hw * 2) / 2
        values, counts = np.unique(bins, return_counts=True)
        mode = float(values[np.argmax(counts)])
        return float(np.median(hw[np.abs(hw - mode) <= max(1.0, 0.15 * mode)]))

    def _foam_box(self, axis: Axis, s_tip: float | None) -> tuple[float, float, float, float] | None:
        """The taught foam box along the straight ``axis`` (first s, last s,
        top t, bottom t), or None. The straight axis, without its traced
        bend, is the one the profiles' strip_straight is sampled on.

        Kept as distances from the cap's tip (``box_from_tip``), the box
        moves with the part, which needn't lie in the fixture to the pixel;
        else it is where it was drawn (``box``), as when teaching."""
        foam = self.foam or {}
        from_tip = foam.get("box_from_tip")
        if from_tip and s_tip is not None:
            return (s_tip + float(from_tip[0]), s_tip + float(from_tip[1]),
                    float(from_tip[2]), float(from_tip[3]))
        box = foam.get("box")
        if not box:
            return None
        x0, y0 = box["x"], box["y"]
        x1, y1 = x0 + box["width"], y0 + box["height"]
        st = []
        for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
            s, t = axis.project((x, y))
            st.append((s, t + float(axis.offset(s))))
        ss, ts = [v[0] for v in st], [v[1] for v in st]
        return min(ss), max(ss), min(ts), max(ts)

    def _expected_cap_px(self) -> tuple[float, float] | None:
        """Generous pixel window for the cap length, from limits and scale."""
        lim, mmpp = self.settings.tolerances, self.calibration.mm_per_pixel
        if lim.cap_min_mm is None or lim.cap_max_mm is None or not mmpp:
            return None
        return 0.5 * lim.cap_min_mm / mmpp, 1.5 * lim.cap_max_mm / mmpp

    # --------------------------------------------------------- measurement
    def _finish(self, res: InspectionResult) -> None:
        """Lengths, mm conversion and the verdict from res.points/res.accepted."""
        res.cap_mm = res.foam_mm = res.cap_px = res.foam_px = None
        if res.points and res.accepted and res.axis is not None:
            s = [res.axis.project(res.points[k])[0] for k in ("P1", "P2", "P3")]
            res.cap_px, res.foam_px = s[1] - s[0], s[2] - s[1]
            h, w = res.image.shape[:2]
            calib_err = self.calibration.check_image(w, h)
            if calib_err:
                res.errors.append(calib_err)
            else:
                p1, p2, p3 = (res.points[k] for k in ("P1", "P2", "P3"))
                joint = res.axis.joint
                if joint is not None and s[0] < joint.s < s[1]:
                    # Along the cap, then along the cable: a cap turned at
                    # its sleeve is no shorter for it
                    at = tuple(res.axis.point(joint.s))
                    res.cap_mm = self.calibration.distance_mm(p1, at) + self.calibration.distance_mm(at, p2)
                else:
                    res.cap_mm = self.calibration.distance_mm(p1, p2)
                res.foam_mm = self.calibration.distance_mm(p2, p3)
        lim = res.limits
        if res.cap_mm is not None and not lim.is_configured():
            res.errors.append("Tolerance limits are not configured. Set them in Settings.")
        if res.errors:
            res.cap_status = res.foam_status = res.overall = Status.INVALID
            return
        res.cap_status = classify(res.cap_mm, lim.cap_min_mm, lim.cap_max_mm)
        res.foam_status = classify(res.foam_mm, lim.foam_min_mm, lim.foam_max_mm)
        if Status.INVALID in (res.cap_status, res.foam_status):
            res.overall = Status.INVALID
        elif res.cap_status is Status.PASS and res.foam_status is Status.PASS:
            res.overall = Status.PASS
        else:
            res.overall = Status.FAIL

    def recompute_manual(self, base: InspectionResult, points: dict[str, tuple[float, float]]) -> InspectionResult:
        """Re-measure with operator-placed P1, P2, P3 on the same image.

        Points are projected onto the detected component axis; without one,
        the line through P1 and P3 is used as the axis.
        """
        if base.image is None:
            raise ValueError("No image to correct.")
        res = InspectionResult(datetime.now(), base.source, base.image,
                               limits=copy.deepcopy(self.settings.tolerances),
                               calibration_id=self.calibration.calibration_id,
                               mm_per_pixel=self.calibration.mm_per_pixel,
                               marker_half_px=base.marker_half_px, roi_px=base.roi_px,
                               manual=True, record_id=base.record_id, image_path=base.image_path)
        axis = base.axis
        p1, p3 = np.asarray(points["P1"], float), np.asarray(points["P3"], float)
        if axis is None:
            d = p3 - p1
            if np.linalg.norm(d) < 1:
                raise ValueError("P1 and P3 are at the same position.")
            axis = Axis(p1, d / np.linalg.norm(d), float(np.linalg.norm(d)))
        res.axis = axis
        proj = {k: axis.point(axis.project(points[k])[0]) for k in ("P1", "P2", "P3")}
        res.points = {k: (float(v[0]), float(v[1])) for k, v in proj.items()}
        s1, s2, s3 = (axis.project(res.points[k])[0] for k in ("P1", "P2", "P3"))
        errs = []
        if not s1 < s2 < s3:
            errs.append("Boundaries must be in order P1, P2, P3 along the component axis.")
        res.errors.extend(errs)
        res.accepted = not errs
        res.confidence = 1.0 if not errs else 0.0
        res.warnings.append("Boundaries placed manually by the operator.")
        res.details = {"auto_points": base.points, "auto_errors": list(base.errors)}
        self._finish(res)
        return res
