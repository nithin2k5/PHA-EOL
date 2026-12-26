"""The optical measurement on drawn cables: run with
python -m unittest tests.test_optical_check"""
import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision_engine.optical import optical_check                     # noqa: E402

W, H = 1000, 300
TIP, SLEEVE = (150.0, 150.0), (270.0, 150.0)    # the cap's two ends
FOAM = (600, 780)
MM_PER_PX = 0.1
A_MM, B_MM = 45.0, 18.0
ROI = dict(x=60, y=70, width=880, height=160)
CAP_BOX = dict(x=150, y=130, width=121, height=41)
FOAM_BOX = dict(x=592, y=114, width=196, height=72)
LIMITS = dict(a_min=A_MM - 1, a_max=A_MM + 1, b_min=B_MM - 1, b_max=B_MM + 1)
# Quarter turns of the picture that put the cap at each side
SIDES = {"left": None, "top": cv2.ROTATE_90_CLOCKWISE, "right": cv2.ROTATE_180,
         "bottom": cv2.ROTATE_90_COUNTERCLOCKWISE}


def scene(turn=0.0, cap=(150, 60, 110), out=0, foam=True, blocks=True, gain=1.0, seed=0,
          grey_foam=False, foam_end=FOAM[1], foam_start=FOAM[0], slot=False):
    """A grey cable with a cap turned `turn` degrees at its sleeve, in a
    fixture with bright blocks either side of the cap, and a foam."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), (120, 128, 132), np.float32)
    img += cv2.GaussianBlur(rng.normal(0, 40, (H, W, 1)).astype(np.float32), (0, 0), 4)[..., None]
    if blocks:
        img[:, 40:150] = 16
        img[75:225, 150:300] = 16
        img[75:118, 155:290] = img[182:225, 155:290] = 215
    if slot:
        img[60:146, 690:940] = 6        # a black slot behind the foam's end and the cable
    cv2.line(img, (60, 150), (170, 150), (190, 190, 190), 3)                       # wire
    cv2.rectangle(img, (int(SLEEVE[0]) - 10 - out, 140), (W, 160), (95, 80, 75), -1)     # cable
    cv2.rectangle(img, (int(SLEEVE[0]) - 10 - out, 146), (W, 149), (150, 135, 130), -1)
    if foam:
        size = (52, foam_end - foam_start, 1)
        # As dark and as light as the cable, if grey: only its grain differs
        texture = 107 + rng.normal(0, 45, size) if grey_foam else 45 + rng.normal(0, 14, size)
        img[124:176, foam_start:foam_end] = texture
    if cap is not None:
        layer, mask = np.zeros_like(img), np.zeros((H, W), np.float32)
        x0, x1 = int(TIP[0]), int(SLEEVE[0])
        for a, b, r in ((x0, x0 + 24, 19), (x0 + 24, x0 + 34, 13), (x0 + 34, x0 + 50, 19),
                        (x0 + 50, x1, 16)):
            for y in range(150 - r, 150 + r + 1):
                shade = 0.55 + 0.75 * np.sqrt(max(0.0, 1 - ((y - 146) / (r + 5.0)) ** 2))
                layer[y, a:b] = np.array(cap, np.float32) * shade
            mask[150 - r:150 + r + 1, a:b] = 1
        m = cv2.getRotationMatrix2D(SLEEVE, turn, 1.0)
        m[0, 2] -= out
        layer = cv2.warpAffine(cv2.dilate(layer, np.ones((3, 3))) * (mask[..., None] == 0)
                               + layer * mask[..., None], m, (W, H))
        mask = cv2.warpAffine(mask, m, (W, H))[..., None]
        img = img * (1 - mask) + layer * mask
    img = cv2.GaussianBlur(img, (0, 0), 0.8) * gain + rng.normal(0, 2, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def rotated_box(box, code):
    x, y, w, h = box["x"], box["y"], box["width"], box["height"]
    if code == cv2.ROTATE_90_CLOCKWISE:
        x, y, w, h = H - y - h, x, h, w
    elif code == cv2.ROTATE_180:
        x, y = W - x - w, H - y - h
    elif code == cv2.ROTATE_90_COUNTERCLOCKWISE:
        x, y, w, h = y, W - x - w, h, w
    return dict(x=x, y=y, width=w, height=h)


class OpticalCheckTest(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        root = optical_check._MODELS_ROOT
        optical_check._MODELS_ROOT = self.dir
        self.addCleanup(setattr, optical_check, "_MODELS_ROOT", root)
        self.code = None

    def teach(self, side="left", cap_box=CAP_BOX, foam_box=FOAM_BOX, **kw):
        self.code = SIDES[side]
        self.check = optical_check.OpticalCheck("cam1")
        frame = self.turned_picture(scene(**kw))
        self.check.save_scale(frame, [(20, 20), (220, 20)], 20.0)
        boxes = [rotated_box(b, self.code) for b in (ROI, cap_box, foam_box)]
        _, result = self.check.teach("part", [frame], boxes[0], boxes[1], side, LIMITS, boxes[2])
        self.assertTrue(result.ok, result.error)

    def turned_picture(self, frame):
        return frame if self.code is None else cv2.rotate(frame, self.code).copy()

    def inspect(self, **kw):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.check.inspect("part", self.turned_picture(scene(seed=3, **kw)))

    def assert_good(self, result, what):
        self.assertTrue(result.ok, (what, result.error))
        self.assertAlmostEqual(result.a_mm, A_MM, delta=0.5, msg=str(what))
        self.assertAlmostEqual(result.b_mm, B_MM, delta=0.5, msg=str(what))
        self.assertEqual(result.draw().shape, result.frame.shape)
        self.assertEqual(result.draw_full().shape, result.frame.shape)

    def test_turned_cap_measures_the_same(self):
        self.teach()
        for turn in (0, 2, -2, 4, -4, 7, -7, 11, -11, 15, -15):
            self.assert_good(self.inspect(turn=turn), turn)

    def test_turned_cap_at_every_side(self):
        for side in ("top", "right", "bottom"):
            self.teach(side)
            for turn in (0, 6, -9):
                self.assert_good(self.inspect(turn=turn), (side, turn))

    def test_turned_cap_in_other_light(self):
        self.teach()
        for kw in (dict(gain=0.6), dict(gain=1.35)):
            for turn in (0, 6, -6):
                self.assert_good(self.inspect(turn=turn, **kw), (kw, turn))

    def test_cap_of_another_colour_is_measured_and_ng(self):
        colours = {"purple": (150, 60, 110), "green": (60, 160, 80), "yellow": (70, 200, 230),
                   "black": (30, 30, 30)}
        for side, taught in (("left", "purple"), ("top", "yellow"), ("right", "green")):
            self.teach(side, cap=colours[taught])
            for name, cap in colours.items():
                for turn in (0, 6):
                    result = self.inspect(cap=cap, turn=turn)
                    what = (side, taught, name, turn, result.error)
                    self.assertAlmostEqual(result.a_mm, A_MM, delta=0.7, msg=what)
                    self.assertTrue(result.a_ok and result.b_ok, what)
                    self.assertEqual((result.colour_ok, result.judgement),
                                     (True, "OK") if name == taught else (False, "NG"), what)
                    if name != taught:
                        self.assertEqual(result.error,
                                         "Cap colour is %s, taught %s" % (name, taught))
                        self.assertEqual(result.inspection.overall.value, "FAIL")
                        self.assertIsNotNone(result.draw_full())
        # Taught black, the outline of a bright cap may not be found at all
        self.teach(cap=colours["black"])
        for name, cap in colours.items():
            for turn in (0, 6):
                self.assertEqual(self.inspect(cap=cap, turn=turn).ok, name == "black", (name, turn))

    def test_cap_further_out_is_measured_longer(self):
        self.teach()
        for turn in (0, 6):
            result = self.inspect(turn=turn, out=20)
            self.assertEqual(result.judgement, "NG", result.error)
            self.assertAlmostEqual(result.a_mm, A_MM + 20 * MM_PER_PX, delta=0.5)

    def test_no_cap_and_no_foam_are_never_ok(self):
        self.teach()
        for kw in (dict(cap=None), dict(cap=None, gain=0.6), dict(cap=None, gain=1.3),
                   dict(cap=None, blocks=False),
                   dict(foam=False), dict(foam=False, turn=6)):
            self.assertFalse(self.inspect(**kw).ok, kw)

    def test_foam_as_grey_as_its_cable(self):
        for side in ("left", "bottom"):
            self.teach(side, grey_foam=True)
            for kw in (dict(), dict(turn=6), dict(gain=0.6), dict(gain=1.3), dict(turn=-6, gain=0.7)):
                self.assert_good(self.inspect(grey_foam=True, **kw), (side, kw))
        # Shorter and longer foams are measured as they are
        for end in (740, 820):
            result = self.inspect(grey_foam=True, foam_end=end)
            self.assertEqual(result.judgement, "NG", result.error)
            self.assertAlmostEqual(result.b_mm, (end - FOAM[0]) * MM_PER_PX, delta=0.5)
        self.assertFalse(self.inspect(foam=False).ok)

    def test_boxes_drawn_by_hand(self):
        """Loose, tight and a little inside: the foam and the cap are the same."""
        for foam_box in (dict(x=560, y=100, width=260, height=100), dict(x=600, y=124, width=180, height=52),
                         dict(x=608, y=127, width=164, height=46)):
            for cap_box in (CAP_BOX, dict(x=147, y=121, width=130, height=58)):
                self.teach(cap_box=cap_box, foam_box=foam_box)
                for kw in (dict(), dict(turn=7), dict(gain=0.7)):
                    self.assert_good(self.inspect(**kw), (foam_box, cap_box, kw))

    def test_foam_away_from_where_it_was_taught_is_measured(self):
        for slot in (False, True):
            self.teach(slot=slot)
            self.assert_good(self.inspect(slot=slot), slot)
            for start, end in ((540, 720), (660, 840), (640, 740)):
                result = self.inspect(slot=slot, foam_start=start, foam_end=end)
                self.assertEqual(result.judgement, "NG", result.error)
                self.assertAlmostEqual(result.a_mm, (start - TIP[0]) * MM_PER_PX, delta=0.5)
                self.assertAlmostEqual(result.b_mm, (end - start) * MM_PER_PX, delta=0.5)
            self.assertEqual(self.inspect(slot=slot, foam=False).judgement, "ERROR")

    def test_foam_box_without_the_foam_is_refused(self):
        for box in (dict(x=380, y=114, width=160, height=72), dict(x=640, y=114, width=80, height=72)):
            with self.assertRaises(ValueError, msg=box):
                self.teach(foam_box=box)
        with self.assertRaises(ValueError):
            self.teach(foam=False)

    def test_scale_comes_from_two_points_in_any_direction(self):
        check = optical_check.OpticalCheck("cam1")
        for points, mm in (([(100, 50), (500, 50)], 40.0), ([(500, 50), (100, 50)], 40.0),
                           ([(300, 20), (300, 270)], 25.0), ([(100, 20), (400, 260)], 38.42)):
            scale = check.save_scale(scene(), points, mm)
            self.assertAlmostEqual(scale["mm_per_px"], 0.1, places=3)
            self.assertEqual(check.load_scale()["points"], [list(map(float, p)) for p in points])
            cal, why = check.calibration_for((W, H))
            self.assertIsNone(why)
            self.assertAlmostEqual(cal.distance_mm(*points), mm, places=6)

    def test_points_that_give_no_scale(self):
        check = optical_check.OpticalCheck("cam1")
        for points, mm in ((None, 10), ([(5, 5)], 10), ([(5, 5), (400, 5)], 0),
                           ([(5, 5), (400, 5)], None), ([(5, 5), (400, 5)], float("nan")),
                           ([(5, 5), (60, 5)], 10), ([(5, 5), (W + 50, 5)], 10)):
            with self.assertRaises(ValueError, msg=(points, mm)):
                check.save_scale(scene(), points, mm)
        self.assertIsNone(check.load_scale())

    def test_scale_not_from_points_is_not_used(self):
        self.teach()
        self.assertTrue(self.inspect().ok)
        for method in ("length", "ruler"):
            scale = self.check._saved_scale()
            scale["method"] = method
            optical_check._write_json(self.check.scale_file, scale)
            self.assertIsNone(self.check.load_scale())
            self.assertTrue(self.check.scale_outdated())
            result = self.inspect()
            self.assertEqual(result.judgement, "ERROR")
            self.assertIn("two points", result.error)
        # The part needs no re-teaching once the camera has its two points
        self.check.save_scale(scene(), [(20, 20), (220, 20)], 20.0)
        self.assert_good(self.inspect(), "calibrated again")


if __name__ == "__main__":
    unittest.main()
