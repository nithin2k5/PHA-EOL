"""CPU-only regression tests. No camera, machine configuration or PLC required."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from marker_engine.synthetic import COLOURS_BGR, make
from marker_engine.colors import lab_to_bgr
from vision_engine.stripes import stripe_check as stripes


def cable(centres=(370, 400, 430), colours=None, *, thickness=24, seed=0, body="black"):
    """A horizontal cable with a small amount of independent camera noise."""
    image = np.full((160, 800, 3), 132, np.uint8)
    band = image[80 - thickness // 2:80 + thickness // 2]
    band[:] = COLOURS_BGR[body]
    for x, name in zip(centres, colours or ["yellow"] * len(centres)):
        band[:, x - 4:x + 4] = COLOURS_BGR[name]
    noise = np.random.default_rng(seed).integers(-2, 3, image.shape, dtype=np.int16)
    return np.clip(image + noise, 0, 255).astype(np.uint8)


def group(x=400, width=156, colour="yellow", count=3):
    return dict(area=dict(x=20, y=20, width=760, height=120),
                roi=dict(x=x - width // 2, y=60, width=width, height=40),
                body="black", colour=colour, count=count)


class Replay:
    def __init__(self, frames):
        self.frames = iter(frames)
        self.seq = 30

    def frames_read(self):
        return self.seq

    def read_after(self, count, timeout, *, copy=True):
        assert count == self.seq, "inspection must wait for a fresh camera frame"
        self.seq += 1
        return next(self.frames, None), self.seq

    def release(self):
        pass


class StripeCheckTests(unittest.TestCase):
    def test_frames_taken_beforehand_are_judged_like_the_camera(self):
        self.check.teach("part", [cable(seed=n) for n in range(5)], [group()])
        need = stripes.FRAMES_REQUIRED
        good = [cable(seed=n) for n in range(10, 10 + need)]
        bad = [cable((370, 400), seed=n) for n in range(20, 20 + need)]
        judged = lambda frames: self.check.inspect("part", frames=frames).judgement
        with patch.object(stripes, "STEADY_TIMEOUT_S", 0), \
                patch.object(stripes, "LIVE_TIMEOUT_S", 0):      # slow judging is no reason
            self.assertEqual(judged(good), "OK")
            self.assertEqual(judged(bad), "NG")
            self.assertEqual(judged(good[:-1] + bad[:1] + good), "OK")   # a fresh set
            self.assertEqual(judged(good[:-1] + bad[:1] + good[:2]), "NG")
            self.assertEqual(judged(good[:2]), "ERROR")
            self.assertEqual(judged([]), "ERROR")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = patch.object(stripes, "_MODELS_ROOT", temp.name)
        root.start()
        self.addCleanup(root.stop)
        kept = patch.object(stripes, "FAILED_READ_DIR", str(Path(temp.name) / "failed"))
        kept.start()
        self.addCleanup(kept.stop)
        self.check = stripes.StripeCheck("cam1")
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def live(self, frames):
        stream = Replay(frames)
        with patch.object(self.check, "camera_settings", return_value=(0, 800, 160)), \
                patch.object(stripes.camera, "acquire", return_value=stream), \
                patch.object(stripes.captures, "save_raw", return_value=None):
            return self.check.inspect("part")

    def test_only_fresh_frames_are_shared_by_the_stripe_check(self):
        stream = stripes.camera.CameraStream(0, 800, 160)
        stream._frame = cable()
        stream._frame.flags.writeable = False
        stream._frames_read = 31
        stream._open_ok = True
        stream._opened.set()
        frame, n = stream.read_after(30, copy=False)
        self.assertIs(frame, stream.peek())
        self.assertFalse(frame.flags.writeable)
        self.assertEqual(n, 31)
        self.assertEqual(stream.read_after(31, copy=False), (None, 31))
        editable, _ = stream.read_after(30)
        self.assertTrue(editable.flags.writeable)
        self.assertFalse(np.shares_memory(frame, editable))
        self.assertEqual(len(stripes.capture_frames(Replay([frame, frame]), 2)), 2)

    def test_tight_box_is_padded_and_persisted(self):
        g = group(width=78)
        first = cable()
        found, outlines = stripes.read_group(first, g["roi"], g["area"])
        self.assertEqual(len(outlines), 3)
        self.assertGreater(found["roi"]["width"], g["roi"]["width"])
        saved = self.check.teach("part", first, [g])
        actual = saved["groups"][0]["inspection_region"]
        self.assertEqual(tuple(actual), stripes._rect(found["roi"]))
        self.assertTrue(self.check.inspect("part", cable(seed=5)).ok)

    def test_thin_glossy_wire_at_720p(self):
        # Five-pixel paint bands on a ten-pixel wire with a two-row
        # reflection, using the approximate image scale of the fixture.
        def sample(centres=(560, 570, 580), colours=None, shine=75):
            frame = np.full((720, 1280, 3), 120, np.uint8)
            jacket = frame[395:405]
            jacket[:] = COLOURS_BGR["black"]
            for x, name in zip(centres, colours or ["orange"] * len(centres)):
                jacket[:, x - 2:x + 3] = COLOURS_BGR[name]
            jacket[4:6] = np.minimum(jacket[4:6].astype(np.int16) + shine, 255)
            return frame

        g = dict(area=dict(x=320, y=345, width=910, height=110),
                 roi=dict(x=552, y=391, width=37, height=18),
                 body="black", colour="orange", count=3)
        preview, boxes = stripes.read_group(sample(), g["roi"], g["area"])
        self.assertEqual((preview["count"], len(boxes)), (3, 3))
        g["roi"] = preview["roi"]
        self.check.teach("part", sample(), [g])
        check = stripes.StripeCheck("cam1")
        moved = check.inspect("part", sample((710, 720, 730), shine=100))
        self.assertTrue(moved.ok, moved.error)
        self.assertEqual(moved.count, 3)
        for bad in (sample((560, 580)), sample((550, 560, 570, 580)),
                    sample(colours=["orange", "red", "orange"])):
            self.assertEqual(check.inspect("part", bad).judgement, "NG")

    def test_thick_reflection_does_not_halve_the_cable(self):
        # A 24 px glossy cable with a nine-row reflection, dark bench on
        # one side of the group and light bench on the other.
        def sample(centres=(370, 396, 422), seed=0):
            frame = np.full((200, 800, 3), 45, np.uint8)
            frame[:, 405:] = 130
            band = frame[88:112]
            band[:] = (10, 4, 4)
            for x in centres:
                band[:, x - 6:x + 6] = (10, 85, 250)
            band[8:17] = np.minimum(band[8:17].astype(np.int16) + 170, 238)
            noise = np.random.default_rng(seed).integers(-2, 3, frame.shape, dtype=np.int16)
            noisy = np.clip(frame + noise, 0, 255).astype(np.uint8)
            return cv2.GaussianBlur(noisy, (0, 0), 0.8)

        g = dict(area=dict(x=20, y=40, width=760, height=126),
                 roi=dict(x=341, y=67, width=111, height=66),
                 body="black", colour="orange", count=3)
        found, outlines = stripes.read_group(sample(), g["roi"], g["area"])
        self.assertEqual(found["count"], 3)
        for box in outlines:
            self.assertGreater(np.ptp(box[:, 1]), 19)
        g["roi"] = found["roi"]
        self.check.teach("part", sample(), [g])
        good = self.check.inspect("part", sample(seed=3))
        self.assertTrue(good.ok, good.error)
        for bad in (sample((370, 422)), sample((344, 370, 396, 422))):
            self.assertEqual(self.check.inspect("part", bad).judgement, "NG")

    def test_clipped_stripe_cannot_be_taught(self):
        g = group(width=60)
        with self.assertRaises(ValueError):
            stripes.read_group(cable(), g["roi"], g["area"])
        with self.assertRaises(ValueError):
            self.check.teach("part", cable(), [g])

    def test_upright_cable(self):
        def upright(frame):
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

        g = group(width=78)
        for key in ("roi", "area"):
            x, y, w, h = stripes._rect(g[key])
            g[key] = dict(x=y, y=800-x-w, width=h, height=w)
        found, boxes = stripes.read_group(upright(cable()), g["roi"], g["area"])
        self.assertGreater(found["roi"]["height"], 78)
        self.assertEqual(len(boxes), 3)
        self.check.teach("part", upright(cable()), [g])
        result = self.check.inspect("part", upright(cable(seed=5)))
        self.assertTrue(result.ok, result.error)
        np.testing.assert_allclose([box.mean(axis=0)[1] for box in result.stripe_boxes],
                                   [430, 400, 370], atol=2)

    def test_coloured_group_checks_every_band_and_body(self):
        self.check.teach("part", cable(), [group()])
        self.assertTrue(self.check.inspect("part", cable(seed=9)).ok)
        for extra in ("grey", "white", "yellow", "red"):
            with self.subTest(extra=extra):
                frame = cable([355, 385, 415, 445], ["yellow", extra, "yellow", "yellow"])
                result = self.check.inspect("part", frame)
                self.assertEqual(result.judgement, "NG", result.error)
                self.assertEqual(result.count, 4)
        grey = cable(body="grey")
        # As light as the bench, so no cable shows: not OK, but not NG either
        self.assertEqual(self.check.inspect("part", grey).judgement, "ERROR")
        grey[:68] = grey[92:] = 90
        for bad in (cable([380, 420]), cable([]), grey,
                    cable(colours=["yellow", "red", "yellow"])):
            self.assertEqual(self.check.inspect("part", bad).judgement, "NG")

    def test_single_group_may_move_between_parts_but_not_during_a_read(self):
        self.check.teach("part", cable(), [group()])
        moved = [cable([x + 160 for x in (370, 400, 430)], seed=i) for i in range(5)]
        self.assertTrue(self.live(moved).ok)
        moving = [cable([x + 48 * i for x in (370, 400, 430)], seed=i+5)
                  for i in range(-2, 3)]
        self.assertFalse(self.live(moving).ok)
        self.assertTrue(self.live(moving + moved).ok)

    def test_groups_must_pass_on_the_same_five_frames(self):
        def pair(left="yellow", right="red", dx=0, seed=0):
            return cable([170, 200, 230, 570+dx, 600+dx, 630+dx],
                         [left]*3 + [right]*3, seed=seed)

        self.check.teach("part", pair(), [group(200), group(600, colour="red")])
        first = [pair(right="green", dx=12+12*(i % 2), seed=i) for i in range(5)]
        last = [pair(left="green", seed=i+5) for i in range(5)]
        result = self.live(first + last)
        self.assertEqual(result.judgement, "NG")
        self.assertEqual([g.judgement for g in result.groups], ["NG", "OK"])
        self.assertEqual(self.check.inspect("part", result.frame).judgement, "NG")
        self.assertTrue(self.live([pair(seed=i) for i in range(5)]).ok)

    def test_wrong_width_does_not_get_replaced_with_the_taught_width(self):
        self.check.teach("part", cable(), [group()])
        self.assertFalse(self.check.inspect("part", cable(thickness=36)).ok)

    def test_shiny_cable_edges_and_picture_quality(self):
        # On a round jacket the reflection and a real edge can be exactly
        # the expected distance apart, even though the wire is much wider.
        def scene(**kwargs):
            return make(stripe="yellow", text=False, **kwargs)

        base = scene()
        g = dict(area=stripes._box(base.roi), roi=stripes._box(base.inspection_region),
                 body="black", colour="yellow", count=3)
        self.check.teach("part", base.image, [g])
        self.assertTrue(self.check.inspect("part", scene(seed=1, angle_deg=2.5).image).ok)
        for options in (dict(cable_width=48), dict(cable_width=92), dict(occlusion=True),
                        dict(blur=4), dict(glare=0.8), dict(no_cable=True)):
            with self.subTest(options=options):
                result = self.check.inspect("part", scene(seed=1, **options).image)
                self.assertEqual(result.judgement, "ERROR", result.error)

    def test_fixture_label_cannot_steal_the_search(self):
        self.check.teach("part", cable(), [group()])
        frame = cable(seed=6)
        frame[24:48, 565:605] = COLOURS_BGR["yellow"]
        result = self.check.inspect("part", frame)
        self.assertTrue(result.ok, result.error)
        self.assertLess(result.found_box[0], 400)

    def test_isolated_marks_need_independent_evidence_of_a_cable(self):
        self.check.teach("part", cable(), [group()])
        frame = np.full_like(cable(), 24)
        for x in (510, 540, 570):
            frame[68:92, x-4:x+4] = COLOURS_BGR["yellow"]
        self.assertEqual(self.check.inspect("part", frame).judgement, "ERROR")

    def test_moderate_fixture_change_needs_correct_paint(self):
        self.check.teach("part", cable(), [group()])
        frame = cable()
        frame[:68] = frame[92:] = 91
        self.assertTrue(self.check.inspect("part", frame).ok)
        wrong = frame.copy()
        wrong[68:92, 396:404] = COLOURS_BGR["red"]
        self.assertFalse(self.check.inspect("part", wrong).ok)
        # The paint and the cable are checked themselves, so a much lighter
        # bench is no reason to stop, and doesn't excuse wrong paint
        frame[:68] = frame[92:] = 200
        self.assertTrue(self.check.inspect("part", frame).ok)
        frame[68:92, 396:404] = COLOURS_BGR["red"]
        self.assertEqual(self.check.inspect("part", frame).judgement, "NG")

    def test_unreadable_model_does_not_skip_the_check(self):
        model = self.check.teach("part", cable(), [group()])
        path = Path(self.check._model_path("part"))
        recipe = model["groups"][0]
        damaged = [{"frame_size": None}, {"part_number": "other"}, {"groups": [None]},
                   {"groups": [dict(recipe, stripe_count=None)]},
                   {"groups": [dict(recipe, stripe_colour="red")]},
                   {"groups": [dict(recipe, stripe_ref={"name": "yellow", "lab": [0]})]}]
        for raw in ['{"part_number":', '[]', *(json.dumps({**model, **d}) for d in damaged)]:
            with self.subTest(raw=raw[:80]):
                path.write_text(raw, encoding="utf-8")
                self.assertTrue(self.check.has_model("part"))
                self.assertEqual(self.check.inspect("part", cable()).judgement, "ERROR")
        self.assertFalse(self.check.has_model("untaught"))

    def test_distinct_part_numbers_never_share_recipes(self):
        a, b = "P/1", "P_1"
        self.check.teach(a, cable(), [group()])
        self.assertFalse(self.check.inspect(b, cable()).ok)
        self.check.teach(b, cable([370, 430]), [group(count=2)])
        self.assertTrue(self.check.inspect(a, cable()).ok)
        self.assertEqual(self.check.inspect(b, cable()).judgement, "NG")
        self.assertEqual(set(self.check.taught_parts()), {a, b})

    def test_bad_frame_and_bad_setup_are_not_passes(self):
        self.check.teach("part", cable(), [group()])
        for frame in (np.zeros_like(cable()), np.full_like(cable(), 255), cable()[..., 0],
                      np.full_like(cable(), 132), cable()[::2, ::2]):
            with self.subTest(shape=frame.shape):
                self.assertEqual(self.check.inspect("part", frame).judgement, "ERROR")
        self.assertFalse(self.live([cable()]).ok)
        legacy = Path(self.check._model_path("part"))
        legacy.write_text(json.dumps({"part_number": "part", "count": 3}), encoding="utf-8")
        self.assertEqual(self.check.inspect("part", cable()).judgement, "ERROR")

    # ── What the check was rewritten for: see bands.py ──────────────────────

    @staticmethod
    def dark_slot(centres=(370, 396, 422), colours=None, *, bench=(150, 24), shine=70,
                  jacket=24, slope=0.0, seed=0):
        """A glossy black cable from one side of the picture to the other.
        `bench` is the light above it and below it; 24 is as dark as the
        cable, so the edge on that side doesn't show at all."""
        h, w = 200, 800
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        t = ys - 100 - slope * (xs - 400)
        frame = np.where(t[..., None] < 0, bench[0], bench[1]) * np.ones(3)
        on = np.abs(t) <= 9
        frame[on] = jacket
        for x, name in zip(centres, colours or ["orange"] * len(centres)):
            frame[on & (np.abs(xs - x) <= 5)] = COLOURS_BGR[name]
        frame[np.abs(t + 3) <= 1.5] += shine
        noise = np.random.default_rng(seed).normal(0, 3, frame.shape)
        return cv2.GaussianBlur(np.clip(frame + noise, 0, 255).astype(np.uint8), (0, 0), 0.8)

    def slot_group(self, colour="orange", body="black"):
        return dict(area=dict(x=0, y=50, width=800, height=100),
                    roi=dict(x=352, y=84, width=88, height=32),
                    body=body, colour=colour, count=3)

    def test_one_or_no_visible_cable_edge(self):
        for bench in ((150, 24), (24, 150), (24, 24)):
            with self.subTest(bench=bench):
                def shot(*a, **k):
                    return self.dark_slot(*a, bench=bench, **k)
                self.check.teach("part", shot(), [self.slot_group()])
                self.assertTrue(self.check.inspect("part", shot(seed=1)).ok)
                self.assertTrue(self.check.inspect("part", shot((570, 596, 622), seed=2)).ok)
                self.assertTrue(self.check.inspect("part", shot(slope=0.05, seed=3)).ok)
                for centres, colours, n in (((370, 396), None, 2), ((370, 422), None, 2),
                                            ((370, 396, 422, 448), None, 4), ((), None, 0),
                                            ((370, 396, 422), ["orange", "green", "orange"], 3)):
                    bad = self.check.inspect("part", shot(centres, colours, seed=4))
                    self.assertEqual((bad.judgement, bad.count), ("NG", n), bad.error)

    @staticmethod
    def cut_by_glare(centres=(360, 386, 409), colours=None, *, glare=170, patch=45,
                     body=(140, 112, 106), light=1.0, seed=0):
        """Green stripes on a thick glossy cable of a bluish grey, by its purple
        sleeve, as on the line. The lamp's reflection cuts every stripe into
        an upper and a lower half; it is widest round x = 385."""
        h, w = 200, 800
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        t = ys - 100
        frame = np.full((h, w, 3), 30, np.float32)
        frame[108:, 420:] = 120
        on = np.abs(t) <= 13
        frame[on] = body
        for x, name in zip(centres, colours or ["green"] * len(centres)):
            frame[on & (np.abs(xs - x) <= 5)] = COLOURS_BGR[name]
        # Bluer in some places than in others
        frame[on] += (np.sin(xs[on] / 40)[:, None] * [10, 0, -4])
        frame[(xs < 290) & (np.abs(t) <= 19)] = (130, 50, 70)
        # The upper half is in shadow
        frame[on] *= (0.8 + 0.35 * (t[on] > 0))[:, None]
        near = np.exp(-((xs - 385) / patch) ** 2)
        shine = (60 + glare * near) * np.exp(-((t - 1) / (2.0 + 2.5 * near)) ** 2)
        frame[on] += shine[on][:, None]
        noise = np.random.default_rng(seed).normal(0, 3, frame.shape)
        return cv2.GaussianBlur(np.clip(frame * light + noise, 0, 255).astype(np.uint8),
                                (0, 0), 0.8)

    def test_reflection_cutting_through_the_stripes(self):
        g = dict(area=dict(x=0, y=40, width=800, height=120),
                 roi=dict(x=344, y=85, width=81, height=31), body="grey", colour="green", count=3)
        for glare in (60, 170, 230):
            for patch in (25, 90):
                with self.subTest(glare=glare, patch=patch):
                    def shot(*a, **k):
                        return self.cut_by_glare(*a, glare=glare, patch=patch, **k)
                    found, _ = stripes.read_group(shot(), g["roi"], g["area"])
                    self.assertEqual((found["seen_colour"], found["count"]), ("green", 3))
                    self.check.teach("part", [shot(seed=i) for i in range(5)],
                                     [dict(g, roi=found["roi"])])
                    good = [shot(seed=9), shot((366, 392, 415), seed=10),
                            shot((560, 586, 609), seed=11), shot(light=0.9, seed=12)]
                    for frame in good:
                        result = self.check.inspect("part", frame)
                        self.assertTrue(result.ok, result.error)
                    for bad in (shot((360, 386)), shot((360, 409)), shot((334, 360, 386, 409)),
                                shot(()), shot(colours=["green", "orange", "green"])):
                        result = self.check.inspect("part", bad)
                        self.assertEqual(result.judgement, "NG", result.error)
                    # White paint can be burnt out by the lamp: then it is ERROR
                    white = shot(colours=["green", "white", "green"])
                    self.assertFalse(self.check.inspect("part", white).ok)

    def test_thin_paint_is_still_the_taught_colour(self):
        g = dict(area=dict(x=0, y=40, width=800, height=120),
                 roi=dict(x=340, y=85, width=90, height=31), body="grey", colour="green", count=3)
        good, bare = self.cut_by_glare(glare=60), self.cut_by_glare((), glare=60)
        self.check.teach("part", good, [g])

        def second_stripe(mix, gain=1.0):
            frame = self.cut_by_glare(glare=60, seed=1).astype(np.float32)
            part = np.s_[86:115, 379:394]
            frame[part] = (frame[part] * (1 - mix) + bare[part].astype(np.float32) * mix) * gain
            return np.clip(frame, 0, 255).astype(np.uint8)
        for mix, gain in ((0.3, 1.0), (0.45, 1.0), (0.0, 0.65), (0.0, 1.25)):
            result = self.check.inspect("part", second_stripe(mix, gain))
            self.assertTrue(result.ok, (mix, gain, result.error))
        self.assertEqual(self.check.inspect("part", bare).judgement, "NG")
        for colour in ("yellow", "blue", "orange", "red", "white", "grey", "brown", "violet"):
            frame = self.cut_by_glare(colours=["green", colour, "green"], glare=60, seed=1)
            self.assertFalse(self.check.inspect("part", frame).ok, colour)

    def test_close_colours_are_told_apart(self):
        close = (("red", "orange"), ("orange", "red"), ("orange", "yellow"), ("yellow", "orange"),
                 ("orange", "brown"), ("yellow", "green"), ("blue", "violet"), ("yellow", "white"))
        for taught, other in close:
            with self.subTest(taught=taught, other=other):
                self.check.teach("part", self.dark_slot(colours=[taught] * 3),
                                 [self.slot_group(taught)])
                same = self.check.inspect("part", self.dark_slot(colours=[taught] * 3, seed=1))
                self.assertTrue(same.ok, same.error)
                for colours in ([taught, other, taught], [other] * 3):
                    bad = self.check.inspect("part", self.dark_slot(colours=colours, seed=1))
                    self.assertFalse(bad.ok, bad.error)

    # What camera 1 shows of an orange and of a yellow cable (Lab), washed out
    # by the light, and of the rusty metal beside them
    WASHED = {"orange": (87.6, -0.9, 32.0), "yellow": (95.5, -10.5, 29.0),
              "rust": (36.0, 15.0, 25.0)}

    def washed(self, colour, slope=0.0, rust=False, centres=(370, 396, 422), foam=False, seed=0):
        shade = {n: np.array(lab_to_bgr(v), float) for n, v in self.WASHED.items()}
        ys, xs = np.mgrid[0:200, 0:800].astype(np.float32)
        t = ys - 100 - slope * (xs - 396)
        frame = np.full((200, 800, 3), 24.0)
        if rust:
            frame[(t > 8) & (t < 18) & (np.abs(xs - 425) < 32)] = shade["rust"]
        if foam:
            frame[(np.abs(t) < 24) & (xs > 442) & (xs < 700)] = 235
        for x in centres:
            frame[(np.abs(t) <= 9) & (np.abs(xs - x) <= 5)] = shade[colour]
        plain = np.min([np.abs(xs - x) for x in centres], axis=0) > 5
        frame[(np.abs(t + 3) <= 1.5) & plain & (xs < 442 if foam else True)] += 70
        noise = np.random.default_rng(seed).normal(0, 3, frame.shape)
        return cv2.GaussianBlur(np.clip(frame + noise, 0, 255).astype(np.uint8), (0, 0), 0.8)

    def test_metal_beside_a_slanting_cable_is_not_stripes(self):
        self.check.teach("part", self.washed("orange"), [self.slot_group("orange")])
        for slope in (-0.07, -0.04, 0.0, 0.04, 0.07):
            result = self.check.inspect("part", self.washed("orange", slope, True, seed=1))
            self.assertTrue(result.ok, (slope, result.error))
            for centres in ((370, 422), (344, 370, 396, 422)):
                bad = self.check.inspect("part", self.washed("orange", slope, True, centres, seed=2))
                self.assertFalse(bad.ok, (slope, centres))

    def test_foam_against_the_stripes(self):
        self.check.teach("part", self.washed("orange", foam=True), [self.slot_group("orange")])
        self.assertTrue(self.check.inspect("part", self.washed("orange", 0.03, foam=True, seed=1)).ok)
        self.assertFalse(self.check.inspect(
            "part", self.washed("orange", foam=True, centres=(370, 396), seed=1)).ok)

    def test_washed_out_orange_is_not_yellow(self):
        for taught, other in (("orange", "yellow"), ("yellow", "orange")):
            self.check.teach("part", self.washed(taught), [self.slot_group(taught)])
            same = self.check.inspect("part", self.washed(taught, seed=1))
            self.assertTrue(same.ok, same.error)
            bad = self.check.inspect("part", self.washed(other, seed=1))
            self.assertEqual(bad.judgement, "NG", (taught, bad.error))

    def test_wrong_colour_on_a_thicker_cable_is_ng(self):
        self.check.teach("part", cable(), [group()])
        for thickness in (24, 30):
            for colour in ("red", "green", "blue"):
                bad = self.check.inspect("part", cable(colours=[colour] * 3, thickness=thickness, seed=1))
                self.assertEqual(bad.judgement, "NG", (thickness, colour, bad.error))

    def test_every_stripe_painted_wrong(self):
        self.check.teach("part", self.dark_slot(), [self.slot_group()])
        for colour in ("green", "blue", "yellow"):
            result = self.check.inspect("part", self.dark_slot(colours=[colour] * 3, seed=1))
            self.assertEqual((result.judgement, result.count), ("NG", 3), result.error)

    def test_a_bench_without_a_cable_is_never_ok_or_ng(self):
        self.check.teach("part", self.dark_slot(), [self.slot_group()])
        for light in (150, 24):
            empty = np.full((200, 800, 3), light, np.uint8)
            self.assertEqual(self.check.inspect("part", empty).judgement, "ERROR")
        self.assertTrue(self.check.inspect("part", np.full((200, 800, 3), 150, np.uint8)).no_cable)

    def test_white_grey_and_black_stripes(self):
        for colour, body, jacket in (("white", "black", 24), ("grey", "black", 24),
                                     ("black", "grey", 128), ("white", "grey", 128)):
            with self.subTest(stripes=colour, cable=body):
                def shot(centres=(370, 396, 422), colours=None, seed=0):
                    return self.dark_slot(centres, colours or [colour] * len(centres),
                                          bench=(70, 70), shine=30, jacket=jacket, seed=seed)
                g = self.slot_group(colour, body)
                found, _ = stripes.read_group(shot(), g["roi"], g["area"])
                self.assertEqual((found["seen_colour"], found["count"]), (colour, 3))
                self.check.teach("part", shot(), [g])
                self.assertTrue(self.check.inspect("part", shot(seed=1)).ok)
                self.assertTrue(self.check.inspect("part", shot((570, 596, 622), seed=2)).ok)
                for bad in (shot((370, 396)), shot((370, 422)), shot((370, 396, 422, 448)),
                            shot(()), shot(colours=[colour, "red", colour])):
                    result = self.check.inspect("part", bad)
                    self.assertEqual(result.judgement, "NG", result.error)

    def test_single_stripe(self):
        g = self.slot_group()
        g["count"] = 1
        self.check.teach("part", self.dark_slot((396,)), [g])
        self.assertTrue(self.check.inspect("part", self.dark_slot((596,), seed=1)).ok)
        for bad in (self.dark_slot(()), self.dark_slot((396, 422)),
                    self.dark_slot((396,), ["green"])):
            self.assertEqual(self.check.inspect("part", bad).judgement, "NG")

    def test_spare_cable_in_the_roi_cannot_pass_for_the_part(self):
        self.check.teach("part", self.dark_slot(bench=(150, 150)), [self.slot_group()])
        spare = self.dark_slot((600, 626, 652), bench=(150, 150))[88:112]
        for centres in ((370, 396, 422), (370, 422), (396,), ()):
            with self.subTest(stripes=len(centres)):
                frame = self.dark_slot(centres, bench=(150, 150), seed=1)
                frame[118:142] = spare
                self.assertEqual(self.check.inspect("part", frame).judgement, "ERROR")

    def test_a_cable_lying_higher_is_not_a_second_cable(self):
        self.check.teach("part", self.dark_slot(bench=(150, 150)), [self.slot_group()])
        for shift in (-24, 24):
            frame = np.roll(self.dark_slot((570, 596, 622), bench=(150, 150), seed=1), shift, axis=0)
            result = self.check.inspect("part", frame)
            self.assertTrue(result.ok, result.error)

    def test_pictures_a_part_could_not_be_taught_from_are_kept(self):
        g = group(width=60)
        with self.assertRaises(ValueError):
            self.check.teach("part", [cable(), cable(seed=1)], [g])
        kept = Path(stripes.FAILED_READ_DIR)
        self.assertEqual(len(list(kept.glob("teach_*.png"))), 2)
        self.assertIn("cuts through", json.loads((kept / "teach.json").read_text())["error"])

    def test_reteaching_keeps_the_old_check_s_recipe(self):
        path = Path(self.check._model_path("part"))
        path.parent.mkdir(parents=True, exist_ok=True)
        old = json.dumps({"part_number": "part", "engine": "marker_engine", "groups": []})
        path.write_text(old, encoding="utf-8")
        self.assertEqual(self.check.inspect("part", cable()).judgement, "ERROR")
        self.check.teach("part", cable(), [group()])
        self.assertTrue(self.check.inspect("part", cable(seed=1)).ok)
        kept = path.parent / stripes.OLD_MODELS / path.name
        self.assertEqual(kept.read_text(encoding="utf-8"), old)
        self.check.teach("part", cable(), [group()])
        self.assertEqual(kept.read_text(encoding="utf-8"), old)
        self.assertEqual(self.check.taught_parts(), ["part"])


if __name__ == "__main__":
    unittest.main()
