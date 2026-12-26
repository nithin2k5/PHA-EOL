"""The vision checks in the test console, from START to the verdict. The
console's own window and the real optical measurement run on a drawn cable;
the camera, the PLC and the database are stand-ins. Run with
python -m unittest tests.test_console_vision"""
import contextlib
import io
import os
import shutil
import sys
import tempfile
import threading
import time
import tkinter as tk
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import icons                                                            # noqa: E402
import test_console                                                     # noqa: E402
from tests import test_optical_check as drawn                           # noqa: E402
from vision_engine.optical import optical_check                         # noqa: E402

PART = "drawn part"


class Stream:
    """A camera that always sees `frame`."""

    def __init__(self, frame):
        self.frame, self.count = frame, 0

    def read_after(self, count, timeout=0, copy=True):
        self.count += 1
        return self.frame.copy(), self.count

    def latest(self):
        return self.frame.copy()

    preview = latest

    def frames_read(self):
        return 1

    def is_alive(self):
        return True

    def release(self):
        pass


class ConsoleVisionTest(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.stream = Stream(drawn.scene())
        gui = test_console.EOLTesterGUI
        nothing = mock.Mock(return_value=None)
        config = {"vision_enabled": True, "cam2_enabled": False, "camera_source": "cam1"}
        for target, name, value in (
                (optical_check, "_MODELS_ROOT", self.dir),
                (optical_check, "_CHECKS", {}),
                (optical_check, "load_camera_config", lambda source: (0, drawn.W, drawn.H)),
                (test_console, "load_camera_config", lambda source: (0, drawn.W, drawn.H)),
                (test_console, "load_vision_config", lambda: dict(config)),
                (test_console.camera, "acquire", lambda *a: self.stream),
                (test_console.captures, "save", mock.Mock(return_value="picture.jpg")),
                (test_console.captures, "save_raw", nothing),
                (test_console.captures, "remove_old", nothing),
                (test_console, "messagebox", mock.Mock()),
                (test_console, "db", mock.Mock()),
                (gui, "connect_to_plc", nothing),
                (gui, "load_configuration_data", nothing),
                (gui, "initialize_employee_validation", nothing),
                (gui, "log_operator_action", nothing),
                (gui, "trace", nothing),
                (gui, "update_charts", nothing),
                (gui, "generate_lot_and_traceability", nothing),
                (gui, "save_testing_data", mock.Mock()),
                (gui, "start_plc_test", mock.Mock())):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

        # Pictures made for the last test's window went with it
        icons._cache.clear()
        test_console.ui._logo_images.clear()
        self.root = tk.Tk()
        self.addCleanup(self.root.destroy)
        self.gui = gui(self.root)
        self.until(lambda: hasattr(self.gui, "cam2_view") and self.gui.camera_streams)
        self.gui.employee_validation_complete = True
        self.gui.lot_size = 10
        self.gui.plc_client = mock.Mock()
        self.gui.partNumber = self.gui.current_part_number = PART

    def until(self, done, seconds=20):
        end = time.time() + seconds
        while not done():
            self.assertLess(time.time(), end, "timed out")
            self.root.update()
            time.sleep(0.01)

    def teach(self):
        check = optical_check.for_camera("cam1")
        frame = drawn.scene()
        check.save_scale(frame, [(20, 20), (220, 20)], 20.0)
        check.teach(PART, [frame], drawn.ROI, drawn.CAP_BOX, "left", drawn.LIMITS, drawn.FOAM_BOX)
        self.gui.show_taught_checks(1)

    def start(self, **kw):
        self.stream.frame = drawn.scene(seed=3, **kw)
        self.gui.start_test_click()
        self.until(lambda: self.gui.camera_checks_done and not self.gui.camera_check_running)

    def lines(self):
        return [line.cget("text") for line in self.gui.cam1_view.reading_lines]

    def test_good_cable_goes_on_to_the_plc(self):
        self.teach()
        self.assertEqual(self.lines()[0], "OPTICAL ready")
        self.start()
        self.assertEqual(self.gui.cam1Result, "PASS")
        self.assertRegex(self.lines()[0], r"^OPTICAL PASS A 4[45]\.\d\d  B 1[78]\.\d\d$")
        self.gui.start_plc_test.assert_called_once()
        self.gui.save_testing_data.assert_not_called()

    def result(self, passed=True):
        """The PLC's result comes in, every reading within its limits or not."""
        self.gui.passCounter, self.gui.failCounter = (0, 0) if passed else (0, 1)
        self.gui.deviceToRead = [] if passed else ["L1"]
        with mock.patch.object(self.gui, "score_spec_rows"), \
                mock.patch.object(self.gui, "check_traceability_duplicate", return_value=False):
            self.gui.rcvdTestRslt = True
            self.gui.test_result_command()
            self.until(lambda: not self.gui.rcvdTestRslt)

    def test_plc_starts_after_the_pictures_and_before_the_verdict(self):
        self.teach()
        judge, inspect, seen = threading.Event(), optical_check.OpticalCheck.inspect, []

        def slow(check, *args, **kw):
            judge.wait(20)
            return inspect(check, *args, **kw)

        def started():
            seen.append((self.stream.count, self.gui.camera_check_running))
            self.stream.frame = drawn.scene(foam=False)     # the pull moves the cable
        self.gui.start_plc_test.side_effect = started
        self.stream.frame, before = drawn.scene(seed=3), self.stream.count
        with mock.patch.object(optical_check.OpticalCheck, "inspect", slow):
            self.gui.start_test_click()
            self.gui.start_plc_test.assert_not_called()
            self.until(lambda: seen)
            self.assertGreaterEqual(seen[0][0], before + 3)
            self.assertTrue(seen[0][1])
            # The PLC is done first: the cable waits for the cameras
            self.gui.rcvdTestRslt = True
            with mock.patch.object(self.gui, "score_spec_rows"), \
                    mock.patch.object(self.gui, "check_traceability_duplicate",
                                      return_value=False):
                self.gui.passCounter, self.gui.deviceToRead = 0, []
                self.gui.test_result_command()
                self.root.update()
                self.gui.save_testing_data.assert_not_called()
                judge.set()
                self.until(lambda: self.gui.save_testing_data.called)
        self.gui.save_testing_data.assert_called_once_with("OK")

    def test_push_button_is_held_until_the_cable_is_saved(self):
        self.teach()
        self.gui.machineOnPLCCoilAddress, order = "M1000", []
        self.gui.save_testing_data.side_effect = lambda status: order.append(status)
        self.gui.MACHINE_ON_OFF_TIME = 0
        with mock.patch.object(self.gui, "write_named_coil",
                               side_effect=lambda name, address, on: (
                                   name != 'MACHINE ON' or order.append(on) or True)):
            self.stream.frame = drawn.scene(seed=3)
            self.result()       # started by the push button: not checked yet
            self.assertEqual(order, [False, "OK", False, True])
            order.clear()
            self.start()        # checked before the PLC's result: nothing to hold
            self.result()
            self.assertEqual(order, ["OK", False, True])

    def push_button(self, held=True):
        """A console that reads the push button, with a PLC at HOME."""
        self.button = False
        self.gui.push_button_held = held
        self.gui.pushButtonPLCAddress, self.gui.machineOnPLCCoilAddress = "P0008", "M1000"
        self.gui.process_addresses = [f"M{n}" for n in range(8)]
        self.gui.latest_plc_status = {"M0": True, "M1": True}
        self.coils = [True, True] + [False] * 6
        self.gui.plc_client.read_coils.side_effect = lambda *a, **kw: mock.Mock(
            isError=lambda: False, bits=self.coils)
        self.gui.plc_client.read_discrete_inputs.side_effect = lambda *a, **kw: mock.Mock(
            isError=lambda: False, bits=[self.button])
        self.addCleanup(setattr, self.gui, "watching_push_button", False)
        self.gui.start_push_button_watch()
        self.until(lambda: self.gui.plc_client.read_discrete_inputs.call_count > 1)

    def press(self):
        self.button = True
        count = self.gui.plc_client.read_discrete_inputs.call_count
        self.until(lambda: self.gui.plc_client.read_discrete_inputs.call_count > count + 2)
        self.button = False
        self.until(lambda: self.gui.plc_client.read_discrete_inputs.call_count > count + 5)
        self.root.update()

    def test_push_button_starts_like_start(self):
        self.teach()
        self.push_button()
        order = []
        self.gui.save_testing_data.side_effect = order.append
        self.gui.start_plc_test.side_effect = lambda: (
            order.append("start"), setattr(self.gui, "plc_test_started", time.time()),
            self.coils.__setitem__(1, False),       # it leaves HOME
            setattr(self.gui, "latest_plc_status", {"M0": True}))
        self.stream.frame = drawn.scene(seed=3)
        with mock.patch.object(self.gui, "write_named_coil",
                               side_effect=lambda name, address, on: (
                                   name != 'MACHINE ON' or order.append(on) or True)):
            before = self.stream.count
            self.press()
            self.until(lambda: order)
            self.assertGreaterEqual(self.stream.count, before + 3)
            self.press()                    # while the test runs: not again
            self.until(lambda: self.gui.camera_checks_done)
            self.result()
            # Machine On stays off between tests, so the PLC cannot start alone
            self.assertEqual(order, ["start", False, "OK", False])
            self.press()
            self.until(lambda: order.count("start") == 2)

    def test_button_that_starts_the_plc_takes_the_pictures(self):
        self.teach()
        self.push_button(held=False)
        saved = []
        self.gui.save_testing_data.side_effect = saved.append
        with mock.patch.object(self.gui, "write_named_coil", return_value=True), \
                mock.patch.object(self.gui, "check_traceability_duplicate", return_value=False), \
                mock.patch.object(self.gui, "score_spec_rows"):
            # Good, bad and good again, each pressed before the last is cleared away
            for kw, verdict in (({}, "OK"), (dict(foam_end=740), "NG"), ({}, "OK")):
                self.stream.frame = drawn.scene(seed=3, **kw)
                self.press()
                self.until(lambda: not self.gui.rcvdTestRslt and self.gui.camera_checks_done)
                self.gui.passCounter, self.gui.deviceToRead = 0, []
                self.gui.rcvdTestRslt = True
                self.gui.test_result_command()
                self.assertEqual(saved.pop(), verdict)
                self.assertEqual(saved, [])
                self.assertTrue(self.gui.next_cycle_job)
        self.gui.start_plc_test.assert_not_called()

    def test_result_during_the_pictures_of_a_button_test_counts(self):
        self.push_button(held=False)
        self.gui.take_pictures = lambda number, checks: time.sleep(0.5) or []
        self.gui.push_button_start()
        self.assertTrue(self.gui.camera_check_running)
        self.assertFalse(self.gui.taking_pictures)

    def test_plc_that_starts_by_itself_is_not_started_again(self):
        self.teach()
        self.push_button()
        self.stream.frame = drawn.scene(seed=3)
        with mock.patch.object(self.gui, "start_check_async") as watched:
            self.gui.start_test_click()
            self.coils[1] = False       # the last poll still has it at HOME
            self.until(lambda: watched.called)
        self.gui.start_plc_test.assert_not_called()

    def test_plc_is_told_the_verdict(self):
        self.gui.process_addresses = [f"M{n}" for n in range(8)] + ["M0088", "M0089"]
        coils = {"M0088": True, "M0089": True}      # left on by a crash, say
        with mock.patch.object(self.gui, "write_named_coil",
                               side_effect=lambda name, address, on: (
                                   coils.__setitem__(address, on) or True)):
            self.start()                            # nothing taught: nothing sent
            self.assertEqual(coils, {"M0088": True, "M0089": True})
            self.teach()
            for kw, told in (({}, (True, False)), (dict(foam_end=740), (False, True)),
                             (dict(foam=False), (False, True)), ({}, (True, False))):
                self.start(**kw)
                self.assertEqual((coils["M0088"], coils["M0089"]), told, kw)
                late = dict(coils)
                self.result()
                self.assertEqual((coils["M0088"], coils["M0089"]), (False, False))
                # A poll from before it was taken back is no verdict of the PLC's
                self.gui.update_camera_status(late)
                self.assertEqual(self.gui.cam1Result, "")
            self.gui.update_camera_status(coils)
            self.gui.update_camera_status(dict(coils, M0088=True))      # the PLC's own
            self.assertEqual(self.gui.cam1Result, "PASS")

    def test_error_showing_the_verdict_still_saves_ng(self):
        self.teach()
        with mock.patch.object(self.gui.cam1_view, "hold", side_effect=RuntimeError):
            self.start()
        self.result()
        self.gui.save_testing_data.assert_called_once_with("NG")

    def test_waits_until_the_cable_is_still(self):
        self.teach()
        good, moved = drawn.scene(seed=3), drawn.scene(foam_end=740)
        frames = [moved, good] * 4 + [good] * 20
        self.stream.read_after = lambda count, timeout=0, copy=True: (
            frames[min(count, len(frames) - 1)].copy(), count + 1)
        self.stream.frames_read = lambda: 0
        taken, still = test_console.camera.take_still(0, drawn.W, drawn.H, 3)
        self.assertTrue(still)
        self.assertEqual([(f == good).all() for f in taken], [True] * 3)
        frames[:] = [moved, good] * 5000
        taken, still = test_console.camera.take_still(0, drawn.W, drawn.H, 3, timeout=0.3)
        self.assertEqual(len(taken), 3)

    def test_no_picture_never_starts_the_plc(self):
        self.teach()
        self.stream.read_after = lambda count, timeout=0, copy=True: (None, count)
        self.gui.start_test_click()
        self.until(lambda: self.gui.save_testing_data.called)
        self.gui.save_testing_data.assert_called_once_with("NG")
        self.gui.start_plc_test.assert_not_called()

    def test_no_cable_is_not_saved(self):
        self.teach()
        self.start()
        self.gui.no_cable = True
        self.result(passed=False)
        self.gui.save_testing_data.assert_not_called()

    def test_result_of_the_test_before_is_ignored_while_taking_pictures(self):
        coils = [f"M{n}" for n in range(8)]
        self.gui.process_addresses = coils
        self.gui.status_monitoring_active = True
        with mock.patch.object(self.gui, "test_result_command") as scored:
            self.gui.taking_pictures = True
            self.gui.plc_status_queue.put_nowait({"M6": True})
            self.gui.monitor_plc_status()
            self.gui.taking_pictures = False
            self.assertFalse(self.gui.rcvdTestRslt)
            for status in ({"M6": True}, {"M6": False}):
                self.gui.plc_status_queue.put_nowait(status)
                self.until(self.gui.plc_status_queue.empty)
                self.assertFalse(self.gui.rcvdTestRslt)
            self.gui.plc_status_queue.put_nowait({"M6": True})
            self.until(lambda: scored.called)

    def test_bad_cable_is_saved_ng_whatever_the_plc_says(self):
        self.teach()
        for kw, verdict in ((dict(foam_end=740), "NG"), (dict(foam=False), "ERROR"),
                            (dict(cap=(60, 160, 80)), "ERROR")):
            self.gui.save_testing_data.reset_mock()
            self.gui.start_plc_test.reset_mock()
            self.start(**kw)
            self.assertEqual(self.gui.cam1Result, verdict)
            self.assertTrue(self.lines()[0].startswith("OPTICAL " + verdict), self.lines())
            self.assertEqual("cap" in kw, self.lines()[0].endswith("GREEN CAP"), self.lines())
            self.gui.start_plc_test.assert_called_once()
            self.gui.save_testing_data.assert_not_called()
            self.assertTrue(self.gui.camera_ng_popup.winfo_exists())
            self.result(passed=True)
            self.gui.save_testing_data.assert_called_once_with("NG")
            # What was found stays on screen after the reset for the next cable
            self.until(lambda: self.gui.cam1Result == "")
            self.assertTrue(self.lines()[0].startswith("OPTICAL " + verdict), self.lines())

    def test_part_not_taught_says_so(self):
        self.gui.show_taught_checks(1)
        self.gui.show_taught_checks(2)
        self.assertEqual(self.lines()[0], "Nothing taught for this part")
        self.assertEqual(self.gui.cam2_view.readings, [])      # switched off
        self.start()
        self.gui.start_plc_test.assert_called_once()


if __name__ == "__main__":
    unittest.main()
