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
import time
import tkinter as tk
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import test_console                                                     # noqa: E402
from tests import test_optical_check as drawn                           # noqa: E402
from vision_engine.optical import optical_check                         # noqa: E402

PART = "drawn part"


class Stream:
    """A camera that always sees `frame`."""

    def __init__(self, frame):
        self.frame, self.count = frame, 0

    def read_after(self, count, timeout=0):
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

    def test_bad_cable_is_saved_ng_and_never_reaches_the_plc(self):
        self.teach()
        for kw, verdict in ((dict(foam_end=740), "NG"), (dict(foam=False), "ERROR"),
                            (dict(cap=(60, 160, 80)), "ERROR")):
            self.gui.save_testing_data.reset_mock()
            self.start(**kw)
            self.assertEqual(self.gui.cam1Result, verdict)
            self.assertTrue(self.lines()[0].startswith("OPTICAL " + verdict), self.lines())
            self.assertEqual("cap" in kw, self.lines()[0].endswith("GREEN CAP"), self.lines())
            self.gui.save_testing_data.assert_called_once_with("NG")
            self.gui.start_plc_test.assert_not_called()
            self.assertTrue(self.gui.camera_ng_popup.winfo_exists())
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
