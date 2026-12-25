"""The cameras' pictures in the database, on a scratch database of its own
that is dropped afterwards; skipped when no MySQL server is reachable. Run
with python -m unittest tests.test_picture_storage"""
import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import mysql.connector

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import db                                                               # noqa: E402
import test_console                                                     # noqa: E402
from dataconsole import DataConsole                                     # noqa: E402
from tests import test_optical_check as drawn                           # noqa: E402
from vision_engine import captures                                      # noqa: E402

SCRATCH = "EOL_PICTURE_TEST_%d" % os.getpid()


class PictureStorageTest(unittest.TestCase):

    def setUp(self):
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        for target, name, value in (
                (db, "DATABASE", SCRATCH), (db, "_pool", None),
                (db, "warm_pool", lambda: None),
                (captures, "_ROOT_DIR", self.dir),
                (captures, "CAPTURES_DIR", os.path.join(self.dir, "vision_captures")),
                (test_console, "messagebox", mock.Mock())):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        try:
            server = db.connect_server(connection_timeout=3)
        except mysql.connector.Error as e:
            self.skipTest("no MySQL server: %s" % e)
        self.addCleanup(server.close)
        self.addCleanup(lambda: server.cursor().execute("DROP DATABASE IF EXISTS `%s`" % SCRATCH))
        self.assertTrue(db.init_database(raise_on_error=True))

    def save(self, status="NG"):
        """Save a test as the console does, its pictures taken by both cameras."""
        gui = test_console.EOLTesterGUI.__new__(test_console.EOLTesterGUI)
        gui.get_database_connection = db.connect
        for name in ("trace", "log_operator_action", "display_data"):
            setattr(gui, name, mock.Mock())
        for name in ("L2", "L3", "L4", "P3", "P4"):
            setattr(gui, "column" + name, False)
        gui.L1MaxValue = gui.P01Value = gui.P02Value = 1.0
        gui.machineID, gui.partNumber, gui.current_employee_id = "M1", "part", "E1"
        gui.cam1Result, gui.cam2Result = "NG", "PASS"
        frame = drawn.scene()
        gui.cam1Image = captures.save(frame, "CAM1", "part", "NG")
        gui.cam2Image = captures.save(255 - frame, "CAM2", "part", "PASS")
        self.assertTrue(gui.save_testing_data(status))
        gui.picture_worker.join(20)
        self.assertFalse(gui.picture_worker.is_alive())
        self.assertEqual(test_console.messagebox.showerror.call_count, 0)
        return gui

    def last_result(self):
        conn = db.connect()
        cursor = conn.cursor()
        cursor.execute("SELECT MAX(ID) FROM TBL_TEST_RESULTS")
        found = cursor.fetchone()[0]
        conn.close()
        return found

    def test_pictures_outlive_their_files(self):
        self.save()
        gui = self.save()
        for camera, path in (("CAM1", gui.cam1Image), ("CAM2", gui.cam2Image)):
            kept = captures.load(path)
            stored, jpeg = db.load_test_image(self.last_result(), camera), captures.read_bytes(path)
            self.assertEqual(stored[8:12], b"WEBP")
            self.assertLess(len(stored), 0.9 * len(jpeg))
            os.remove(captures.full_path(path))
            shown = DataConsole.load_picture(self.last_result(), camera, path)
            self.assertEqual(shown.shape, kept.shape)
            self.assertGreater(cv2.PSNR(shown, kept), 30)
        self.assertIsNone(DataConsole.load_picture(self.last_result() + 1, "CAM1", gui.cam1Image))

    def test_a_test_is_saved_without_its_pictures(self):
        with mock.patch.object(db, "save_test_image", side_effect=mysql.connector.Error("full")):
            gui = self.save()
        self.assertIsNotNone(self.last_result())
        self.assertIsNone(db.load_test_image(self.last_result(), "CAM1"))
        self.assertTrue(any("NOT STORED" in str(c) for c in gui.trace.call_args_list))

    def test_a_database_made_before_gets_the_table(self):
        conn = db.connect()
        conn.cursor().execute("DROP TABLE TBL_TEST_IMAGES")
        conn.close()
        self.assertTrue(db.init_database(raise_on_error=True))
        self.save()
        self.assertIsNotNone(db.load_test_image(self.last_result(), "CAM2"))


if __name__ == "__main__":
    unittest.main()
