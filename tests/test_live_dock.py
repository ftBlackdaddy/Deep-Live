"""The live preview docks inside the main window instead of popping out.

Runs the real widgets and worker threads offscreen with a stub camera; no
model is loaded and nothing is sent to the virtual camera."""
import os
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from PySide6.QtCore import QThread  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import modules.globals  # noqa: E402
import modules.ui as ui  # noqa: E402
from modules.face_hotkeys import FaceLibrary  # noqa: E402

_APP = None


def setUpModule():
    global _APP
    _APP = QApplication.instance() or QApplication([])


class _StubCapture:
    def __init__(self, device_index=0):
        self.actual_width, self.actual_height, self.actual_fps = 64, 48, 30.0
        self.released = False

    def start(self, width=0, height=0, fps=0):
        return True

    def read(self):
        time.sleep(0.02)
        return True, np.full((48, 64, 3), 120, dtype=np.uint8)

    def release(self):
        self.released = True


class _FakePriority:
    """Stands in for modules.process_priority so going live in a test never
    changes the test process's real CPU/GPU priority."""

    def __init__(self):
        self.calls = []

    def enable(self):
        self.calls.append("enable")
        return "Priority boost on: fake"

    def disable(self):
        self.calls.append("disable")
        return "Priority boost off"

    def hint(self):
        return ""


def _spin(ms=150):
    deadline = time.time() + ms / 1000
    while time.time() < deadline:
        _APP.processEvents()
        time.sleep(0.01)


class LiveDockTest(unittest.TestCase):
    def setUp(self):
        lib_file = os.path.join(tempfile.mkdtemp(), "lib.json")
        saved = {k: getattr(modules.globals, k) for k in (
            "virtual_camera", "live_passthrough", "map_faces", "source_path", "show_fps",
            "priority_boost")}
        self.addCleanup(lambda: [setattr(modules.globals, k, v) for k, v in saved.items()])
        modules.globals.virtual_camera = False
        modules.globals.live_passthrough = True  # real camera: no model needed
        modules.globals.map_faces = False
        modules.globals.show_fps = False
        modules.globals.priority_boost = True
        self.priority = _FakePriority()
        patches = [
            patch.object(ui, "process_priority", self.priority),
            patch.object(ui, "FaceLibrary", lambda: FaceLibrary(lib_file)),
            patch.object(ui, "global_hotkeys_supported", lambda: False),
            patch.object(ui, "get_available_cameras", lambda: ([], ["No cameras found"])),
            patch.object(ui, "save_switch_states", lambda: None),
            patch.object(ui, "load_switch_states", lambda: None),
            patch.object(ui, "VideoCapturer", _StubCapture),
            patch.object(ui, "get_frame_processors_modules", lambda *_: []),
            patch.object(ui, "detect_one_face_fast", lambda *_: None),
            patch.object(ui, "detect_many_faces_fast", lambda *_: None),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.win = ui.MainWindow(lambda: None, lambda *a, **k: None)
        self.win.resize(1200, 780)
        self.win.show()
        self._old_main = ui._MAIN
        ui._MAIN = self.win
        self.addCleanup(self._teardown)

    def _teardown(self):
        if ui._WEBCAM_PREVIEW is not None:
            ui._WEBCAM_PREVIEW.stop()
        ui._MAIN = self._old_main
        self.win.hide()
        self.win.deleteLater()
        _spin(50)

    def test_preview_docks_hides_pops_out_and_stops(self):
        win = self.win
        ui._open_webcam_preview(0)
        view = ui._WEBCAM_PREVIEW
        _spin(300)

        # Docked inside the main window, not a separate window.
        self.assertFalse(view.isWindow(), "live preview opened as its own window")
        self.assertIs(view.parentWidget(), win._preview_card)
        self.assertTrue(win._preview_card.isVisible())
        self.assertTrue(win._live)
        self.assertIsNotNone(view._view._image, "no frame reached the docked view")
        self.assertEqual(win._preview_card.height(), int((ui.SETTINGS_PANEL_WIDTH - 28) / (64 / 48)) + 2)

        # Hide: the card collapses to a bar, but the session keeps running.
        view._btn_hide.click()
        _spin()
        self.assertFalse(win._preview_card.isVisible())
        self.assertTrue(win._preview_bar.isVisible())
        self.assertTrue(view._processing_worker.isRunning(), "hiding stopped the live session")
        win._preview_bar_button.click()
        _spin()
        self.assertTrue(win._preview_card.isVisible())
        self.assertFalse(win._preview_bar.isVisible())

        # Pop out on request; closing the pop-out docks it back, still live.
        view._btn_pop.click()
        _spin()
        self.assertTrue(view.isWindow())
        self.assertTrue(win._preview_bar.isVisible())
        view.close()
        _spin()
        self.assertFalse(view.isWindow(), "closing the pop-out should dock it back")
        self.assertTrue(view._processing_worker.isRunning(), "closing the pop-out stopped live")
        self.assertTrue(win._preview_card.isVisible())

        # Stop Live ends the session even from the popped-out state.
        view._btn_pop.click()
        _spin()
        cap = view._cap
        win._on_live()
        _spin()
        self.assertIsNone(ui._WEBCAM_PREVIEW)
        self.assertFalse(win._live)
        self.assertTrue(view._processing_worker.isFinished())
        self.assertTrue(view._capture_worker.isFinished())
        self.assertTrue(cap.released)
        self.assertFalse(win._preview_card.isVisible())
        self.assertFalse(win._preview_bar.isVisible())

    def test_priority_boost_follows_live_and_the_switch(self):
        win = self.win
        ui._open_webcam_preview(0)
        view = ui._WEBCAM_PREVIEW
        _spin(100)
        self.assertEqual(self.priority.calls, ["enable"], "going live did not boost")
        self.assertEqual(view._processing_worker.priority(), QThread.Priority.HighestPriority)

        # Turning the switch off while live takes effect immediately.
        self.assertTrue(win.sw_priority_boost.isChecked())
        win.sw_priority_boost.setChecked(False)
        _spin(50)
        self.assertIs(modules.globals.priority_boost, False)
        self.assertEqual(self.priority.calls, ["enable", "disable"])
        self.assertEqual(view._processing_worker.priority(), QThread.Priority.NormalPriority)

        # Stopping live has nothing left to undo.
        win._on_live()
        _spin()
        self.assertIsNone(ui._WEBCAM_PREVIEW)
        self.assertEqual(self.priority.calls, ["enable", "disable"])

    def test_no_boost_when_the_setting_is_off(self):
        modules.globals.priority_boost = False
        ui._open_webcam_preview(0)
        _spin(100)
        self.win._on_live()
        _spin()
        self.assertEqual(self.priority.calls, [])

    def test_stopping_live_restores_priority(self):
        ui._open_webcam_preview(0)
        _spin(100)
        self.win._on_live()
        _spin()
        self.assertEqual(self.priority.calls, ["enable", "disable"])

    def test_caption_follows_active_face(self):
        ui._open_webcam_preview(0)
        view = ui._WEBCAM_PREVIEW
        _spin(100)
        self.assertEqual(view._view.caption, "Real camera")
        self.win.on_external_source()
        self.assertNotEqual(view._view.caption, "Real camera")


if __name__ == "__main__":
    unittest.main()
