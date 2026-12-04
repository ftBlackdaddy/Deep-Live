"""Regression tests for live-preview teardown and source handling in modules.ui.

Runs the real widgets and worker threads under Qt's offscreen platform. No
model is ever loaded: face detection and the frame-processor list are stubbed,
so the tests exercise control flow only and stay fast.
"""
import copy
import json
import os
import queue
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from PySide6.QtCore import QThread, Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import modules.globals  # noqa: E402
import modules.ui as ui  # noqa: E402

_APP = None


def setUpModule():
    global _APP
    _APP = QApplication.instance() or QApplication([])


def _frame():
    return np.zeros((16, 16, 3), dtype=np.uint8)


class _StubCapture:
    """Stands in for VideoCapturer. read() is deliberately slow so that
    shutdown has to wait for a worker that is mid-operation."""

    read_delay = 0.3

    def __init__(self, device_index=0):
        self.actual_width = 16
        self.actual_height = 16
        self.actual_fps = 30.0
        self.released = False

    def start(self, width=0, height=0, fps=0):
        return True

    def read(self):
        time.sleep(self.read_delay)
        return True, _frame()

    def release(self):
        self.released = True


class _FastCapture(_StubCapture):
    read_delay = 0.01


class _DeadCapture(_StubCapture):
    def start(self, width=0, height=0, fps=0):
        return False


class _FakePriority:
    """Stands in for modules.process_priority: records calls, touches no OS state."""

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


def _quiet_live_globals(test):
    """No source face, no mapping, and nothing sent to the real virtual camera
    (it defaults to on); restored after the test."""
    saved = {k: getattr(modules.globals, k) for k in (
        "virtual_camera", "source_path", "map_faces", "live_passthrough")}
    test.addCleanup(lambda: [setattr(modules.globals, k, v) for k, v in saved.items()])
    modules.globals.virtual_camera = False
    modules.globals.source_path = None
    modules.globals.map_faces = False
    modules.globals.live_passthrough = False


def _live_patches(capture=_StubCapture):
    """Stub camera, no models, no frame processors."""
    return [
        patch.object(ui, "VideoCapturer", capture),
        patch.object(ui, "get_frame_processors_modules", lambda *_: []),
        patch.object(ui, "detect_one_face_fast", lambda *_: None),
        patch.object(ui, "detect_many_faces_fast", lambda *_: None),
    ]


class CloseEventShutdownTest(unittest.TestCase):
    """A worker that outlives the grace period must still be joined.

    Parking it instead only defers Qt's fatal 'QThread: Destroyed while thread
    is still running' to interpreter exit.
    """

    def test_close_event_leaves_no_running_worker(self):
        modules.globals.source_path = None
        modules.globals.map_faces = False
        with patch.object(ui, "VideoCapturer", _StubCapture), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: []), \
             patch.object(ui, "detect_one_face_fast", lambda *_: None), \
             patch.object(ui, "detect_many_faces_fast", lambda *_: None), \
             patch.object(ui, "WORKER_SHUTDOWN_GRACE_MS", 50):
            window = ui.WebcamPreviewWindow(0)
            self.addCleanup(window.deleteLater)
            time.sleep(0.2)
            window.close()

            for name in ("_capture_worker", "_processing_worker"):
                worker = getattr(window, name)
                self.assertTrue(
                    worker.isFinished(),
                    f"{name} was still running when closeEvent returned",
                )
            self.assertTrue(window._cap.released)
            self.assertFalse(
                hasattr(ui, "_STRAY_WORKERS"),
                "workers must be joined, not parked: a parked QThread is still "
                "destroyed at interpreter exit, which aborts the process",
            )

    def test_close_event_survives_failed_camera_start(self):
        """__init__ returns early when the camera will not open, so closeEvent
        runs against a half-built window."""
        with patch.object(ui, "VideoCapturer", _DeadCapture):
            window = ui.WebcamPreviewWindow(0)
            self.addCleanup(window.deleteLater)
            window.close()  # must not raise AttributeError


class ShutdownExitCodeTest(unittest.TestCase):
    """The end-to-end property: a worker that outlives the grace period must
    not take the process down on the way out."""

    CHILD = r"""
import os, sys, time
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, {root!r})
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
import modules.globals, modules.ui as ui

class Slow:
    def __init__(self, i=0):
        self.actual_width = 16; self.actual_height = 16; self.actual_fps = 30.0
    def start(self, *a, **k): return True
    def read(self):
        time.sleep(0.4)
        return True, np.zeros((16, 16, 3), dtype=np.uint8)
    def release(self): pass

ui.VideoCapturer = Slow
ui.get_frame_processors_modules = lambda *_: []
ui.detect_one_face_fast = lambda *_: None
ui.detect_many_faces_fast = lambda *_: None
ui.WORKER_SHUTDOWN_GRACE_MS = 50
modules.globals.source_path = None
modules.globals.map_faces = False

app = QApplication([])
win = ui.WebcamPreviewWindow(0)
win.show()
def finish():
    win.close()
    app.quit()
QTimer.singleShot(300, finish)
app.exec()
"""

    def test_process_exits_cleanly(self):
        import subprocess
        import tempfile
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as handle:
            handle.write(self.CHILD.format(root=root))
            child = handle.name
        self.addCleanup(lambda: os.path.exists(child) and os.remove(child))

        result = subprocess.run(
            [sys.executable, child], capture_output=True, text=True, timeout=120
        )
        output = result.stdout + result.stderr
        self.assertNotIn("QThread: Destroyed", output, output[-2000:])
        self.assertEqual(result.returncode, 0, output[-2000:])


class SourceReloadTest(unittest.TestCase):
    """Picking an unreadable source must not disable swapping for a source
    that does work: A -> unreadable B -> A has to reload A."""

    def test_switching_back_to_a_working_source_reloads_it(self):
        reads = []
        lock = threading.Lock()

        def fake_imread(path, *_a, **_kw):
            with lock:
                reads.append(path)
            return None if path == "B" else _frame()

        capture_q = queue.Queue(maxsize=2)
        processed_q = queue.Queue(maxsize=2)
        stop = threading.Event()

        _quiet_live_globals(self)
        modules.globals.source_path = "A"

        def count(path):
            with lock:
                return reads.count(path)

        def feed_until(predicate, timeout=5.0):
            deadline = time.time() + timeout
            while time.time() < deadline:
                try:
                    capture_q.put_nowait(_frame())
                except queue.Full:
                    try:
                        processed_q.get_nowait()
                    except queue.Empty:
                        pass
                if predicate():
                    return True
                time.sleep(0.01)
            return False

        with patch.object(ui, "imread_unicode", fake_imread), \
             patch.object(ui, "get_one_face", lambda *_: object()), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: []), \
             patch.object(ui, "detect_one_face_fast", lambda *_: None), \
             patch.object(ui, "detect_many_faces_fast", lambda *_: None), \
             patch.object(ui, "update_status", lambda *_: None):
            worker = ui._ProcessingWorker(capture_q, processed_q, stop, 30.0)
            worker.start()
            try:
                self.assertTrue(feed_until(lambda: count("A") >= 1), "A never loaded")
                modules.globals.source_path = "B"
                self.assertTrue(feed_until(lambda: count("B") >= 1), "B never tried")
                modules.globals.source_path = "A"
                self.assertTrue(
                    feed_until(lambda: count("A") >= 2),
                    "A was not reloaded after an unreadable source; the cached "
                    "path kept swapping disabled",
                )
            finally:
                stop.set()
                worker.wait(5000)


class DrainToNewestFrameTest(unittest.TestCase):
    """A slowed-down worker processes the newest frame, not a stale one."""

    def test_worker_skips_to_the_newest_queued_frame(self):
        saved = {k: getattr(modules.globals, k) for k in (
            "live_passthrough", "virtual_camera", "live_mirror")}
        self.addCleanup(lambda: [setattr(modules.globals, k, v) for k, v in saved.items()])
        modules.globals.live_passthrough = True  # plain camera: no model needed
        modules.globals.virtual_camera = False
        modules.globals.live_mirror = False

        capture_q = queue.Queue(maxsize=2)
        processed_q = queue.Queue(maxsize=2)
        stop = threading.Event()
        capture_q.put(np.full((16, 16, 3), 1, dtype=np.uint8))
        capture_q.put(np.full((16, 16, 3), 2, dtype=np.uint8))

        with patch.object(ui, "get_frame_processors_modules", lambda *_: []):
            worker = ui._ProcessingWorker(capture_q, processed_q, stop, 30.0)
            worker.start()
            try:
                first = processed_q.get(timeout=5)
            finally:
                stop.set()
                worker.wait(5000)
        self.assertEqual(int(first[0, 0, 0]), 2, "the stale frame was processed first")
        self.assertTrue(processed_q.empty(), "the stale frame was processed as well")


class MinimizedPreviewTest(unittest.TestCase):
    """A minimized window skips the drawing work but keeps draining."""

    def _pump(self, window, seconds):
        deadline = time.time() + seconds
        while time.time() < deadline:
            window._tick()
            time.sleep(0.01)

    def test_minimized_preview_skips_drawing(self):
        _quiet_live_globals(self)
        patches = _live_patches(_FastCapture)
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        window = ui.WebcamPreviewWindow(0)
        self.addCleanup(window.deleteLater)
        try:
            window._timer.stop()  # _tick is driven by hand below
            drawn = []
            window._view.set_frame = drawn.append
            window.show()

            window.setWindowState(Qt.WindowState.WindowMinimized)
            self.assertTrue(window.isMinimized())
            self._pump(window, 0.4)
            self.assertEqual(drawn, [], "a minimized preview was still drawn")

            window.setWindowState(Qt.WindowState.WindowNoState)
            self._pump(window, 0.4)
            self.assertTrue(drawn, "the restored preview never drew a frame")
        finally:
            window.close()  # joins the workers while the stubs are in place


class PriorityBoostWiringTest(unittest.TestCase):
    """apply_priority_boost raises the workers and the process, and the
    session gives the priority back when it ends."""

    def test_boost_raises_threads_and_close_restores(self):
        fake = _FakePriority()
        patches = _live_patches() + [patch.object(ui, "process_priority", fake)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        _quiet_live_globals(self)
        window = ui.WebcamPreviewWindow(0)
        self.addCleanup(window.deleteLater)
        workers =(window._capture_worker, window._processing_worker)
        try:
            self.assertEqual(window.apply_priority_boost(True), "Priority boost on: fake")
            for worker in workers:
                self.assertEqual(worker.priority(), QThread.Priority.HighestPriority)

            self.assertEqual(window.apply_priority_boost(False), "Priority boost off")
            for worker in workers:
                self.assertEqual(worker.priority(), QThread.Priority.NormalPriority)
            self.assertEqual(fake.calls, ["enable", "disable"])

            # Off again while already off: nothing to undo.
            window.apply_priority_boost(False)
            self.assertEqual(fake.calls, ["enable", "disable"])

            window.apply_priority_boost(True)
        finally:
            window.close()
        self.assertEqual(
            fake.calls, ["enable", "disable", "enable", "disable"],
            "closing a boosted session must restore the priority exactly once",
        )

    def test_session_whose_camera_failed_is_never_boosted(self):
        _quiet_live_globals(self)
        fake = _FakePriority()
        with patch.object(ui, "VideoCapturer", _DeadCapture), \
             patch.object(ui, "process_priority", fake):
            window = ui.WebcamPreviewWindow(0)
            self.addCleanup(window.deleteLater)
            self.assertEqual(window.apply_priority_boost(True), "")
            window.close()
        self.assertEqual(fake.calls, [])


class PriorityBoostSettingTest(unittest.TestCase):
    """The switch is saved and loaded like the other live settings."""

    def setUp(self):
        # Work in a temp folder: save_switch_states writes ./switch_states.json,
        # and the user's real one sits in the repo root.
        old_cwd = os.getcwd()
        os.chdir(tempfile.mkdtemp())
        self.addCleanup(os.chdir, old_cwd)
        saved = {
            k: copy.deepcopy(v) for k, v in vars(modules.globals).items()
            if not k.startswith("_")
            and isinstance(v, (bool, int, float, str, tuple, list, dict, type(None)))
        }
        self.addCleanup(lambda: [setattr(modules.globals, k, v) for k, v in saved.items()])

    def test_saved_value_round_trips(self):
        modules.globals.priority_boost = False
        ui.save_switch_states()
        modules.globals.priority_boost = True
        ui.load_switch_states()
        self.assertIs(modules.globals.priority_boost, False)

    def test_bad_or_missing_value_keeps_the_current_one(self):
        for state in ({"priority_boost": "yes"}, {}):
            with open("switch_states.json", "w") as handle:
                json.dump(state, handle)
            modules.globals.priority_boost = True
            ui.load_switch_states()
            self.assertIs(modules.globals.priority_boost, True, state)


class RandomFaceDownloadTest(unittest.TestCase):
    """A failed fetch must not damage the image already in use."""

    class _Label:
        def setPixmap(self, _pixmap): pass
        def setText(self, _text): pass

    class _Response:
        def __init__(self, content, content_type="image/jpeg"):
            self.content = content
            self.headers = {"content-type": content_type}

        def raise_for_status(self):
            return None

    def _good_jpeg(self):
        import cv2
        ok, buf = cv2.imencode(".jpg", np.full((32, 32, 3), 128, dtype=np.uint8))
        self.assertTrue(ok)
        return buf.tobytes()

    def test_failed_download_leaves_previous_image_intact(self):
        import tempfile
        target = os.path.join(tempfile.gettempdir(), "deep_live_cam_random_face.jpg")
        staging = f"{target}.part"
        good = self._good_jpeg()
        with open(target, "wb") as handle:
            handle.write(good)
        self.addCleanup(lambda: os.path.exists(target) and os.remove(target))
        modules.globals.source_path = target

        stub = type("Stub", (), {"source_label": self._Label()})()
        # Claims to be an image, but the bytes do not decode.
        bad = self._Response(b"<!DOCTYPE html><html>not an image</html>")
        with patch.object(ui.requests, "get", lambda *_a, **_kw: bad):
            ui.MainWindow._on_random_face(stub)

        with open(target, "rb") as handle:
            self.assertEqual(handle.read(), good, "the image in use was overwritten")
        self.assertEqual(modules.globals.source_path, target)
        self.assertFalse(os.path.exists(staging), "staging file was left behind")

    def test_successful_download_replaces_the_image(self):
        import tempfile
        target = os.path.join(tempfile.gettempdir(), "deep_live_cam_random_face.jpg")
        self.addCleanup(lambda: os.path.exists(target) and os.remove(target))
        fresh = self._good_jpeg()

        stub = type("Stub", (), {"source_label": self._Label()})()
        with patch.object(ui.requests, "get", lambda *_a, **_kw: self._Response(fresh)):
            ui.MainWindow._on_random_face(stub)

        self.assertEqual(modules.globals.source_path, target)
        with open(target, "rb") as handle:
            self.assertEqual(handle.read(), fresh)


if __name__ == "__main__":
    unittest.main()
