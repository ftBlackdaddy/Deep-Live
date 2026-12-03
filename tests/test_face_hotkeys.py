"""Face library, hotkey parsing, the "Real camera" passthrough, and hotkey ->
face switching in the main window. No model is loaded and no global hotkey is
registered (the window is forced onto its in-app shortcut fallback)."""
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
from PySide6.QtWidgets import QApplication  # noqa: E402

import modules.globals  # noqa: E402
import modules.ui as ui  # noqa: E402
from modules.face_hotkeys import (  # noqa: E402
    NEXT, ORIGINAL, PREVIOUS, FaceLibrary, hotkey_problem, normalize_hotkey, win32_codes,
)

_APP = None


def setUpModule():
    global _APP
    _APP = QApplication.instance() or QApplication([])


def _image(dirname, name):
    import cv2
    path = os.path.join(dirname, name)
    cv2.imwrite(path, np.full((40, 40, 3), 90, dtype=np.uint8))
    return path


class HotkeyTextTest(unittest.TestCase):
    def test_normalize_orders_modifiers(self):
        self.assertEqual(normalize_hotkey("shift+ctrl+f5"), "Ctrl+Shift+F5")
        self.assertEqual(normalize_hotkey("Meta+Alt+x"), "Alt+Win+X")
        self.assertEqual(normalize_hotkey("Ctrl+Nope"), "")

    def test_win32_codes(self):
        self.assertEqual(win32_codes("Ctrl+Alt+1"), (0x0003, 0x31))
        self.assertEqual(win32_codes("Win+Num5"), (0x0008, 0x65))
        self.assertIsNone(win32_codes("Ctrl+"))

    def test_keys_that_would_block_typing_are_refused(self):
        self.assertIsNotNone(hotkey_problem("A"))
        self.assertIsNotNone(hotkey_problem("Shift+5"))
        self.assertIsNone(hotkey_problem("F9"))
        self.assertIsNone(hotkey_problem("Ctrl+Alt+5"))


class FaceLibraryTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.file = os.path.join(self.dir, "lib.json")
        self.a = _image(self.dir, "alice.png")
        self.b = _image(self.dir, "bob_smith.png")

    def test_add_assigns_names_and_free_hotkeys(self):
        lib = FaceLibrary(self.file)
        a, new_a = lib.add(self.a)
        b, _ = lib.add(self.b)
        again, new_again = lib.add(self.a)
        self.assertTrue(new_a)
        self.assertFalse(new_again)
        self.assertIs(again, a)
        self.assertEqual((a.name, b.name), ("alice", "bob smith"))
        self.assertEqual((a.hotkey, b.hotkey), ("Ctrl+Alt+1", "Ctrl+Alt+2"))

    def test_rebinding_moves_hotkey_off_previous_owner(self):
        lib = FaceLibrary(self.file)
        a, _ = lib.add(self.a)
        taken = lib.set_hotkey(ORIGINAL, "Ctrl+Alt+1")
        self.assertEqual(taken, a.action)
        self.assertEqual(a.hotkey, "")
        self.assertEqual(lib.hotkey_for(ORIGINAL), "Ctrl+Alt+1")

    def test_cycle_skips_missing_files(self):
        lib = FaceLibrary(self.file)
        a, _ = lib.add(self.a)
        gone, _ = lib.add(os.path.join(self.dir, "deleted.png"))
        b, _ = lib.add(self.b)
        lib.active = a.id
        self.assertIs(lib.cycle(1), b)
        self.assertIs(lib.cycle(-1), b)
        lib.active = ORIGINAL
        self.assertIs(lib.cycle(1), a)

    def test_round_trip_and_corrupt_file(self):
        lib = FaceLibrary(self.file)
        a, _ = lib.add(self.a)
        lib.active = a.id
        lib.hotkeys_enabled = False
        lib.save()
        loaded = FaceLibrary(self.file)
        loaded.load()
        self.assertEqual([f.path for f in loaded.faces], [a.path])
        self.assertEqual(loaded.active, a.id)
        self.assertFalse(loaded.hotkeys_enabled)

        with open(self.file, "w") as handle:
            handle.write("{not json")
        broken = FaceLibrary(self.file)
        broken.load()  # must not raise
        self.assertEqual(broken.faces, [])


class PassthroughWorkerTest(unittest.TestCase):
    """Real camera mode: the raw frame goes out even when the no-swap
    fallback would black it out, and detection is skipped."""

    def test_passthrough_bypasses_swap_and_fallback(self):
        capture_q, processed_q = queue.Queue(maxsize=2), queue.Queue(maxsize=2)
        stop = threading.Event()
        detections = []
        frame = np.full((16, 16, 3), 77, dtype=np.uint8)

        def detect(*_a):
            detections.append(1)
            return None

        saved = (modules.globals.live_passthrough, modules.globals.no_swap_fallback,
                 modules.globals.virtual_camera, modules.globals.map_faces,
                 modules.globals.source_path, modules.globals.live_mirror,
                 modules.globals.show_fps)
        self.addCleanup(lambda: (
            setattr(modules.globals, "live_passthrough", saved[0]),
            setattr(modules.globals, "no_swap_fallback", saved[1]),
            setattr(modules.globals, "virtual_camera", saved[2]),
            setattr(modules.globals, "map_faces", saved[3]),
            setattr(modules.globals, "source_path", saved[4]),
            setattr(modules.globals, "live_mirror", saved[5]),
            setattr(modules.globals, "show_fps", saved[6]),
        ))
        modules.globals.show_fps = False  # the overlay would alter the frame
        modules.globals.live_passthrough = True
        modules.globals.no_swap_fallback = "black"
        modules.globals.virtual_camera = False
        modules.globals.map_faces = False
        modules.globals.live_mirror = False
        modules.globals.source_path = None

        def next_output():
            deadline = time.time() + 5
            while time.time() < deadline:
                try:
                    capture_q.put_nowait(frame.copy())
                except queue.Full:
                    pass
                try:
                    return processed_q.get(timeout=0.05)
                except queue.Empty:
                    continue
            self.fail("worker produced no frame")

        with patch.object(ui, "get_frame_processors_modules", lambda *_: []), \
             patch.object(ui, "detect_one_face_fast", detect), \
             patch.object(ui, "detect_many_faces_fast", detect):
            worker = ui._ProcessingWorker(capture_q, processed_q, stop, 30.0)
            worker.start()
            try:
                out = next_output()
                self.assertTrue(np.array_equal(out, frame), "real camera frame was altered")
                self.assertEqual(detections, [], "detection ran in real camera mode")

                modules.globals.live_passthrough = False
                deadline = time.time() + 5
                while time.time() < deadline:
                    out = next_output()
                    if not out.any():
                        break
                self.assertFalse(out.any(), "leaving real camera should re-enable the fallback")
            finally:
                stop.set()
                worker.wait(5000)


class MainWindowHotkeyTest(unittest.TestCase):
    """Hotkey actions drive the active face end to end through MainWindow."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.lib_file = os.path.join(self.dir, "lib.json")
        self.a = _image(self.dir, "alice.png")
        self.b = _image(self.dir, "bob.png")
        self._saved = (modules.globals.source_path, modules.globals.live_passthrough)
        self.addCleanup(self._restore)
        modules.globals.source_path = None
        modules.globals.live_passthrough = False
        patches = [
            patch.object(ui, "FaceLibrary", lambda: FaceLibrary(self.lib_file)),
            patch.object(ui, "global_hotkeys_supported", lambda: False),
            patch.object(ui, "get_available_cameras", lambda: ([], ["No cameras found"])),
            patch.object(ui, "save_switch_states", lambda: None),
            # Don't pull the user's switch_states.json into other tests.
            patch.object(ui, "load_switch_states", lambda: None),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.win = ui.MainWindow(lambda: None, lambda *a, **k: None)
        self.addCleanup(self.win.deleteLater)

    def _restore(self):
        modules.globals.source_path, modules.globals.live_passthrough = self._saved

    def test_hotkeys_switch_faces_and_real_camera(self):
        win = self.win
        win._add_face_paths([self.a, self.b])
        lib = win._library
        alice, bob = lib.faces
        # First add with nothing active makes the first face active.
        self.assertEqual(modules.globals.source_path, alice.path)
        self.assertTrue(win._face_cards[alice.id].property("active"))

        win._on_hotkey(bob.action)
        self.assertEqual(modules.globals.source_path, bob.path)
        self.assertFalse(modules.globals.live_passthrough)

        win._on_hotkey(ORIGINAL)
        self.assertTrue(modules.globals.live_passthrough)
        self.assertTrue(win._face_cards[ORIGINAL].property("active"))
        self.assertEqual(win._active_name.text(), "Real camera")

        win._on_hotkey(NEXT)
        self.assertFalse(modules.globals.live_passthrough)
        self.assertEqual(modules.globals.source_path, alice.path)
        win._on_hotkey(PREVIOUS)
        self.assertEqual(modules.globals.source_path, bob.path)

        reloaded = FaceLibrary(self.lib_file)
        reloaded.load()
        self.assertEqual(reloaded.active, bob.id, "active face should persist")

    def test_disabled_hotkeys_do_nothing(self):
        win = self.win
        win._add_face_paths([self.a])
        win.sw_hotkeys.setChecked(False)
        win._on_hotkey(ORIGINAL)
        self.assertFalse(modules.globals.live_passthrough)

    def test_file_processing_needs_a_face(self):
        win = self.win
        win._on_hotkey(ORIGINAL)
        modules.globals.map_faces = False
        self.assertFalse(win._has_face_for_file())


if __name__ == "__main__":
    unittest.main()
