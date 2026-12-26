"""The main window: saved settings, the File tab and its jobs, cameras, the
file preview and the mappers.

Real widgets under Qt's offscreen platform. The camera, the models and the
file dialogs are stand-ins."""

import copy
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QDropEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

import modules.globals as settings  # noqa: E402
from modules import file_job, imwrite_unicode, ui  # noqa: E402
from modules.face_hotkeys import FaceLibrary  # noqa: E402

_APP = None


def setUpModule():
    global _APP
    _APP = QApplication.instance() or QApplication([])


def spin(until, seconds=5.0):
    """Run the window's events until something is the case."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        _APP.processEvents()
        if until():
            return True
        time.sleep(0.005)
    return False


class _Settings(unittest.TestCase):
    """Puts modules.globals back, and works in an empty folder: the settings
    file belongs to the current folder, and the real one is in the repo."""

    def setUp(self):
        saved = {name: copy.deepcopy(value) for name, value in vars(settings).items()
                 if not name.startswith("_")
                 and isinstance(value, (bool, int, float, str, tuple, list, dict, type(None)))}
        self.addCleanup(lambda: [setattr(settings, name, value) for name, value in saved.items()])
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        self.folder = folder.name
        os.chdir(self.folder)

    def path(self, *names):
        return os.path.join(self.folder, *names)


class SavedSettingsTest(_Settings):
    def load(self, text):
        with open(ui.SETTINGS_FILE, "wb") as f:
            f.write(text if isinstance(text, bytes) else json.dumps(text).encode())
        ui.load_switch_states()

    def test_unusable_file_leaves_the_defaults(self):
        settings.keep_fps, settings.fp_ui = True, {"face_enhancer": False}
        for content in ([], None, 3, b"", b"{", b"\xff\xfe\x00", {"keep_fps": "no", "fp_ui": None},
                        {"fp_ui": ["face_enhancer"], "capture_resolution": ["x", None], "det_size": [640],
                         "no_swap_fallback": {}, "vcam_color": 7, "forehead_height": "high"}):
            with self.subTest(content=content):
                self.load(content)
                self.assertIs(settings.keep_fps, True)
                self.assertEqual(settings.fp_ui, {"face_enhancer": False})

    def test_settings_survive_a_restart(self):
        chosen = dict(keep_fps=False, many_faces=True, live_async_swap=True, color_correction=True,
                      forehead_height=0.35, capture_resolution=(1280, 720), det_size=320,
                      no_swap_fallback="freeze", camera_name="Kamera \u00e9",
                      fp_ui={"face_enhancer": True, "face_enhancer_gpen256": False,
                             "face_enhancer_gpen512": False})
        for name, value in chosen.items():
            setattr(settings, name, value)
        ui.save_switch_states()
        self.assertEqual(os.listdir(), [ui.SETTINGS_FILE], "a temporary file was left")
        for name, other in (("keep_fps", True), ("many_faces", False), ("live_async_swap", False),
                            ("color_correction", False), ("forehead_height", 1.0),
                            ("capture_resolution", (640, 480)), ("det_size", 640),
                            ("no_swap_fallback", "original"), ("camera_name", None),
                            ("fp_ui", dict.fromkeys(chosen["fp_ui"], False))):
            setattr(settings, name, other)
        ui.load_switch_states()
        self.assertEqual({name: getattr(settings, name) for name in chosen}, chosen)

    def test_missing_enhancer_key_does_not_disable_the_others(self):
        settings.fp_ui = {"face_enhancer": False, "face_enhancer_gpen256": False}
        self.load({"fp_ui": {"face_enhancer_gpen256": True, "unknown": True}})
        self.assertEqual(settings.fp_ui, {"face_enhancer": False, "face_enhancer_gpen256": True})

    def test_old_blue_camera_switch_stays_off(self):
        # Up to 1.0.5 it was saved but did nothing live.
        settings.color_correction = False
        self.load({"color_correction": True})
        self.assertIs(settings.color_correction, False)

    def test_failed_save_keeps_the_old_file(self):
        self.load({"keep_fps": False})
        with mock.patch.object(ui.json, "dump", side_effect=OSError("disk full")), \
                mock.patch("builtins.print"):
            ui.save_switch_states()
        with open(ui.SETTINGS_FILE, encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"keep_fps": False})

    def test_damaged_face_library_opens(self):
        for content in ({"faces": None}, {"faces": 3, "hotkeys": None}, []):
            with open("library.json", "w", encoding="utf-8") as f:
                json.dump(content, f)
            library = FaceLibrary("library.json")
            library.load()
            self.assertEqual(library.faces, [])


class _Window(_Settings):
    cameras = [([0, 1], ["Front", "Desk"])]

    def setUp(self):
        super().setUp()
        self.status = []
        self.found_cameras = list(self.cameras)
        for name, value in dict(
            virtual_camera=False, live_passthrough=True, map_faces=False, source_path=None, target_path=None,
            output_path=None, priority_boost=False, opacity=1.0, forehead_height=1.0, camera_name=None,
            frame_processors=[], fp_ui=dict.fromkeys(settings.fp_ui, False),
        ).items():
            setattr(settings, name, value)
        for patcher in (
            mock.patch.object(ui, "FaceLibrary", lambda: FaceLibrary(self.path("library.json"))),
            mock.patch.object(ui, "global_hotkeys_supported", lambda: False),
            mock.patch.object(ui, "get_available_cameras", self.list_cameras),
            mock.patch.object(ui, "get_frame_processors_modules", lambda *_: list(self.processors)),
            mock.patch.object(ui, "update_status", self.say),
            mock.patch.object(ui, "_ENHANCER_LOADER", mock.Mock(spec=ui._EnhancerLoader)),
            mock.patch.object(ui, "_PREVIEW", None),
            mock.patch.object(ui, "_MAIN", None),
            mock.patch("builtins.print"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.processors = []
        self.start_job = mock.Mock(return_value=True)
        self.window = ui.MainWindow(lambda: self.start_job(), mock.Mock())
        ui._MAIN = self.window
        self.addCleanup(self.window.deleteLater)

    def list_cameras(self):
        return self.found_cameras[0] if len(self.found_cameras) == 1 else self.found_cameras.pop(0)

    def say(self, text):
        self.status.append(text)

    def picture(self, *names, size=(40, 60)):
        path = self.path(*names)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.assertTrue(imwrite_unicode(path, np.full((*size, 3), 120, np.uint8)))
        return path


class EnhanceTabTest(_Window):
    def test_enhancer_survives_a_visit_to_zero_transparency(self):
        self.window.cb_enhancer.setCurrentText("GFPGAN")
        self.assertTrue(settings.fp_ui["face_enhancer"])
        for value in (0, 100):
            self.window.s_transparency.slider.setValue(value)
        self.assertTrue(settings.fp_ui["face_enhancer"], "the menu says GFPGAN, but it was switched off")
        self.assertEqual(settings.opacity, 1.0)

    def test_picking_an_enhancer_loads_only_that_one(self):
        gfpgan, gpen = (types.SimpleNamespace(NAME=name) for name in
                        ("DLC.FACE-ENHANCER", "DLC.FACE-ENHANCER-GPEN256"))
        self.processors = [gfpgan, gpen]
        self.window.cb_enhancer.setCurrentText("GPEN-256")
        ui._ENHANCER_LOADER.retry.assert_called_once_with(gpen)
        self.assertEqual([key for key, on in settings.fp_ui.items() if on], ["face_enhancer_gpen256"])
        self.window.cb_enhancer.setCurrentText("None")
        self.assertFalse(any(settings.fp_ui.values()))
        ui._ENHANCER_LOADER.retry.assert_called_once()

    def test_forehead_slider(self):
        from modules.face_analyser import masking_needs_landmarks

        settings.mouth_mask = False
        self.assertFalse(masking_needs_landmarks())
        self.window.s_forehead.slider.setValue(75)
        self.assertEqual(settings.forehead_height, 0.25)
        self.assertTrue(masking_needs_landmarks())
        with open(ui.SETTINGS_FILE, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["forehead_height"], 0.25)
        self.window.s_forehead.slider.setValue(0)
        self.assertFalse(masking_needs_landmarks())


class TargetTest(_Window):
    def test_picture_and_video_in_a_folder_with_accents(self):
        target = self.picture("\u00fcrl\u00e4ub \u00e9", "bild.png")
        self.window._set_target(target)
        self.assertEqual(settings.target_path, target)
        self.assertFalse(self.window.target_label.pixmap().isNull())

    def test_unreadable_picture_keeps_the_previous_target(self):
        good, bad = self.picture("good.png"), self.path("bad.png")
        with open(bad, "wb") as f:
            f.write(b"not a picture")
        self.window._set_target(good)
        self.window._set_target(bad)
        self.assertEqual(settings.target_path, good)
        self.assertIn("Could not read that file: bad.png", self.status[-1])

    def test_video_without_a_preview_can_still_be_used(self):
        video = self.path("clip.mkv")
        open(video, "wb").close()
        self.window._set_target(video)
        self.assertEqual(settings.target_path, video)
        self.assertEqual(self.window.target_label.text(), "clip.mkv")

    def test_dropped_file(self):
        target = self.picture("drop.png")
        data = QMimeData()
        data.setUrls([QUrl.fromLocalFile(self.path("notes.txt")), QUrl.fromLocalFile(target)])
        self.window.target_label.dropEvent(QDropEvent(
            QPointF(5, 5), Qt.DropAction.CopyAction, data, Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier))
        self.assertEqual(os.path.normpath(settings.target_path), os.path.normpath(target))

    def test_output_name_gets_an_extension_that_works(self):
        video = self.path("clip.webm")
        open(video, "wb").close()
        open(self.path("taken.mp4"), "wb").close()
        settings.target_path, settings.source_path, settings.live_passthrough = video, "face.png", False
        for picked, saved in (("a.mp4", "a.mp4"), ("b.MOV", "b.MOV"), ("c.webm", "c.mp4"),
                              ("v1.2", "v1.2.mp4"), ("d", "d.mp4"), ("taken", "taken (2).mp4")):
            with self.subTest(picked=picked), mock.patch.object(
                    ui.QFileDialog, "getSaveFileName", return_value=(self.path(picked), "")):
                self.window._on_start()
                self.assertTrue(spin(lambda: self.window._job is None))
                self.assertEqual(settings.output_path, self.path(saved))


class FileJobTest(_Window):
    def setUp(self):
        super().setUp()
        settings.target_path = self.picture("target.png")
        settings.source_path, settings.live_passthrough = "face.png", False
        patcher = mock.patch.object(ui.QFileDialog, "getSaveFileName",
                                    return_value=(self.path("out.png"), ""))
        patcher.start()
        self.addCleanup(patcher.stop)

    def finish(self):
        self.assertTrue(spin(lambda: self.window._job is None), "the job never ended")

    def test_window_stays_usable_and_shows_progress(self):
        go_on, on_thread = threading.Event(), []

        def job():
            on_thread.append(threading.current_thread())
            file_job.report(30, 120)
            go_on.wait(5)
            return True

        self.start_job.side_effect = job
        self.window._on_start()
        self.assertTrue(spin(lambda: self.window._job_bar.value() == 30))
        self.assertEqual(self.window._job_bar.maximum(), 120)
        self.assertFalse(self.window._job_row.isHidden())
        self.assertIsNot(on_thread[0], threading.main_thread())
        self.assertTrue(self.window.btn_start.isHidden())
        self.assertFalse(self.window.btn_select_target.isEnabled(), "the target could change under the job")
        self.assertFalse(self.window.target_label.acceptDrops(), "the target could change under the job")
        settings = (self.window.sw_many_faces, self.window.sw_keep_audio, self.window.s_forehead.slider,
                    self.window.cb_enhancer)
        for control in settings:
            self.assertFalse(control.isEnabled(), "the rest of the file would get other settings")
        self.assertTrue(self.window.sw_smooth_motion.isEnabled(), "only live mode uses this one")
        self.window._on_start()  # another click does nothing
        self.window._on_live()
        self.assertIn("A file is being processed", self.status[-1])
        go_on.set()
        self.finish()
        self.assertEqual(self.start_job.call_count, 1)
        self.assertTrue(self.window._job_row.isHidden())
        self.assertFalse(self.window.btn_start.isHidden())
        self.assertTrue(self.window.target_label.acceptDrops())
        for control in settings:
            self.assertTrue(control.isEnabled())

    def test_cancel(self):
        def job():
            while True:
                file_job.check()
                time.sleep(0.005)

        self.start_job.side_effect = job
        self.window._on_start()
        self.window._job_cancel.click()
        self.finish()
        self.assertEqual(self.status[-1], "Cancelled.")
        self.start_job.side_effect = None
        self.window._on_start()  # the next job isn't cancelled too
        self.finish()
        self.assertFalse(file_job.cancelled())

    def test_error_reaches_the_status_line(self):
        self.start_job.side_effect = RuntimeError("disk full")
        with mock.patch.object(ui.traceback, "print_exc"):
            self.window._on_start()
            self.finish()
        self.assertEqual(self.status[-1], "That didn't work: disk full")
        self.assertFalse(self.window.btn_start.isHidden())

    def test_closing_asks_first(self):
        stopped = threading.Event()

        def job():
            try:
                while True:
                    file_job.check()
                    time.sleep(0.005)
            finally:
                stopped.set()

        self.start_job.side_effect = job
        self.window._on_start()
        with mock.patch.object(ui.QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
            self.assertFalse(self.window.close())
        self.window._destroy_cb.assert_not_called()
        self.assertFalse(stopped.is_set())
        self.window.stop_job()
        self.assertTrue(stopped.is_set())
        self.finish()

    def test_not_while_live(self):
        self.window._live = True
        self.window._on_start()
        self.start_job.assert_not_called()
        self.assertIn("Stop live first", self.status[-1])

    def test_people_are_searched_off_the_window_thread(self):
        settings.map_faces = True
        searched = []

        def search():
            searched.append(threading.current_thread())
            settings.source_target_map = [{"id": 0}]

        with mock.patch.object(ui, "get_unique_faces_from_target_image", search), \
                mock.patch.object(ui, "_open_mapper_dialog") as mapper:
            self.window._on_start()
            self.finish()
            mapper.assert_called_once()
            self.assertIsNot(searched[0], threading.main_thread())
            with mock.patch.object(ui, "get_unique_faces_from_target_image", lambda: None):
                self.window._on_start()
                self.finish()
            mapper.assert_called_once()
        self.assertEqual(self.status[-1], "No faces found in target")

    def test_changing_the_target_closes_its_mapper(self):
        with mock.patch.object(ui, "_MAPPER") as mapper:
            self.window._set_target(self.picture("other.png"))
        mapper.close.assert_called_once()


class CameraListTest(_Window):
    def names(self):
        box = self.window.cb_camera
        return [box.itemText(i) for i in range(box.count())]

    def test_new_camera_can_be_found_without_a_restart(self):
        self.found_cameras = [([], ["No cameras found"])]
        self.window._refresh_cameras()
        self.assertFalse(self.window.btn_live.isEnabled())
        self.found_cameras = [([0], ["Front"])]
        self.window.btn_refresh_cameras.click()
        self.assertEqual(self.names(), ["Front"])
        self.assertTrue(self.window.btn_live.isEnabled())

    def test_choice_is_kept(self):
        self.window.cb_camera.setCurrentIndex(1)
        for names, index in ((["New", "Front", "Desk"], 2), (["Desk", "Desk"], 0), (["Desk", "Desk"], 0)):
            self.found_cameras = [(list(range(len(names))), names)]
            self.window._refresh_cameras()
            self.assertEqual(self.window.cb_camera.currentIndex(), index, names)
        self.window.cb_camera.setCurrentIndex(1)  # the second of two with one name
        self.window._refresh_cameras()
        self.assertEqual(self.window.cb_camera.currentIndex(), 1)

    def test_unplugged_camera_is_not_replaced_by_another(self):
        self.window.cb_camera.setCurrentIndex(1)
        self.found_cameras = [([0], ["Front"])]
        with mock.patch.object(ui, "_open_webcam_preview") as opened:
            self.window._on_live()
        opened.assert_not_called()
        self.assertIn("Desk isn't connected any more", self.status[-1])


class GoLiveTest(_Window):
    class Camera:
        works, frames = True, 10 ** 6
        actual_width, actual_height, actual_fps = 64, 48, 30.0

        def __init__(self, _index):
            if self.works is None:
                raise ValueError("Invalid device index")

        def start(self, *_size):
            return self.works

        def read(self):
            time.sleep(0.01)
            self.frames -= 1
            return self.frames > 0, np.zeros((48, 64, 3), np.uint8)

        def release(self):
            pass

    def go_live(self, **camera):
        loaded = mock.patch.multiple("modules.face_analyser", get_face_analyser=mock.Mock())
        swapper = mock.patch("modules.processors.frame.face_swapper.get_face_swapper")
        with loaded, swapper:
            with mock.patch.object(ui, "VideoCapturer", type("Camera", (self.Camera,), camera)):
                self.window._on_live()
        self.addCleanup(lambda: ui._WEBCAM_PREVIEW and ui._WEBCAM_PREVIEW.stop())

    def test_live_starts_and_stops(self):
        self.go_live()
        self.assertEqual(self.status[-1], "Live")
        self.assertTrue(self.window._live)
        self.window._on_live()
        self.assertEqual(self.status[-1], "Live stopped")
        self.assertFalse(self.window._live)

    def test_camera_that_does_not_work_is_not_live(self):
        for works in (False, None):  # busy in another app, or unplugged
            with self.subTest(works=works):
                self.go_live(works=works)
                self.assertEqual(self.status[-1], "Failed to start camera")
                self.assertFalse(self.window._live)
                self.assertIsNone(ui._WEBCAM_PREVIEW)
                self.assertTrue(self.window.btn_live.isEnabled())

    def test_camera_that_dies_ends_live_and_says_so(self):
        with mock.patch.object(ui, "CAMERA_LOST_S", 0.2):
            self.go_live(frames=5)
            self.assertTrue(self.window._live)
            self.assertTrue(spin(lambda: not self.window._live), "still live without a camera")
        self.assertIn("The camera stopped", self.status[-1])

    def test_error_that_ends_live_is_not_a_frozen_picture(self):
        with mock.patch.object(ui._ProcessingWorker, "run", lambda worker: None):
            self.go_live()
            self.assertTrue(spin(lambda: not self.window._live), "still live with nothing running")
        self.assertIn("because of an error", self.status[-1])

    def test_click_while_starting_does_not_start_twice(self):
        opened = []

        def open_camera(index):
            opened.append(index)
            self.window.start_live(index)
            return True

        with mock.patch.object(ui, "_open_webcam_preview", open_camera):
            self.go_live()
        self.assertEqual(opened, [0])

    def test_random_face_does_not_block_and_reaches_live(self):
        fetched = threading.Event()

        def fetch():
            fetched.wait(5)
            return "random.jpg"

        revision = settings.source_revision
        with mock.patch.object(ui, "_fetch_random_face", fetch):
            self.window.btn_random_face.click()
            self.assertFalse(self.window.btn_random_face.isEnabled())
            fetched.set()
            self.assertTrue(spin(self.window.btn_random_face.isEnabled))
        self.assertEqual((settings.source_path, settings.source_revision), ("random.jpg", revision + 1))
        self.assertFalse(settings.live_passthrough)

        with mock.patch.object(ui, "_fetch_random_face", side_effect=OSError("offline")), \
                mock.patch.object(ui.traceback, "print_exc"):
            self.window.btn_random_face.click()
            self.assertTrue(spin(self.window.btn_random_face.isEnabled))
        self.assertEqual(settings.source_path, "random.jpg")
        self.assertIn("Could not fetch", self.status[-1])


class PreviewTest(_Window):
    def setUp(self):
        super().setUp()
        self.seen = []
        self.processors = [types.SimpleNamespace(
            NAME=ui.SWAPPER, process_frame=lambda _face, frame: self.seen.append(frame.copy()) or frame)]
        settings.source_path, settings.live_passthrough = self.picture("face.png"), False
        for patcher in (mock.patch.object(ui, "get_one_face", lambda _picture: object()),
                        mock.patch.object(ui, "_PREVIEW", ui.PreviewWindow())):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.preview = ui._PREVIEW
        self.addCleanup(self.preview.deleteLater)
        self.addCleanup(self.preview.hide)

    def video(self, *names, frames=8):
        """Frame n is n * 25 bright."""
        os.makedirs(os.path.dirname(self.path(*names)), exist_ok=True)
        plain = self.path("plain.avi")
        writer = cv2.VideoWriter(plain, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
        for number in range(frames):
            writer.write(np.full((48, 64, 3), number * 25, np.uint8))
        writer.release()
        os.replace(plain, self.path(*names))
        return self.path(*names)

    def test_every_frame_of_a_video_can_be_reached(self):
        settings.target_path = self.video("caf\u00e9", "clip.avi")
        self.window._on_toggle_preview()
        for position in range(8):
            self.preview._slider.setValue(position)
        self.assertEqual(self.preview._slider.maximum(), 7)
        self.assertEqual([round(float(frame.mean()) / 25) for frame in self.seen], list(range(8)))

    def test_picture_in_a_folder_with_accents(self):
        settings.target_path = self.picture("caf\u00e9 \u4eba", "bild.png")
        self.window._on_toggle_preview()
        self.assertEqual(len(self.seen), 1)
        self.assertTrue(self.preview.isVisible())
        self.assertTrue(self.preview._slider.isHidden())

    def test_unreadable_files_are_reported(self):
        for name in ("broken.png", "broken.mp4"):
            settings.target_path = self.path(name)
            with open(settings.target_path, "wb") as f:
                f.write(b"nothing")
            self.preview.init_for_target()
            self.preview.refresh_frame()
            self.assertEqual(self.status[-1], "Could not read target frame")

    def test_changed_settings_show_up_once(self):
        settings.target_path = self.picture("target.png")
        self.window._on_toggle_preview()
        for value in (90, 60, 30):
            self.window.s_transparency.slider.setValue(value)
        self.window.sw_poisson.toggle()
        self.assertEqual(len(self.seen), 1)
        self.assertTrue(spin(lambda: len(self.seen) > 1))
        spin(lambda: False, 0.3)
        self.assertEqual(len(self.seen), 2)

    def test_dragging_does_not_nest_refreshes(self):
        settings.target_path = self.video("clip.avi")
        self.preview.init_for_target()
        self.preview.show()
        running, nested = [], []
        real = self.preview._swapped_frame

        def swapped_frame():
            nested.extend(running)
            running.append(self.preview._slider.value())
            try:
                return real()
            finally:
                running.pop()

        def say(text):  # a status update lets the next slider move through
            if text == "Processing..." and self.preview._slider.value() < 5:
                self.preview._slider.setValue(self.preview._slider.value() + 1)

        with mock.patch.object(ui, "update_status", say), \
                mock.patch.object(self.preview, "_swapped_frame", swapped_frame):
            self.preview._slider.setValue(2)
            self.assertTrue(spin(lambda: self.seen and round(float(self.seen[-1].mean()) / 25) == 5))
        self.assertEqual(nested, [])

    def test_missing_enhancer_is_fetched_in_the_background(self):
        enhancer = types.SimpleNamespace(NAME="DLC.FACE-ENHANCER", is_loaded=lambda: False,
                                         MODEL_FILE="not-there.onnx", process_frame=mock.Mock())
        self.processors.append(enhancer)
        settings.target_path = self.picture("target.png")
        self.preview.refresh_frame()
        enhancer.process_frame.assert_not_called()
        ui._ENHANCER_LOADER.ready.assert_called_once_with(enhancer)
        self.assertEqual(len(self.seen), 1)


class MapperTest(_Window):
    def pick(self, dialog, path, face):
        with mock.patch.object(ui.QFileDialog, "getOpenFileName", return_value=(path, "")), \
                mock.patch.object(ui, "get_one_face", lambda _picture: face):
            return ui._pick_face(dialog)

    def test_face_that_reaches_past_the_picture(self):
        dialog = ui.MapperDialog(lambda: None, [{"id": 0}])
        self.addCleanup(dialog.deleteLater)
        face = {"bbox": np.float32([-12, -5, 30, 90])}
        picked = self.pick(dialog, self.picture("face.png"), face)
        self.assertEqual(picked["cv2"].shape, (40, 30, 3))
        self.assertIs(picked["face"], face)
        dialog._map[0]["source"] = picked
        dialog._rebuild()

    def test_unusable_pictures_are_explained(self):
        dialog = ui.LiveMapperDialog(0, [])
        self.addCleanup(dialog.deleteLater)
        broken = self.path("broken.png")
        with open(broken, "wb") as f:
            f.write(b"nothing")
        self.assertIsNone(self.pick(dialog, broken, None))
        self.assertIn("could not be read", dialog._status.text())
        self.assertIsNone(self.pick(dialog, self.picture("wall.png"), None))
        self.assertIn("could not be detected", dialog._status.text())

    def test_thumbnail_keeps_the_shape_of_a_face(self):
        thumb = ui._make_thumb(np.zeros((200, 100, 3), np.uint8))
        self.assertAlmostEqual(thumb.width() / thumb.height(), 0.5, delta=0.02)


if __name__ == "__main__":
    unittest.main()
