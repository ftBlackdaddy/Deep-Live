"""What live mode does when something goes wrong, and "Smooth motion".

The real worker with a stand-in detector and stand-in models: a frame is
gray, and a swapped face is a bright patch on it."""

import os
import queue
import sys
import threading
import time
import types
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import modules.globals as settings  # noqa: E402
from modules import ui  # noqa: E402
from modules.processors.frame import face_swapper as swapper  # noqa: E402

_APP = None
GRAY = 90
KPS = np.float32([[130, 110], [190, 110], [160, 140], [135, 170], [185, 170]])


def setUpModule():
    global _APP
    _APP = QApplication.instance() or QApplication([])


def camera_frame():
    return np.full((320, 320, 3), GRAY, np.uint8)


def face_at(dx=0, dy=0, scale=1.0, turn=0):
    cos, sin = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    turned = (KPS - KPS.mean(axis=0)) @ np.float32([[cos, sin], [-sin, cos]])
    kps = turned * scale + KPS.mean(axis=0) + np.float32([dx, dy])
    return types.SimpleNamespace(kps=kps, bbox=np.float32([100 + dx, 70 + dy, 220 + dx, 210 + dy]))


def source_face():
    return types.SimpleNamespace(normed_embedding=np.full(512, 512 ** -0.5, np.float32))


class FakeModel:
    """Swap model: a face of one brightness, or an error."""
    input_size, input_std, input_mean = (128, 128), 255.0, 0.0
    emap = np.eye(512, dtype=np.float32)
    input_names, output_names = ["target", "source"], ["output"]

    def __init__(self, value=1.0):
        self.value = value
        self.runs = 0
        self.gate = threading.Event()
        self.gate.set()
        self.session = self

    def run(self, _names, _feeds):
        self.runs += 1
        value = self.value
        self.gate.wait(5)
        if isinstance(value, Exception):
            raise value
        return [np.full((1, 3, 128, 128), value, np.float32)]


class _SwapTest(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.status = []
        for patcher in (
            mock.patch.multiple(
                settings, execution_providers=["CPUExecutionProvider"], virtual_camera=False,
                live_passthrough=False, live_mirror=False, color_correction=False, many_faces=False,
                map_faces=False, no_swap_fallback="black", priority_boost=False, opacity=1.0,
                mouth_mask=False, forehead_height=1.0, poisson_blend=False, sharpness=0.0,
                occlusion_mask=False, real_mouth=False, fit_face_outline=False,
                live_async_swap=False, source_path="face.jpg", source_revision=0,
                fp_ui={"face_enhancer": False, "face_enhancer_gpen256": False,
                       "face_enhancer_gpen512": False}),
            mock.patch.object(swapper, "get_face_swapper", lambda: self.model),
            mock.patch.object(swapper, "_logged_failures", set()),
            mock.patch.object(ui, "imread_unicode", lambda _path: camera_frame()),
            mock.patch.object(ui, "get_one_face", lambda *_: source_face()),
            mock.patch.object(ui, "update_status", self.status.append),
            mock.patch("builtins.print"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)


class LiveWorkerTest(_SwapTest):
    def setUp(self):
        super().setUp()
        self.face = face_at()
        for name, find in (("detect_one_face_fast", lambda *_: self.face),
                           ("detect_many_faces_fast", lambda *_: [self.face] if self.face else None)):
            patcher = mock.patch.object(ui, name, find)
            patcher.start()
            self.addCleanup(patcher.stop)

    def worker(self, *processors):
        worker = ui._ProcessingWorker(queue.Queue(2), queue.Queue(2), threading.Event(), 10.0)
        worker._processors = list(processors)
        self.addCleanup(lambda: worker._smooth and worker._smooth.close())
        return worker

    def live(self, *processors, frames=3, **frame_settings):
        """Run the worker's thread; returns its last output."""
        with mock.patch.object(ui, "get_frame_processors_modules", lambda *_: list(processors)):
            worker = self.worker()
            worker.start()
            try:
                for _ in range(frames):
                    worker._cq.put(camera_frame())
                    out = worker._pq.get(timeout=5)
            finally:
                worker._stop.set()
                self.assertTrue(worker.wait(5000))
        return out

    # ── failed swaps ─────────────────────────────────────────────────────

    def test_any_failed_swap_shows_the_fallback(self):
        for failure in (RuntimeError("CUDA out of memory"), np.nan):
            with self.subTest(failure=failure):
                self.model.value = failure
                self.assertEqual(self.live(swapper).max(), 0, "the real picture was shown")

    def test_good_swap_is_shown(self):
        out = self.live(swapper)
        self.assertGreater(out[140, 160, 0], 240)
        self.assertEqual(out[0, 0, 0], GRAY)

    def test_missing_model_shows_the_fallback(self):
        self.model = None
        self.assertEqual(self.live(swapper).max(), 0)

    def test_unexpected_error_does_not_end_live(self):
        broken = types.SimpleNamespace(NAME=ui.SWAPPER, swap_face=mock.Mock(side_effect=ValueError("boom")))
        with mock.patch.object(ui.traceback, "print_exc"):
            out = self.live(broken, frames=4)
        self.assertEqual(out.max(), 0, "the real picture was shown")
        self.assertEqual(broken.swap_face.call_count, 4)
        self.assertEqual(self.status, ["Live mode problem: boom"], "say it once")

    def test_running_out_of_memory_does_not_end_live(self):
        # Two frames can't even get the "Show instead" picture.
        make_picture, tried = ui.NoSwapGuard.apply, []

        def apply(*args):
            tried.append(args)
            if len(tried) < 3:
                raise MemoryError("no room")
            return make_picture(*args)

        out = None
        with mock.patch.object(ui.NoSwapGuard, "apply", apply), \
                mock.patch.object(ui.traceback, "print_exc"), \
                mock.patch.object(ui, "get_frame_processors_modules", lambda *_: [swapper]):
            worker = self.worker()
            worker.start()
            try:
                while out is None and worker.isRunning():
                    ui._put_newest(worker._cq, camera_frame())
                    try:
                        out = worker._pq.get(timeout=0.2)
                    except queue.Empty:
                        pass
            finally:
                worker._stop.set()
                self.assertTrue(worker.wait(5000))
        self.assertIsNotNone(out, "live ended")
        self.assertGreater(out[140, 160, 0], 240)
        self.assertEqual(self.status, ["Live mode problem: no room"])

    def test_failed_swap_in_mapped_mode_shows_the_fallback(self):
        def process_frame_v2(frame, live):
            self.assertTrue(live)
            mapped.bad_swaps += 1
            return frame + 1

        mapped = types.SimpleNamespace(NAME=ui.SWAPPER, bad_swaps=0, process_frame_v2=process_frame_v2)
        with mock.patch.multiple(settings, map_faces=True, target_path="movie.mp4"):
            self.assertEqual(self.live(mapped).max(), 0)
            self.assertEqual(settings.target_path, "movie.mp4", "the File tab's choice was lost")

    # ── enhancers ────────────────────────────────────────────────────────

    def enhancer(self, **changes):
        settings.fp_ui["face_enhancer"] = True
        fields = dict(NAME="DLC.FACE-ENHANCER", is_loaded=lambda: True, reset_live_cache=mock.Mock(),
                      process_live_frame=mock.Mock(side_effect=lambda frame, _faces: frame))
        return types.SimpleNamespace(**{**fields, **changes})

    def test_broken_enhancer_leaves_the_swapped_picture(self):
        enhancer = self.enhancer(process_live_frame=mock.Mock(side_effect=RuntimeError("no memory")))
        out = self.live(swapper, enhancer)
        self.assertGreater(out[140, 160, 0], 240)
        self.assertEqual(self.status, ["The face enhancer failed: no memory"])

    def test_no_face_means_nothing_to_enhance(self):
        enhancer = self.enhancer()
        self.face = None
        self.live(swapper, enhancer)
        enhancer.process_live_frame.assert_not_called()
        enhancer.reset_live_cache.assert_called()

    def test_failed_swap_is_not_enhanced(self):
        enhancer = self.enhancer()
        self.model.value = np.nan
        self.live(swapper, enhancer)
        enhancer.process_live_frame.assert_not_called()

    def test_live_goes_on_while_the_enhancer_loads(self):
        loading = threading.Event()
        state = types.SimpleNamespace(loaded=False)

        def get_enhancer():
            loading.wait(5)
            state.loaded = True

        enhancer = self.enhancer(is_loaded=lambda: state.loaded, get_enhancer=get_enhancer, MODEL_FILE="x.onnx")
        with mock.patch.object(ui, "_ENHANCER_LOADER", ui._EnhancerLoader()) as loader, \
                mock.patch("modules.model_downloader.ensure_model") as download:
            worker = self.worker(swapper, enhancer)
            for _ in range(3):
                self.assertTrue(worker._swap_frame(camera_frame())[1])
            enhancer.process_live_frame.assert_not_called()
            loading.set()
            loader._threads[enhancer.NAME].join(5)
            worker._swap_frame(camera_frame())
            enhancer.process_live_frame.assert_called_once()
            download.assert_called_once()

    def test_enhancer_that_cannot_load_is_tried_once_until_picked_again(self):
        load = mock.Mock(side_effect=FileNotFoundError("no internet"))
        enhancer = self.enhancer(is_loaded=lambda: False, get_enhancer=load, MODEL_FILE="x.onnx")
        loader = ui._EnhancerLoader()
        with mock.patch("modules.model_downloader.ensure_model"):
            for _ in range(3):
                self.assertFalse(loader.ready(enhancer))
                loader._threads[enhancer.NAME].join(5)
            self.assertEqual(load.call_count, 1)
            self.assertIn("The face enhancer can't be used: no internet", self.status)
            loader.retry(enhancer)
            loader._threads[enhancer.NAME].join(5)
            self.assertEqual(load.call_count, 2)

    # ── source face ──────────────────────────────────────────────────────

    def test_new_picture_at_the_same_path_is_loaded(self):
        # A second random face replaces the first one's file.
        worker = self.worker(swapper)
        worker._swap_frame(camera_frame())
        first = worker._source_face
        worker._swap_frame(camera_frame())
        self.assertIs(worker._source_face, first)
        settings.source_revision += 1
        worker._swap_frame(camera_frame())
        self.assertIsNot(worker._source_face, first)

    def test_unusable_source_is_reported_once_and_never_swapped(self):
        with mock.patch.object(ui, "get_one_face", lambda *_: None):
            self.assertEqual(self.live(swapper).max(), 0)
        self.assertEqual(self.status, ["No face found in that image: face.jpg"])
        self.assertEqual(self.model.runs, 0)

    def test_swapped_red_and_blue_can_be_put_right(self):
        frame = camera_frame()
        frame[..., 0] = 10
        with mock.patch.multiple(settings, live_passthrough=True, color_correction=True), \
                mock.patch(f"{__name__}.camera_frame", lambda: frame.copy()):
            np.testing.assert_array_equal(self.live()[0, 0], [GRAY, GRAY, 10])

    # ── smooth motion ────────────────────────────────────────────────────

    def test_smooth_motion_also_with_every_face_on(self):
        settings.live_async_swap = settings.many_faces = True
        worker = self.worker(swapper)
        self.assertTrue(worker._swap_frame(camera_frame())[1])
        self.assertIsNotNone(worker._smooth)

    def test_smooth_motion_follows_the_face_between_detections(self):
        # It places an earlier swap, so an old position would show.
        for smooth, expected in ((True, [0, 10, 20, 30]), (False, [0, 0, 0, 0])):
            settings.live_async_swap = smooth
            worker = self.worker(swapper)
            worker._det_interval, worker._det_count = 5, 4
            places = []
            with mock.patch.object(ui, "detect_one_face_fast", side_effect=[face_at(0), face_at(30)]), \
                    mock.patch.object(ui, "follow_face", side_effect=[face_at(10), face_at(20), None]) as follow:
                for _ in range(4):
                    self.assertTrue(worker._swap_frame(camera_frame())[1])
                    places.append(int(worker._faces[0].bbox[0]) - 100)
            self.assertEqual(places, expected, "the last one can't be followed, so it's detected")
            self.assertEqual(follow.call_count, 3 if smooth else 0)

    def test_smooth_motion_forgets_a_face_that_left(self):
        settings.live_async_swap = True
        worker = self.worker(swapper)
        worker._swap_frame(camera_frame())
        self.assertIsNotNone(worker._smooth._result)
        self.face = None
        worker._det_count = worker._det_interval - 1
        self.assertFalse(worker._swap_frame(camera_frame())[1])
        self.assertIsNone(worker._smooth._result)

    def test_smooth_motion_never_shows_a_failed_swap(self):
        settings.live_async_swap = True
        self.live(swapper)
        self.model.value = np.nan
        self.assertEqual(self.live(swapper, frames=6).max(), 0)


class SmoothMotionTest(_SwapTest):
    def setUp(self):
        super().setUp()
        self.smooth = swapper.AsyncLiveSwapper()
        self.addCleanup(self.smooth.close)
        self.addCleanup(lambda: self.model.gate.set())
        self.source = source_face()

    def swap(self, face=None, source=None):
        out = self.smooth.swap(source or self.source, face or face_at(), camera_frame())
        return out

    def brightest(self, out):
        """Where the swapped face is, and how bright."""
        rows, columns = np.nonzero(out[..., 0] > GRAY + 20)
        return columns.mean(), rows.mean(), int(out[..., 0].max())


    def test_first_frame_is_already_swapped(self):
        self.assertGreater(self.brightest(self.swap())[2], 240)

    def test_later_frames_do_not_wait_and_follow_the_face(self):
        self.model.value = 0.8
        x, y, level = self.brightest(self.swap())
        self.assertAlmostEqual(level, 204, delta=2)
        self.model.value = 1.0
        self.model.gate.clear()  # the model is stuck behind a game
        started = time.perf_counter()
        for step in range(1, 6):
            moved_x, moved_y, level = self.brightest(self.swap(face_at(dx=4 * step)))
        self.assertLess(time.perf_counter() - started, 2)
        self.assertAlmostEqual(moved_x - x, 20, delta=1.5)
        self.assertAlmostEqual(moved_y, y, delta=1.5)
        self.assertAlmostEqual(level, 204, delta=2, msg="the last finished swap")
        self.assertLessEqual(self.model.runs, 2, "crops queued up")

        self.model.gate.set()
        deadline = time.time() + 5
        while level < 250 and time.time() < deadline:
            time.sleep(0.01)
            level = self.brightest(self.swap())[2]
        self.assertGreaterEqual(level, 250, "the new swap never arrived")

    def test_another_source_or_person_gets_its_own_swap_at_once(self):
        self.model.value = 0.7
        self.swap()
        for change in ({"source": source_face()}, {"face": face_at(dx=-90, dy=90)},
                       {"face": face_at(dx=-90, dy=90, scale=1.8)}):
            with self.subTest(change=list(change)):
                self.model.value += 0.1
                level = self.brightest(self.swap(**change))[2]
                self.assertAlmostEqual(level, 255 * self.model.value, delta=2)

    def test_misled_detection_gets_a_fresh_swap(self):
        # A hand over one eye turns the key points for a moment. An earlier
        # swap placed on them would be twisted.
        for turn, level in ((3, 0.7), (12, 0.9)):
            with self.subTest(turn=turn):
                self.model.value = 0.7
                self.smooth.clear()
                self.swap()
                self.model.value = 0.9
                self.assertAlmostEqual(self.brightest(self.swap(face_at(turn=turn)))[2], 255 * level, delta=2)

    def test_failed_swap_is_counted_and_leaves_the_frame(self):
        self.model.value = RuntimeError("CUDA out of memory")
        before = swapper.bad_swaps
        np.testing.assert_array_equal(self.swap(), camera_frame())
        self.assertEqual(swapper.bad_swaps, before + 1)

    def test_failure_in_the_background_is_not_covered_up(self):
        self.swap()
        self.model.value = np.nan
        before = swapper.bad_swaps
        deadline = time.time() + 5
        while swapper.bad_swaps == before and time.time() < deadline:
            self.swap()
            time.sleep(0.005)
        self.assertGreater(swapper.bad_swaps, before)

    def test_close_waits_for_the_model(self):
        self.swap()
        self.model.gate.clear()
        self.swap()
        while self.model.runs < 2:
            time.sleep(0.005)
        threading.Timer(0.1, self.model.gate.set).start()
        self.smooth.close()
        self.assertFalse(self.smooth._thread.is_alive())


class CameraTest(unittest.TestCase):
    class Camera:
        """Gives a frame, misses ``gap`` of them, gives one more, then dies."""
        actual_width, actual_height, actual_fps = 16, 16, 30.0

        def __init__(self, reads):
            self.reads = iter(reads)

        def read(self):
            time.sleep(0.005)
            read = next(self.reads, False)
            if isinstance(read, Exception):
                raise read
            return bool(read), np.zeros((4, 4, 3), np.uint8) if read else None

    def run_camera(self, reads, seconds):
        frames, stop = queue.Queue(100), threading.Event()
        worker = ui._CaptureWorker(self.Camera(reads), frames, stop)
        with mock.patch.object(ui, "CAMERA_LOST_S", 0.3), mock.patch("builtins.print"):
            worker.start()
            ended = worker.wait(int(seconds * 1000))
            stop.set()
            worker.wait(2000)
        return frames.qsize(), ended, worker.camera_lost

    def test_missed_frames_do_not_end_live(self):
        frames, ended, _lost = self.run_camera([1, 0, 0, RuntimeError("usb"), 0, 1] + [1] * 1000, 0.5)
        self.assertFalse(ended)
        self.assertGreater(frames, 5)

    def test_a_dead_camera_ends_live(self):
        frames, ended, lost = self.run_camera([1, 1], 3)
        self.assertEqual((frames, ended, lost), (2, True, True))


if __name__ == "__main__":
    unittest.main()
