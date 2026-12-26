"""Video jobs end to end with real ffmpeg on small generated clips. The face
models are left out: the stand-in processor returns each frame as it is, so
the output must look and last like the input."""

import functools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import modules.globals as settings  # noqa: E402
from modules import core, face_analyser, file_job, utilities  # noqa: E402
from modules.processors.frame import core as frame_core  # noqa: E402

SECONDS = 2


class _PassThrough:
    """A frame processor that changes nothing and notes what it was given."""
    NAME = "TEST"

    def __init__(self, on_frame=None):
        self.bad_swaps = 0
        self.on_frame = on_frame
        self.mapped = []

    def pre_start(self):
        return True

    def process_frame(self, _source, frame, detected_faces=None):
        if self.on_frame is not None:
            self.on_frame(frame, detected_faces)
        return frame

    def process_video(self, _source, paths):
        self.mapped = list(paths)


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def _probe(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-show_entries",
        "stream=codec_type,width,height,nb_read_frames,avg_frame_rate"
        ":stream_side_data=rotation:format=duration",
        "-of", "json", path])
    data = json.loads(out)
    video = next(s for s in data["streams"] if s["codec_type"] == "video")
    width, height = video["width"], video["height"]
    if any(abs(side.get("rotation", 0)) == 90 for side in video.get("side_data_list", [])):
        width, height = height, width  # as players show it
    return types.SimpleNamespace(
        width=width, height=height, frames=int(video["nb_read_frames"]),
        fps=eval(video["avg_frame_rate"]), seconds=float(data["format"]["duration"]),
        audio=any(s["codec_type"] == "audio" for s in data["streams"]))


def _first_frame(path):
    # With ffmpeg, not OpenCV, which ignores what a video says about its colors.
    info = _probe(path)
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, "-frames:v", "1",
                                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-"])
    return np.frombuffer(raw, np.uint8).reshape(info.height, info.width, 3)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg")
class VideoJobTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.mkdtemp(prefix="dlc_test_")
        cls.addClassCleanup(shutil.rmtree, cls.folder, ignore_errors=True)

    def setUp(self):
        self.processor = _PassThrough()
        for patcher in (
            mock.patch.multiple(
                settings, keep_fps=False, keep_audio=True, keep_frames=False, many_faces=False,
                map_faces=False, mapped_fps=None, nsfw_filter=False, headless=True, source_path=None,
                execution_providers=["CPUExecutionProvider"], execution_threads=2,
                video_encoder="libx264", video_quality=18, frame_processors=[]),
            mock.patch.object(core, "get_frame_processors_modules", lambda _n: [self.processor]),
            mock.patch.object(frame_core, "get_frame_processors_modules", lambda _n: [self.processor]),
            mock.patch.object(frame_core, "find_faces", lambda _frame: []),
            mock.patch.object(frame_core, "tqdm", functools.partial(frame_core.tqdm, disable=True)),
            mock.patch("builtins.print"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        file_job.begin()
        self.addCleanup(file_job.end)

    def clip(self, name, *, fps=30, size="320x240", seconds=SECONDS, sound=True, extra=()):
        path = os.path.join(self.folder, name)
        if not os.path.isfile(path):
            inputs = ["-f", "lavfi", "-i", f"testsrc2=size={size}:rate={fps}:duration={seconds}"]
            if sound:
                inputs += ["-f", "lavfi", "-i", f"sine=duration={seconds}"]
            _ffmpeg(*inputs, "-c:v", "libx264", "-pix_fmt", "yuv420p", *extra, path)
        return path

    def run_job(self, target, expect=True):
        settings.target_path = target
        settings.output_path = os.path.splitext(target)[0] + "-out.mp4"
        if os.path.isfile(settings.output_path):
            os.remove(settings.output_path)
        result = []
        worker = threading.Thread(target=lambda: result.append(core.start()), daemon=True)
        worker.start()
        worker.join(60)
        self.assertFalse(worker.is_alive(), "the job is stuck")
        self.assertEqual(result, [expect])
        self.assertFalse(os.path.exists(utilities.get_temp_directory_path(target)), "left temp files")
        return _probe(settings.output_path) if expect else None

    def test_60_fps_clip_keeps_its_speed_at_30_fps(self):
        out = self.run_job(self.clip("fast.mp4", fps=60))
        self.assertAlmostEqual(out.seconds, SECONDS, delta=0.1)
        self.assertAlmostEqual(out.fps, 30, delta=0.1)
        self.assertEqual(out.frames, 30 * SECONDS)
        self.assertTrue(out.audio)

    def test_keep_fps_keeps_the_rate(self):
        settings.keep_fps = True
        out = self.run_job(self.clip("fast.mp4", fps=60))
        self.assertEqual(out.frames, 60 * SECONDS)
        self.assertAlmostEqual(out.seconds, SECONDS, delta=0.1)

    def test_24_fps_film_is_not_sped_up_or_padded(self):
        out = self.run_job(self.clip("film.mp4", fps=24))
        self.assertEqual(out.frames, 24 * SECONDS)
        self.assertAlmostEqual(out.seconds, SECONDS, delta=0.1)

    def test_phone_video_stored_sideways_comes_out_upright(self):
        flat = self.clip("flat.mp4", size="320x180")
        rotated = os.path.join(self.folder, "phone.mp4")
        _ffmpeg("-display_rotation", "90", "-i", flat, "-c", "copy", rotated)
        out = self.run_job(rotated)
        self.assertEqual((out.width, out.height), (180, 320))
        difference = cv2.absdiff(_first_frame(rotated), _first_frame(settings.output_path))
        # Upside down or mirrored it would be over 20, garbled over 100.
        self.assertLess(float(difference.mean()), 4)

    def test_odd_sized_clip(self):
        # x264 needs 4:4:4 for an odd size.
        path = os.path.join(self.folder, "odd.mp4")
        _ffmpeg("-f", "lavfi", "-i", f"testsrc2=size=320x240:rate=30:duration={SECONDS}",
                "-vf", "format=yuv444p,crop=319:239:0:0", "-c:v", "libx264", path)
        source = _probe(path)
        self.assertEqual((source.width, source.height), (319, 239))
        out = self.run_job(path)
        self.assertEqual((out.width, out.height, out.frames), (318, 238, 30 * SECONDS))

    def test_folder_names_ffmpeg_could_misread(self):
        folder = os.path.join(self.folder, "100% d'\u00e9t\u00e9 %d [1] #2 \u540d\u524d")
        os.makedirs(folder)
        clip = shutil.copy(self.clip("fast.mp4", fps=60), os.path.join(folder, "50% off.mp4"))
        for through_disk in (False, True):
            with self.subTest(through_disk=through_disk):
                settings.map_faces = through_disk
                self.assertEqual(self.run_job(clip).frames, 30 * SECONDS)

    def test_frames_that_could_not_all_be_extracted(self):
        # A full disk, for example. It used to make a video of what was there.
        def break_off(target, fps):
            utilities.extract_frames(target, fps)
            return False

        settings.map_faces = True
        with mock.patch.object(core, "extract_frames", break_off), \
                mock.patch.object(core, "update_status") as status:
            self.run_job(self.clip("fast.mp4", fps=60), expect=False)
        self.assertIn("Could not extract", status.call_args.args[0])
        settings.target_path = self.clip("fast.mp4", fps=60)
        with mock.patch.object(face_analyser, "extract_frames", break_off), \
                self.assertRaisesRegex(RuntimeError, "could not extract"):
            face_analyser.get_unique_faces_from_target_video()
        self.assertFalse(os.path.exists(utilities.get_temp_directory_path(settings.target_path)))

    def test_kept_frames_of_an_earlier_run_stay_out_of_the_next_one(self):
        clip = shutil.copy(self.clip("fast.mp4", fps=60), os.path.join(self.folder, "again.mp4"))
        settings.map_faces = settings.keep_frames = settings.keep_fps = True
        self.addCleanup(shutil.rmtree, utilities.get_temp_directory_path(clip), ignore_errors=True)
        settings.target_path, settings.output_path = clip, os.path.join(self.folder, "again-out.mp4")
        self.assertTrue(core.start())
        self.assertEqual(_probe(settings.output_path).frames, 60 * SECONDS)
        settings.keep_fps = False
        self.assertTrue(core.start())
        self.assertEqual(_probe(settings.output_path).frames, 30 * SECONDS)
        self.assertEqual(len(utilities.get_temp_frame_paths(clip)), 30 * SECONDS)

    def test_clip_without_sound(self):
        self.assertFalse(self.run_job(self.clip("silent.mp4", sound=False)).audio)

    def test_video_that_starts_after_its_sound_stays_in_sync(self):
        clip = self.clip("fast.mp4", fps=60)
        late = os.path.join(self.folder, "late.mp4")
        _ffmpeg("-i", clip, "-itsoffset", "0.5", "-i", clip, "-map", "0:a", "-map", "1:v",
                "-c", "copy", late)
        self.assertAlmostEqual(self.run_job(late).frames, 30 * (SECONDS + 0.5), delta=1)

    def test_damaged_clip_does_not_hang(self):
        clip = self.clip("long.mp4", seconds=12, extra=("-g", "1", "-qp", "10"))
        with open(clip, "rb") as handle:
            data = bytearray(handle.read())
        noise = np.random.default_rng(1)
        start = data.index(b"mdat") + 5000
        for offset in range(start, len(data) - 60000, 97):
            data[offset] = int(noise.integers(0, 256))
        damaged = os.path.join(self.folder, "damaged.mp4")
        with open(damaged, "wb") as handle:
            handle.write(data)
        errors = subprocess.run(["ffmpeg", "-v", "error", "-i", damaged, "-f", "null", "-"],
                                capture_output=True).stderr
        self.assertGreater(len(errors), 70000, "not damaged enough to fill a pipe")
        self.run_job(damaged)

    def test_each_frame_gets_its_own_faces(self):
        seen = []
        self.processor.on_frame = lambda frame, faces: seen.append((faces, float(frame.mean())))
        with mock.patch.object(frame_core, "find_faces", lambda frame: float(frame.mean())):
            self.run_job(self.clip("fast.mp4", fps=60))
        self.assertEqual(len(seen), 30 * SECONDS)
        self.assertGreater(len({own for _found, own in seen}), 10, "the clip doesn't move")
        for found, own in seen:
            self.assertEqual(found, own)

    def test_cancel_leaves_nothing_behind(self):
        progress = []

        def on_progress(done, total):
            progress.append((done, total))
            if done == 5:
                file_job.cancel()

        file_job.begin(on_progress)
        self.run_job(self.clip("fast.mp4", fps=60), expect=False)
        self.assertEqual(progress[-1], (5, 30 * SECONDS))
        self.assertFalse(os.path.exists(settings.output_path))

    def test_failed_swaps_are_reported(self):
        def fail(_frame, _faces):
            self.processor.bad_swaps += 1

        self.processor.on_frame = fail
        with mock.patch.object(core, "update_status") as status:
            self.run_job(self.clip("fast.mp4", fps=60))
        self.assertIn(f"{30 * SECONDS} face swaps failed", status.call_args.args[0])

    def test_output_may_not_replace_the_original(self):
        clip = self.clip("fast.mp4", fps=60)
        before = os.path.getsize(clip)
        settings.target_path = settings.output_path = clip
        self.assertFalse(core.start())
        self.assertEqual(os.path.getsize(clip), before)

    def test_mapped_faces_use_the_frames_they_were_found_in(self):
        # Switching "Keep original FPS" between mapping and starting must not
        # change which picture a frame number means.
        settings.map_faces = True
        settings.mapped_fps = 30.0
        settings.keep_fps = True
        out = self.run_job(self.clip("fast.mp4", fps=60))
        self.assertEqual(len(self.processor.mapped), 30 * SECONDS)
        self.assertEqual(out.frames, 30 * SECONDS)
        self.assertAlmostEqual(out.seconds, SECONDS, delta=0.1)


class DetectFpsTest(unittest.TestCase):
    def _fps(self, text):
        with mock.patch.object(utilities.subprocess, "check_output", return_value=text):
            return utilities.detect_fps("clip.mkv")

    def test_absurd_nominal_rate_of_a_screen_recording(self):
        self.assertAlmostEqual(self._fps("1000/1\n2997/100\n"), 29.97)

    def test_nominal_rate_is_kept_when_plausible(self):
        self.assertEqual(self._fps("60/1\n25/1\n"), 60)
        self.assertEqual(self._fps("240/1\n240/1\n"), 240)

    def test_unknown_rates(self):
        self.assertEqual(self._fps("0/0\n25/1\n"), 25)
        self.assertEqual(self._fps("0/0\n0/0\n"), 30)


if __name__ == "__main__":
    unittest.main()
