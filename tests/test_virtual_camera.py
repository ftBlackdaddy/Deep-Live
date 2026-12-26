"""BGR -> NV12 conversion for the virtual camera, in every color mode.

A washed-out virtual camera comes from sending one YUV range while the app
reads another, so the exact levels matter: limited range puts black at 16 and
white at 235, full range at 0 and 255."""
import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from modules import virtual_camera  # noqa: E402
from modules.virtual_camera import (  # noqa: E402
    COLOR_MODE_VALUES, DEFAULT_COLOR_MODE, GIVE_UP_AFTER, VirtualCameraOutput, bgr_to_nv12, color_matrix,
)


def _solid(bgr, h=8, w=8):
    return np.full((h, w, 3), bgr, dtype=np.uint8)


def _levels(nv12, h):
    y = nv12[:h]
    uv = nv12[h:].reshape(h // 2, -1, 2)
    return int(y[0, 0]), int(uv[0, 0, 0]), int(uv[0, 0, 1])


class Nv12LayoutTest(unittest.TestCase):
    def test_shape_and_odd_sizes(self):
        self.assertEqual(bgr_to_nv12(_solid((1, 2, 3), 480, 640)).shape, (720, 640))
        self.assertEqual(bgr_to_nv12(_solid((1, 2, 3), 101, 203)).shape, (150, 202))


class LevelsTest(unittest.TestCase):
    def test_black_and_white_levels_per_range(self):
        for mode in COLOR_MODE_VALUES:
            full = mode.endswith("_full")
            self.assertEqual(_levels(bgr_to_nv12(_solid((0, 0, 0)), mode), 8),
                             (0 if full else 16, 128, 128), mode)
            self.assertEqual(_levels(bgr_to_nv12(_solid((255, 255, 255)), mode), 8),
                             (255 if full else 235, 128, 128), mode)

    def test_default_matches_opencv_rec601_limited(self):
        for bgr in ((0, 0, 255), (0, 255, 0), (255, 0, 0), (130, 160, 220), (40, 90, 10)):
            ours = bgr_to_nv12(_solid(bgr, 8, 8), DEFAULT_COLOR_MODE)
            i420 = cv2.cvtColor(_solid(bgr, 8, 8), cv2.COLOR_BGR2YUV_I420)
            y, u, v = ours[0, 0], ours[8:].reshape(4, 4, 2)[0, 0, 0], ours[8:].reshape(4, 4, 2)[0, 0, 1]
            # OpenCV rounds in fixed point, we in float: allow one level.
            for got, want in zip((y, u, v), (i420[0, 0], i420[8, 0], i420[10, 0])):
                self.assertLessEqual(abs(int(got) - int(want)), 1, bgr)

    def test_rec709_differs_from_rec601_on_color(self):
        red = _solid((0, 0, 255))
        self.assertNotEqual(_levels(bgr_to_nv12(red, "rec601_limited"), 8),
                            _levels(bgr_to_nv12(red, "rec709_limited"), 8))


class RoundTripTest(unittest.TestCase):
    def test_every_mode_decodes_back_to_the_picture(self):
        rng = np.random.default_rng(3)
        img = cv2.GaussianBlur(rng.integers(0, 256, (120, 160, 3), dtype=np.uint8), (0, 0), 3)
        h, w = img.shape[:2]
        for mode in COLOR_MODE_VALUES:
            nv = bgr_to_nv12(img, mode)
            uv = cv2.resize(nv[h:].reshape(h // 2, w // 2, 2), (w, h), interpolation=cv2.INTER_LINEAR)
            inverse = np.linalg.inv(np.vstack([color_matrix(mode), [0, 0, 0, 1]]))[:3]
            back = cv2.transform(np.dstack([nv[:h], uv]).astype(np.float32), inverse)
            self.assertLess(float(np.abs(back - img).mean()), 1.5, mode)


class FailureTest(unittest.TestCase):
    def setUp(self):
        self.camera = mock.Mock()
        self.library = types.SimpleNamespace(
            Camera=mock.Mock(return_value=self.camera), PixelFormat=types.SimpleNamespace(NV12="NV12"))
        for patcher in (mock.patch.object(virtual_camera, "pyvirtualcam", self.library),
                        mock.patch("builtins.print")):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.told = []
        self.output = VirtualCameraOutput(30, self.told.append)

    def send(self, times):
        for _ in range(times):
            self.output.send(_solid((1, 2, 3)))

    def test_a_few_failed_frames_do_not_end_it(self):
        self.camera.send.side_effect = [MemoryError("no room")] * (GIVE_UP_AFTER - 1) + [None] \
            + [MemoryError("no room")] * (GIVE_UP_AFTER - 1) + [None]
        self.send(2 * GIVE_UP_AFTER)
        self.assertEqual(self.camera.send.call_count, 2 * GIVE_UP_AFTER)
        self.camera.close.assert_not_called()
        self.assertEqual(self.told, [])

    def test_a_camera_that_is_gone_is_reported_once(self):
        self.camera.send.side_effect = RuntimeError("gone")
        self.send(2 * GIVE_UP_AFTER)
        self.assertEqual(self.camera.send.call_count, GIVE_UP_AFTER)
        self.camera.close.assert_called_once()
        self.assertEqual(self.told, ["OBS Virtual Camera stopped: gone"])

    def test_without_obs_the_user_is_told_once(self):
        self.library.Camera.side_effect = RuntimeError("'obs' backend: not installed")
        self.send(3)
        self.library.Camera.assert_called_once()
        self.assertEqual(len(self.told), 1)
        self.assertIn("Is OBS Studio installed", self.told[0])


if __name__ == "__main__":
    unittest.main()
