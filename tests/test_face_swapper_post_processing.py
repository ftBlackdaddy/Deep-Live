"""face_swapper.apply_post_processing: no full-frame copy when it has
nothing to do, and the same results as before when it does.

The live loop calls it on every frame. Interpolation is on by default with
weight 0, a no-op, which used to copy the whole frame anyway."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import modules.globals  # noqa: E402
from modules.processors.frame import face_swapper as fs  # noqa: E402

_KEYS = ("sharpness", "enable_interpolation", "interpolation_weight")


class PostProcessingTest(unittest.TestCase):
    def setUp(self):
        saved = {k: getattr(modules.globals, k) for k in _KEYS}

        def restore():
            for k, v in saved.items():
                setattr(modules.globals, k, v)
            fs.PREVIOUS_FRAME_RESULT = None

        self.addCleanup(restore)
        fs.PREVIOUS_FRAME_RESULT = None

    def _set(self, sharpness, interpolation, weight):
        modules.globals.sharpness = sharpness
        modules.globals.enable_interpolation = interpolation
        modules.globals.interpolation_weight = weight

    def test_defaults_return_the_same_frame_without_copying(self):
        self._set(0.0, True, 0)  # the shipped defaults
        frame = np.full((8, 8, 3), 7, dtype=np.uint8)
        self.assertIs(fs.apply_post_processing(frame, [np.array([0, 0, 4, 4])]), frame)
        self.assertIsNone(fs.PREVIOUS_FRAME_RESULT)

    def test_sharpness_without_a_swapped_face_changes_nothing(self):
        self._set(0.5, False, 0)
        frame = np.full((8, 8, 3), 7, dtype=np.uint8)
        self.assertIs(fs.apply_post_processing(frame, []), frame)

    def test_interpolation_blends_with_the_previous_frame(self):
        self._set(0.0, True, 0.5)
        fs.apply_post_processing(np.zeros((8, 8, 3), dtype=np.uint8), [])
        out = fs.apply_post_processing(np.full((8, 8, 3), 100, dtype=np.uint8), [])
        self.assertTrue(np.all(out == 50), out[0, 0])

    def test_sharpening_returns_a_new_frame_and_leaves_the_input_alone(self):
        self._set(1.0, False, 0)
        frame = np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)
        original = frame.copy()
        out = fs.apply_post_processing(frame, [np.array([4, 4, 28, 28])])
        self.assertIsNot(out, frame)
        np.testing.assert_array_equal(frame, original)
        self.assertFalse(np.array_equal(out, original), "sharpening had no effect")


if __name__ == "__main__":
    unittest.main()
