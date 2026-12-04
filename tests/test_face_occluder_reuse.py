"""Occlusion masks while a game holds the GPU (face_occluder.start).

With modules.globals.live_gpu_busy on, each face's XSeg and BiSeNet masks
refresh on alternate frames and reuse their previous result in between.
The models are faked: these tests count runs, nothing touches a GPU."""
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import modules.globals  # noqa: E402
from modules.processors.frame import face_occluder as fo  # noqa: E402


def _matrix(x, y, scale=0.5):
    """Affine from frame to the 128 px aligned crop, crop centred at (x, y)."""
    return np.array([[scale, 0.0, 64 - scale * x], [0.0, scale, 64 - scale * y]])


class OccluderReuseTest(unittest.TestCase):
    def setUp(self):
        saved = {k: getattr(modules.globals, k, None) for k in (
            "occlusion_mask", "fit_face_outline", "real_mouth", "live_gpu_busy",
            "execution_providers")}
        self.addCleanup(lambda: [setattr(modules.globals, k, v) for k, v in saved.items()])
        modules.globals.occlusion_mask = True
        modules.globals.fit_face_outline = False
        modules.globals.real_mouth = True
        modules.globals.execution_providers = ["CPUExecutionProvider"]
        fo._forget_tracks()
        self.addCleanup(fo._forget_tracks)

        self.runs = []

        def fake_xseg(session, frame, M, base, holes, outline):
            self.runs.append("xseg")
            return np.full((fo.MASK_SIZE, fo.MASK_SIZE), 0.5, np.float32)

        def fake_parser(session, frame, M, base):
            self.runs.append("parser")
            return np.full((fo.MASK_SIZE, fo.MASK_SIZE), 0.25, np.float32)

        for target, value in (
            ("_session", lambda kind: object()),
            ("_run_xseg", fake_xseg),
            ("_run_parser", fake_parser),
        ):
            patcher = patch.object(fo, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.frame = np.zeros((360, 640, 3), np.uint8)

    def frame_runs(self, M):
        self.runs.clear()
        job = fo.start(self.frame, M, 128)
        mask = job.result()
        return sorted(self.runs), mask

    def test_not_busy_runs_both_every_frame(self):
        modules.globals.live_gpu_busy = False
        for _ in range(4):
            runs, mask = self.frame_runs(_matrix(320, 180))
            self.assertEqual(runs, ["parser", "xseg"])
            self.assertEqual(int(mask[0, 0]), 64)  # min(0.5, 0.25) * 255

    def test_busy_alternates_and_keeps_the_combined_mask(self):
        modules.globals.live_gpu_busy = True
        M = _matrix(320, 180)
        seen = [self.frame_runs(M) for _ in range(5)]
        self.assertEqual([runs for runs, _ in seen],
                         [["parser", "xseg"], ["parser"], ["xseg"], ["parser"], ["xseg"]])
        # The reused half still counts: every frame gets the same combined mask.
        for _, mask in seen:
            self.assertEqual(int(mask[0, 0]), 64)

    def test_a_moving_face_keeps_its_track(self):
        modules.globals.live_gpu_busy = True
        self.frame_runs(_matrix(320, 180))
        runs, _ = self.frame_runs(_matrix(335, 186))  # moved a little
        self.assertEqual(runs, ["parser"])

    def test_two_faces_are_tracked_separately(self):
        modules.globals.live_gpu_busy = True
        left, right = _matrix(150, 180), _matrix(500, 180)
        self.assertEqual(self.frame_runs(left)[0], ["parser", "xseg"])
        self.assertEqual(self.frame_runs(right)[0], ["parser", "xseg"])
        self.assertEqual(self.frame_runs(left)[0], ["parser"])
        self.assertEqual(self.frame_runs(right)[0], ["parser"])

    def test_one_model_runs_every_other_frame(self):
        modules.globals.live_gpu_busy = True
        modules.globals.real_mouth = False
        M = _matrix(320, 180)
        self.assertEqual([self.frame_runs(M)[0] for _ in range(4)],
                         [["xseg"], [], ["xseg"], []])

    def test_old_masks_are_not_reused(self):
        modules.globals.live_gpu_busy = True
        M = _matrix(320, 180)
        clock = [1000.0]
        with patch.object(fo.time, "monotonic", lambda: clock[0]):
            self.frame_runs(M)
            clock[0] += 0.4  # XSeg's turn to be reused, but it's too old
            self.assertEqual(self.frame_runs(M)[0], ["parser", "xseg"])
            clock[0] += 0.1  # BiSeNet's from 0.1 s ago is fine to reuse
            self.assertEqual(self.frame_runs(M)[0], ["xseg"])
            clock[0] += 0.6  # gone longer than the track timeout: a new face
            self.assertEqual(self.frame_runs(M)[0], ["parser", "xseg"])

    def test_leaving_busy_mode_forgets_the_tracks(self):
        modules.globals.live_gpu_busy = True
        M = _matrix(320, 180)
        self.frame_runs(M)
        modules.globals.live_gpu_busy = False
        self.assertEqual(self.frame_runs(M)[0], ["parser", "xseg"])
        modules.globals.live_gpu_busy = True
        self.assertEqual(self.frame_runs(M)[0], ["parser", "xseg"])  # fresh track


if __name__ == "__main__":
    unittest.main()
