"""Which faces are worked on, and where: telling the people in a video apart,
cutting faces out, the face enhancers and the forehead mask. No models."""

import os
import sys
import types
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import modules.globals as settings  # noqa: E402
from modules import face_analyser  # noqa: E402
from modules.cluster_analysis import find_cluster_centroids, find_closest_centroid  # noqa: E402
from modules.processors.frame import _onnx_enhancer as onnx_enhancer  # noqa: E402
from modules.processors.frame import face_enhancer as gfpgan  # noqa: E402
from modules.processors.frame import face_enhancer_gpen256 as gpen  # noqa: E402
from modules.processors.frame import face_swapper as swapper  # noqa: E402

KPS = np.float32([[80, 90], [120, 90], [100, 112], [84, 132], [116, 132]])


def face_at(x=0.0, y=0.0, scale=1.0, **fields):
    kps = (KPS - 100) * scale + 100 + np.float32([x, y])
    return types.SimpleNamespace(
        kps=kps, bbox=np.float32([60 + x, 50 + y, 140 + x, 160 + y]), **fields)


class PeopleTest(unittest.TestCase):
    """Embeddings as the recognition model makes them: two pictures of one
    person are 0.75 alike, two people about 0."""

    def setUp(self):
        self.random = np.random.default_rng(5)
        self.someone = np.linalg.qr(self.random.normal(size=(512, 12)))[0].T

    def pictures(self, person, count, alike=0.75):
        noise = self.random.normal(size=(count, 512))
        noise /= np.linalg.norm(noise, axis=1, keepdims=True)
        faces = self.someone[person] * alike ** 0.5 + noise * (1 - alike) ** 0.5
        return list(faces / np.linalg.norm(faces, axis=1, keepdims=True))

    def people(self, faces):
        return [int(np.argmax(self.someone @ center)) for center in find_cluster_centroids(faces)]

    def test_everyone_in_a_group_photo(self):
        self.assertEqual(self.people([self.pictures(p, 1)[0] for p in range(6)]), list(range(6)))

    def test_one_person_stays_one(self):
        self.assertEqual(self.people(self.pictures(3, 400)), [3])

    def test_side_character_is_found_and_the_lead_comes_first(self):
        faces = self.pictures(4, 6) + self.pictures(1, 900) + self.pictures(2, 80)
        self.random.shuffle(faces)
        self.assertEqual(self.people(faces), [1, 2, 4])

    def test_a_blurred_face_is_not_a_person(self):
        self.assertEqual(self.people(self.pictures(0, 300) + self.pictures(7, 2)), [0])

    def test_two_poses_of_one_person_are_joined(self):
        front, side = self.someone[0], self.someone[1]
        halfway = (front + side) / 2 ** 0.5
        self.assertEqual(len(find_cluster_centroids([front] * 20 + [side] * 20 + [halfway] * 40)), 1)

    def test_every_picture_goes_to_its_person(self):
        faces = self.pictures(0, 50) + self.pictures(1, 50)
        centers = find_cluster_centroids(faces)
        found = [int(find_closest_centroid(centers, face)[0]) for face in faces]
        self.assertEqual(found, [0] * 50 + [1] * 50)

    def test_nobody(self):
        with self.assertRaises(ValueError):
            find_cluster_centroids([])


class CropTest(unittest.TestCase):
    frame = np.arange(100 * 80 * 3, dtype=np.uint32).reshape(100, 80, 3)

    def test_box_past_the_edge_is_cut_at_the_edge(self):
        picture = face_analyser.crop_face(self.frame, {"bbox": np.float32([-9.5, -3, 20, 300])})
        np.testing.assert_array_equal(picture, self.frame[:, :20])

    def test_nothing_to_cut(self):
        for frame, face in ((None, {"bbox": [0, 0, 5, 5]}), (self.frame, None),
                            (self.frame, {"bbox": [90, 5, 99, 20]}), (self.frame, {"bbox": [5, 5, 5, 20]})):
            self.assertIsNone(face_analyser.crop_face(frame, face))

    def test_unreadable_target_picture_has_no_faces(self):
        with mock.patch.multiple(settings, target_path="gone.png", source_target_map=[1]):
            face_analyser.get_unique_faces_from_target_image()
            self.assertEqual(settings.source_target_map, [])


class FollowTest(unittest.TestCase):
    """A textured picture that shifts, turns and grows under a face."""

    def setUp(self):
        noise = np.random.default_rng(1).integers(0, 256, (90, 160, 3), dtype=np.uint8)
        self.frame = cv2.resize(noise, (1280, 720), interpolation=cv2.INTER_CUBIC)
        self.face = types.SimpleNamespace(
            bbox=np.float32([500, 200, 800, 600]), det_score=0.9,
            kps=np.float32([[580, 330], [720, 330], [650, 410], [590, 490], [710, 490]]),
            landmark_2d_106=np.float32([[600, 300], [700, 500]]))
        self.motion = cv2.getRotationMatrix2D((640, 360), 6, 1.05) + np.float32([[0, 0, 40], [0, 0, -25]])

    def follow(self, now, face=None):
        before, now = face_analyser.small_gray(self.frame), face_analyser.small_gray(now)
        return face_analyser.follow_face(face or self.face, before, now, before.shape[1] / 1280)

    def test_face_moves_with_the_picture(self):
        moved = self.follow(cv2.warpAffine(self.frame, self.motion, (1280, 720)))
        for name in ("kps", "landmark_2d_106"):
            expected = cv2.transform(getattr(self.face, name)[None], self.motion)[0]
            self.assertLess(np.abs(getattr(moved, name) - expected).max(), 2, name)
        center, size = moved.bbox.reshape(2, 2).mean(axis=0), moved.bbox[2:] - moved.bbox[:2]
        np.testing.assert_allclose(center, cv2.transform(np.float32([[[650, 400]]]), self.motion)[0, 0], atol=2)
        np.testing.assert_allclose(size, [315, 420], atol=4)
        self.assertEqual(moved.det_score, 0.9)
        self.assertEqual(self.face.kps[0, 0], 580, "the old face was changed")

    def test_unclear_movement_is_not_guessed(self):
        other = np.random.default_rng(2).integers(0, 256, (90, 160, 3), dtype=np.uint8)
        self.assertIsNone(self.follow(cv2.resize(other, (1280, 720), interpolation=cv2.INTER_CUBIC)))
        self.assertIsNone(self.follow(self.frame[:, :960]), "another picture size")

    def test_works_with_detected_faces(self):
        from insightface.app.common import Face
        found = Face(bbox=self.face.bbox, kps=self.face.kps, det_score=0.9)
        moved = self.follow(self.frame, found)
        self.assertIsInstance(moved, Face)
        self.assertIsNone(moved.landmark_2d_106, "to be found when a mask needs it")
        np.testing.assert_allclose(moved.kps, found.kps, atol=0.5)


class _FakeSession:
    """Enhancer model: the whole face becomes one brightness."""

    def __init__(self, size):
        self.size, self.runs, self.value = size, 0, 1.0

    def get_inputs(self):
        return [types.SimpleNamespace(name="input", shape=[1, 3, self.size, self.size], type="float")]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, _names, _feeds):
        self.runs += 1
        return [np.full((1, 3, self.size, self.size), self.value, np.float32)]


class EnhancerTest(unittest.TestCase):
    def setUp(self):
        self.gfpgan, self.gpen = _FakeSession(512), _FakeSession(256)
        for patcher in (
            mock.patch.object(gfpgan, "FACE_ENHANCER", self.gfpgan),
            mock.patch.object(gpen, "ENHANCER", self.gpen),
            mock.patch.object(gfpgan, "_HAS_TORCH_CUDA", False),
            mock.patch.multiple(settings, many_faces=False, map_faces=False),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        gfpgan.reset_live_cache()
        self.addCleanup(gfpgan.reset_live_cache)

    @staticmethod
    def frame():
        return np.full((240, 900, 3), 60, np.uint8)

    @staticmethod
    def bright(frame):
        """The horizontal middle of each enhanced face."""
        columns = np.flatnonzero(frame[110, :, 0] > 200)
        groups = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
        return [round(float(group.mean())) for group in groups if len(group)]

    def test_all_faces_or_only_the_leftmost(self):
        faces = [face_at(300), face_at(0), face_at(600)]
        for module in (gfpgan, gpen):
            for everyone, places in ((False, [100]), (True, [100, 400, 700])):
                with self.subTest(module=module.NAME, everyone=everyone), \
                        mock.patch.object(settings, "many_faces", everyone):
                    out = module.process_frame(None, self.frame(), detected_faces=faces)
                    np.testing.assert_allclose(self.bright(out), places, atol=2)

    def test_mapped_faces_are_all_enhanced(self):
        with mock.patch.object(settings, "map_faces", True), \
                mock.patch.object(onnx_enhancer, "get_many_faces", lambda _f: [face_at(300), face_at(0)]):
            for module in (gfpgan, gpen):
                np.testing.assert_allclose(self.bright(module.process_frame_v2(self.frame())), [100, 400], atol=2)

    def test_no_faces_is_not_a_reason_to_search(self):
        with mock.patch.object(onnx_enhancer, "get_many_faces", side_effect=AssertionError("searched")):
            for module in (gfpgan, gpen):
                np.testing.assert_array_equal(
                    module.process_frame(None, self.frame(), detected_faces=[]), self.frame())

    def test_only_the_face_changes(self):
        for module in (gfpgan, gpen):
            out = module.process_frame(None, self.frame(), detected_faces=[face_at()])
            self.assertTrue((out[:, 250:] == 60).all(), module.NAME)
            self.assertTrue((out[-20:] == 60).all(), module.NAME)

    def test_face_at_the_edge_of_the_picture(self):
        for module in (gfpgan, gpen):
            for x, y in ((-90, 0), (790, 0), (0, -90), (0, 130), (3000, 0)):
                module.process_frame(None, self.frame(), detected_faces=[face_at(x, y)])

    def test_live_reuses_the_last_face_where_it_is_now(self):
        first = gfpgan.process_live_frame(self.frame(), [face_at(0)])
        second = gfpgan.process_live_frame(self.frame(), [face_at(20)])
        self.assertEqual(self.gfpgan.runs, 1)
        np.testing.assert_allclose(self.bright(first) + self.bright(second), [100, 120], atol=2)
        gfpgan.process_live_frame(self.frame(), [face_at(40)])
        self.assertEqual(self.gfpgan.runs, 2)

    def test_live_never_reuses_another_face(self):
        for change in ("moved", "size", "reset", "file"):
            with self.subTest(change=change):
                gfpgan.reset_live_cache()
                gfpgan.process_live_frame(self.frame(), [face_at(0)])
                before = self.gfpgan.runs
                if change == "moved":
                    gfpgan.process_live_frame(self.frame(), [face_at(300)])
                elif change == "size":
                    gfpgan.process_live_frame(self.frame(), [face_at(0, scale=1.6)])
                elif change == "reset":  # another source, a failed swap, nobody there
                    gfpgan.reset_live_cache()
                    gfpgan.process_live_frame(self.frame(), [face_at(0)])
                else:
                    gfpgan.process_frame(None, self.frame(), detected_faces=[face_at(0)])
                self.assertEqual(self.gfpgan.runs, before + 1)


class ForeheadTest(unittest.TestCase):
    """The frame is 30 bright and the swapped face 220. Its box starts at row
    50, the brows are at row 90."""

    def setUp(self):
        for patcher in (
            mock.patch.multiple(settings, forehead_height=1.0, mouth_mask=False, opacity=1.0, poisson_blend=False),
            mock.patch.object(swapper, "_HAS_TORCH_CUDA", False),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        landmarks = np.full((106, 2), 100, np.float32)
        landmarks[43, 1] = 90
        self.face = types.SimpleNamespace(bbox=np.float32([40, 50, 150, 160]), landmark_2d_106=landmarks)
        self.frame = np.full((200, 200, 3), 30, np.uint8)

    def paste(self, height, **changes):
        with mock.patch.multiple(settings, forehead_height=height, **changes):
            return swapper._paste_swapped_face(
                self.frame.copy(), np.full((128, 128, 3), 220, np.uint8),
                np.float32([[1, 0, -30], [0, 1, -40]]), self.face, None)

    def test_own_forehead_down_to_the_brows(self):
        whole, half, own = self.paste(1.0), self.paste(0.5), self.paste(0.0)
        np.testing.assert_array_equal(own[:80], self.frame[:80])
        np.testing.assert_array_equal(own[90:], whole[90:])
        self.assertTrue(30 < own[85, 94, 0] < whole[85, 94, 0], "a hard edge instead of a fade")
        self.assertTrue(own[60, 94, 0] < half[60, 94, 0] < whole[60, 94, 0])
        np.testing.assert_array_equal(self.paste(1.0), whole)  # the shared alpha wasn't changed

    def test_with_the_other_blends(self):
        for changes in ({"opacity": 0.5}, {"poisson_blend": True}, {"opacity": 0.5, "poisson_blend": True}):
            with self.subTest(**changes):
                out = self.paste(0.0, **changes)
                np.testing.assert_array_equal(out[:80], self.frame[:80])
                self.assertGreater(out[120, 94, 0], 100)

    def test_masks_ask_for_landmarks(self):
        for mouth, height, wanted in ((False, 1.0, False), (True, 1.0, True), (False, 0.4, True)):
            with mock.patch.multiple(settings, mouth_mask=mouth, forehead_height=height):
                self.assertIs(face_analyser.masking_needs_landmarks(), wanted)

    def test_brows_from_the_detector_if_need_be(self):
        whole = self.paste(1.0)
        self.face.landmark_2d_106 = None
        np.testing.assert_array_equal(self.paste(0.0), whole)  # unknown: all of it swapped
        self.face.kps = np.float32([[50, 100], [110, 101], [80, 120], [65, 135], [90, 135]])
        out = self.paste(0.0)
        np.testing.assert_array_equal(out[:85], self.frame[:85])
        self.assertGreater(out[120, 94, 0], 200)


if __name__ == "__main__":
    unittest.main()
