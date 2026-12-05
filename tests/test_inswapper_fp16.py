"""The repaired fp16 swap model (inswapper_fp16) and the guard that keeps a
NaN swap from ever being pasted as a black face.

inswapper_128_fp16.onnx turned some faces black: 4 of its 12 instance-norm
means ran in half precision and overflowed on CUDA, and the variances went
back to fp16 close to its 65504 limit. The tests build a norm block shaped
like the model's, so they run without the 277 MB model; the real model is
checked too when it is present."""
import os
import queue
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import modules.globals  # noqa: E402
from modules.processors.frame import face_swapper as fs  # noqa: E402
from modules.processors.frame import inswapper_fp16  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_MODEL = os.path.join(ROOT, "models", inswapper_fp16.SOURCE_FILE)


def _norm_model(mean_fp16=True, fp32_tail=False):
    """y = (x - mean(x)) / sqrt(var(x) + eps) like one block of
    inswapper_128_fp16.onnx: fp16 in and out, squares and variance in fp32,
    and an unused 'emap' initializer last (insightface reads the last one).

    mean_fp16: the mean in half precision (4 of the model's blocks).
    fp32_tail: Add and Sqrt in fp32 behind casts (the model's last block)."""
    from onnx import TensorProto as T, helper, numpy_helper

    def cast(i, o, to):
        return helper.make_node("Cast", [i], [o], to=to)

    inits = [
        numpy_helper.from_array(np.array(1e-7, np.float16), "eps"),
        numpy_helper.from_array(np.array(1.0, np.float16), "one"),
        numpy_helper.from_array(np.arange(16, dtype=np.float32).reshape(4, 4), "emap"),
    ]
    nodes = []
    if mean_fp16:
        nodes.append(helper.make_node("ReduceMean", ["x"], ["mean"], axes=[2, 3], keepdims=1))
    else:
        nodes += [cast("x", "x32", T.FLOAT),
                  helper.make_node("ReduceMean", ["x32"], ["mean32"], axes=[2, 3], keepdims=1),
                  cast("mean32", "mean", T.FLOAT16)]
    nodes += [helper.make_node("Sub", ["x", "mean"], ["d"]),
              cast("d", "da", T.FLOAT), cast("d", "db", T.FLOAT),
              helper.make_node("Mul", ["da", "db"], ["sq"]),
              cast("sq", "sq32", T.FLOAT),
              helper.make_node("ReduceMean", ["sq32"], ["var32"], axes=[2, 3], keepdims=1)]
    if fp32_tail:
        nodes += [cast("var32", "var_a", T.FLOAT), cast("eps", "eps32", T.FLOAT),
                  helper.make_node("Add", ["var_a", "eps32"], ["ve32"]),
                  cast("ve32", "ve_s", T.FLOAT),
                  helper.make_node("Sqrt", ["ve_s"], ["std32"]),
                  cast("std32", "std", T.FLOAT16)]
    else:
        nodes += [cast("var32", "var", T.FLOAT16),
                  helper.make_node("Add", ["var", "eps"], ["ve"]),
                  helper.make_node("Sqrt", ["ve"], ["std"])]
    nodes += [helper.make_node("Div", ["one", "std"], ["inv"]),
              helper.make_node("Mul", ["d", "inv"], ["y"])]
    shape = [1, 4, 16, 16]
    graph = helper.make_graph(
        nodes, "norm",
        [helper.make_tensor_value_info("x", T.FLOAT16, shape)],
        [helper.make_tensor_value_info("y", T.FLOAT16, shape)],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 6
    return model


def _reference(x):
    x = x.astype(np.float64)
    mean = x.mean(axis=(2, 3), keepdims=True)
    var = ((x - mean) ** 2).mean(axis=(2, 3), keepdims=True)
    return (x - mean) / np.sqrt(var + 1e-7)


def _run(model, x, provider="CPUExecutionProvider"):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(model.SerializeToString(), options, providers=[provider])
    if session.get_providers()[0] != provider:
        raise unittest.SkipTest(f"{provider} did not load")
    return session.run(None, {"x": x})[0].astype(np.float64)


def _large_input(mean=0.0):
    # variance ~90000: over float16's 65504
    rng = np.random.default_rng(0)
    return (mean + 300.0 * rng.standard_normal((1, 4, 16, 16))).astype(np.float16)


def _cuda_available():
    try:
        import onnxruntime as ort
        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


class RewriteTest(unittest.TestCase):
    def test_every_block_shape_is_rewritten_and_emap_stays_last(self):
        import onnx
        from onnx import numpy_helper

        for mean_fp16 in (True, False):
            for fp32_tail in (True, False):
                model = _norm_model(mean_fp16, fp32_tail)
                emap = numpy_helper.to_array(model.graph.initializer[-1]).copy()
                self.assertEqual(inswapper_fp16.rewrite(model), 1)
                onnx.checker.check_model(model)
                onnx.shape_inference.infer_shapes(model, strict_mode=True)
                self.assertEqual(model.graph.initializer[-1].name, "emap")
                np.testing.assert_array_equal(numpy_helper.to_array(model.graph.initializer[-1]), emap)

    def test_means_and_the_variance_tail_run_in_float32(self):
        from onnx import TensorProto

        model = _norm_model()
        inswapper_fp16.rewrite(model)
        producers = {o: n for n in model.graph.node for o in n.output}
        for node in model.graph.node:
            if node.op_type in ("ReduceMean", "Sqrt"):
                src = producers.get(node.input[0])
                self.assertIsNotNone(src, f"{node.name} reads a graph input directly")
                self.assertTrue(
                    src.op_type == "Cast" and src.attribute[0].i == TensorProto.FLOAT
                    or src.op_type == "Add",
                    f"{node.name} does not run in float32",
                )

    def test_repaired_block_computes_the_norm(self):
        # On the CPU, ONNX Runtime runs these fp16 steps in fp32 anyway, so
        # the original doesn't overflow here; CudaTest shows that it does.
        for mean_fp16 in (True, False):
            for fp32_tail in (True, False):
                model = _norm_model(mean_fp16, fp32_tail)
                inswapper_fp16.rewrite(model)
                x = _large_input(mean=500.0)
                np.testing.assert_allclose(_run(model, x), _reference(x), atol=0.02)

    def test_a_graph_without_norm_blocks_is_left_alone(self):
        from onnx import TensorProto as T, helper

        graph = helper.make_graph(
            [helper.make_node("Relu", ["x"], ["y"])], "plain",
            [helper.make_tensor_value_info("x", T.FLOAT16, [1, 4])],
            [helper.make_tensor_value_info("y", T.FLOAT16, [1, 4])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
        self.assertEqual(inswapper_fp16.rewrite(model), 0)
        self.assertEqual([n.op_type for n in model.graph.node], ["Relu"])


@unittest.skipUnless(_cuda_available(), "ONNX Runtime has no CUDA provider here")
class CudaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Make the CUDA DLLs that the app's run.py registers findable.
        nvidia = os.path.join(sys.prefix, "Lib", "site-packages", "nvidia")
        if os.path.isdir(nvidia):
            for pkg in os.listdir(nvidia):
                bin_dir = os.path.join(nvidia, pkg, "bin")
                if os.path.isdir(bin_dir):
                    os.add_dll_directory(bin_dir)
                    os.environ["PATH"] = bin_dir + os.pathsep + os.environ["PATH"]

    def test_original_breaks_on_cuda_and_the_repaired_block_does_not(self):
        cases = {
            "variance over 65504": _large_input(),             # wrong values
            "fp16 mean overflows": _large_input(mean=500.0),   # NaN: the black face
        }
        for label, x in cases.items():
            expected = _reference(x)
            original = _run(_norm_model(), x, "CUDAExecutionProvider")
            broken = not np.isfinite(original).all() or np.abs(original - expected).max() > 0.5
            self.assertTrue(broken, f"{label}: the original block did not break")
            model = _norm_model()
            inswapper_fp16.rewrite(model)
            repaired = _run(model, x, "CUDAExecutionProvider")
            self.assertTrue(np.isfinite(repaired).all(), label)
            np.testing.assert_allclose(repaired, expected, atol=0.02, err_msg=label)


@unittest.skipUnless(os.path.isfile(REAL_MODEL), "inswapper_128_fp16.onnx is not downloaded")
class RealModelTest(unittest.TestCase):
    def test_all_twelve_blocks_are_rewritten(self):
        import onnx
        from onnx import numpy_helper

        model = onnx.load(REAL_MODEL)
        emap = numpy_helper.to_array(model.graph.initializer[-1]).copy()
        self.assertEqual(inswapper_fp16.rewrite(model), 12)
        onnx.checker.check_model(model)
        np.testing.assert_array_equal(numpy_helper.to_array(model.graph.initializer[-1]), emap)


class PrepareTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.source = os.path.join(self.dir, inswapper_fp16.SOURCE_FILE)
        self.target = os.path.join(self.dir, inswapper_fp16.REPAIRED_FILE)

    def test_writes_the_repaired_copy_once(self):
        import onnx

        onnx.save(_norm_model(), self.source)
        self.assertEqual(inswapper_fp16.prepare(self.source), self.target)
        self.assertTrue(os.path.isfile(self.target))
        with patch.object(inswapper_fp16, "rewrite", side_effect=AssertionError("rewritten again")):
            self.assertEqual(inswapper_fp16.prepare(self.source), self.target)

    def test_a_newer_source_is_repaired_again(self):
        import onnx

        onnx.save(_norm_model(), self.source)
        inswapper_fp16.prepare(self.source)
        later = os.path.getmtime(self.target) + 10
        os.utime(self.source, (later, later))
        with patch.object(inswapper_fp16, "rewrite", wraps=inswapper_fp16.rewrite) as rewrite:
            self.assertEqual(inswapper_fp16.prepare(self.source), self.target)
        self.assertEqual(rewrite.call_count, 1)

    def test_falls_back_to_the_original_when_the_repair_fails(self):
        with open(self.source, "wb") as f:
            f.write(b"not a model")
        self.assertEqual(inswapper_fp16.prepare(self.source), self.source)
        self.assertFalse(os.path.exists(self.target))


class _FakeSession:
    def __init__(self, value):
        self.value = value

    def run(self, _names, _feeds):
        return [np.full((1, 3, 128, 128), self.value, dtype=np.float32)]


def _fake_swapper(value):
    return types.SimpleNamespace(
        input_size=(128, 128), input_std=255.0, input_mean=0.0,
        emap=np.eye(512, dtype=np.float32), input_names=["target", "source"],
        output_names=["output"], session=_FakeSession(value),
    )


class NanSwapGuardTest(unittest.TestCase):
    def setUp(self):
        keys = ("opacity", "mouth_mask", "poisson_blend", "execution_providers")
        saved = {k: getattr(modules.globals, k, None) for k in keys}
        self.addCleanup(lambda: [setattr(modules.globals, k, v) for k, v in saved.items()])
        modules.globals.opacity = 1.0
        modules.globals.mouth_mask = False
        modules.globals.poisson_blend = False
        modules.globals.execution_providers = ["CPUExecutionProvider"]
        self.source = types.SimpleNamespace(normed_embedding=np.full(512, 512 ** -0.5, dtype=np.float32))
        self.target = types.SimpleNamespace(kps=fs._swap_template(128) + 60.0)
        self.frame = np.full((256, 256, 3), 77, dtype=np.uint8)

    def _swap(self, value):
        with patch.object(fs, "get_face_swapper", lambda: _fake_swapper(value)), \
             patch.object(fs.face_occluder, "start", lambda *_a: None):
            return fs.swap_face(self.source, self.target, self.frame.copy())

    def test_nan_from_the_model_leaves_the_face_and_is_counted(self):
        before = fs.bad_swaps
        out = self._swap(np.nan)
        np.testing.assert_array_equal(out, self.frame)
        self.assertEqual(fs.bad_swaps, before + 1)

    def test_a_good_swap_is_pasted_and_not_counted(self):
        before = fs.bad_swaps
        out = self._swap(0.5)
        self.assertFalse(np.array_equal(out, self.frame))
        self.assertEqual(fs.bad_swaps, before)


class _FlakySwapper:
    """Stands in for the face_swapper module in the live worker."""
    NAME = "DLC.FACE-SWAPPER"

    def __init__(self):
        self.bad_swaps = 0
        self.fail = False

    def swap_face(self, _source, _face, frame):
        if self.fail:
            self.bad_swaps += 1
            return frame
        return np.full_like(frame, 200)

    def apply_post_processing(self, frame, _boxes):
        return frame


class LiveWorkerTest(unittest.TestCase):
    """A frame whose swap failed gets the no-swap fallback, never the real face."""

    def test_failed_swap_shows_the_frozen_frame(self):
        from modules import ui

        keys = ("live_passthrough", "no_swap_fallback", "virtual_camera", "map_faces",
                "source_path", "live_mirror", "show_fps", "many_faces", "priority_boost")
        saved = {k: getattr(modules.globals, k) for k in keys}
        self.addCleanup(lambda: [setattr(modules.globals, k, v) for k, v in saved.items()])
        modules.globals.live_passthrough = False
        modules.globals.no_swap_fallback = "freeze"
        modules.globals.virtual_camera = False
        modules.globals.map_faces = False
        modules.globals.source_path = "A"
        modules.globals.live_mirror = False
        modules.globals.show_fps = False
        modules.globals.many_faces = True
        modules.globals.priority_boost = False

        swapper = _FlakySwapper()
        camera = np.full((16, 16, 3), 77, dtype=np.uint8)
        face = types.SimpleNamespace(bbox=np.array([0, 0, 8, 8]))
        capture_q, processed_q, stop = queue.Queue(maxsize=2), queue.Queue(maxsize=2), threading.Event()

        def next_output():
            deadline = time.time() + 5
            while time.time() < deadline:
                try:
                    capture_q.put_nowait(camera.copy())
                except queue.Full:
                    pass
                try:
                    return processed_q.get(timeout=0.05)
                except queue.Empty:
                    continue
            self.fail("worker produced no frame")

        source = types.SimpleNamespace(normed_embedding=np.ones(512, dtype=np.float32))
        with patch.object(ui, "get_frame_processors_modules", lambda *_: [swapper]), \
             patch.object(ui, "imread_unicode", lambda _p: camera), \
             patch.object(ui, "get_one_face", lambda *_: source), \
             patch.object(ui, "detect_many_faces_fast", lambda *_: [face]), \
             patch.object(ui, "detect_one_face_fast", lambda *_: face), \
             patch.object(ui, "update_status", lambda *_: None):
            worker = ui._ProcessingWorker(capture_q, processed_q, stop, 30.0)
            worker.start()
            try:
                deadline = time.time() + 5
                out = next_output()
                while time.time() < deadline and out[0, 0, 0] != 200:
                    out = next_output()
                self.assertEqual(int(out[0, 0, 0]), 200, "the swap never landed")
                swapper.fail = True
                for _ in range(10):
                    out = next_output()
                    self.assertEqual(int(out[0, 0, 0]), 200, "the unswapped camera frame was shown")
                self.assertGreater(swapper.bad_swaps, 0)
            finally:
                stop.set()
                worker.wait(5000)


if __name__ == "__main__":
    unittest.main()
