"""CUDA graph replay for the live models (modules/cuda_graph.py).

The adapter and lock tests use fakes, so they run anywhere. The last test
builds a tiny ONNX model and replays it on the GPU; it is skipped when ONNX
Runtime has no CUDA provider."""
import os
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from modules import cuda_graph  # noqa: E402


class FakeGraph:
    def __init__(self, shape=(1, 4), fail=False):
        self.shape = shape
        self.fail = fail
        self.runs = 0

    def accepts(self, feeds):
        return all(getattr(v, "shape", None) == self.shape for v in feeds.values())

    def run(self, feeds, output_names=None):
        self.runs += 1
        if self.fail:
            raise RuntimeError("replay broke")
        return ["graph"]


class FakeSession:
    def __init__(self):
        self.runs = 0
        self.flavour = "plain"

    def run(self, output_names, input_feed, run_options=None):
        self.runs += 1
        return ["plain"]

    def get_providers(self):
        return ["CUDAExecutionProvider"]


class CudaSelectedTest(unittest.TestCase):
    def test_names_and_tuples(self):
        self.assertTrue(cuda_graph.cuda_selected(["CUDAExecutionProvider", "CPUExecutionProvider"]))
        self.assertTrue(cuda_graph.cuda_selected([("CUDAExecutionProvider", {"device_id": "0"})]))
        self.assertFalse(cuda_graph.cuda_selected(["DmlExecutionProvider", "CPUExecutionProvider"]))
        self.assertFalse(cuda_graph.cuda_selected(None))


class SessionAdapterTest(unittest.TestCase):
    def test_matching_inputs_replay_the_graph(self):
        graph, plain = FakeGraph(), FakeSession()
        adapter = cuda_graph.SessionAdapter(graph, underlying=plain)
        self.assertEqual(adapter.run(None, {"x": np.zeros((1, 4), np.float32)}), ["graph"])
        self.assertEqual((graph.runs, plain.runs), (1, 0))

    def test_other_shapes_use_the_plain_session(self):
        graph, plain = FakeGraph(), FakeSession()
        adapter = cuda_graph.SessionAdapter(graph, underlying=plain)
        self.assertEqual(adapter.run(None, {"x": np.zeros((2, 4), np.float32)}), ["plain"])
        self.assertEqual((graph.runs, plain.runs), (0, 1))

    def test_a_failed_replay_falls_back_for_good(self):
        graph, plain = FakeGraph(fail=True), FakeSession()
        adapter = cuda_graph.SessionAdapter(graph, underlying=plain)
        feeds = {"x": np.zeros((1, 4), np.float32)}
        self.assertEqual(adapter.run(None, feeds), ["plain"])
        self.assertEqual(adapter.run(None, feeds), ["plain"])
        self.assertEqual((graph.runs, plain.runs), (1, 2))

    def test_plain_session_is_built_only_when_needed(self):
        made = []

        def make():
            made.append(FakeSession())
            return made[-1]

        adapter = cuda_graph.SessionAdapter(FakeGraph(), make_underlying=make)
        adapter.run(None, {"x": np.zeros((1, 4), np.float32)})
        self.assertEqual(made, [])
        adapter.run(None, {"x": np.zeros((3, 4), np.float32)})
        adapter.run(None, {"x": np.zeros((3, 4), np.float32)})
        self.assertEqual(len(made), 1)
        self.assertEqual(made[0].runs, 2)
        # Other attributes come from the plain session.
        self.assertEqual(adapter.flavour, "plain")

    def test_needs_a_plain_session_or_a_way_to_make_one(self):
        with self.assertRaises(ValueError):
            cuda_graph.SessionAdapter(FakeGraph())

    def test_locked_session_passes_runs_and_attributes_through(self):
        plain = FakeSession()
        locked = cuda_graph.LockedSession(plain)
        self.assertEqual(locked.run(None, {}), ["plain"])
        self.assertEqual(locked.get_providers(), ["CUDAExecutionProvider"])
        locked.flavour = "changed"
        self.assertEqual(plain.flavour, "changed")


class GpuLockTest(unittest.TestCase):
    def test_runs_share_and_a_recording_waits_for_them(self):
        lock = cuda_graph.GpuLock()
        events = []
        release_runs = threading.Event()
        both_running = threading.Barrier(3)

        def run(name):
            with lock.shared():
                events.append(f"{name} in")
                both_running.wait(2)
                release_runs.wait(2)
                events.append(f"{name} out")

        def record():
            with lock.exclusive():
                events.append("record")

        runners = [threading.Thread(target=run, args=(n,)) for n in ("a", "b")]
        for t in runners:
            t.start()
        both_running.wait(2)  # two shared holders at once
        recorder = threading.Thread(target=record)
        recorder.start()
        time.sleep(0.05)
        self.assertNotIn("record", events)
        release_runs.set()
        for t in runners + [recorder]:
            t.join(2)
        self.assertEqual(events[-1], "record")

    def test_a_waiting_recording_goes_before_new_runs(self):
        lock = cuda_graph.GpuLock()
        order = []
        first_run_in = threading.Event()
        finish_first = threading.Event()

        def first():
            with lock.shared():
                first_run_in.set()
                finish_first.wait(2)

        def record():
            with lock.exclusive():
                order.append("record")

        def late_run():
            with lock.shared():
                order.append("late run")

        t1 = threading.Thread(target=first)
        t1.start()
        first_run_in.wait(2)
        t2 = threading.Thread(target=record)
        t2.start()
        time.sleep(0.05)  # the recording is now waiting
        t3 = threading.Thread(target=late_run)
        t3.start()
        time.sleep(0.05)
        self.assertEqual(order, [])
        finish_first.set()
        for t in (t1, t2, t3):
            t.join(2)
        self.assertEqual(order, ["record", "late run"])


def _cuda_available():
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    return "CUDAExecutionProvider" in ort.get_available_providers()


@unittest.skipUnless(_cuda_available(), "ONNX Runtime has no CUDA provider here")
class RealGraphTest(unittest.TestCase):
    def test_replay_matches_and_follows_new_inputs(self):
        import tempfile

        import onnx
        from onnx import TensorProto, helper

        # Make the CUDA DLLs that the app's run.py registers findable.
        nvidia = os.path.join(sys.prefix, "Lib", "site-packages", "nvidia")
        if os.path.isdir(nvidia):
            for pkg in os.listdir(nvidia):
                bin_dir = os.path.join(nvidia, pkg, "bin")
                if os.path.isdir(bin_dir):
                    os.add_dll_directory(bin_dir)
                    os.environ["PATH"] = bin_dir + os.pathsep + os.environ["PATH"]

        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])
        nodes = [
            helper.make_node("Mul", ["x", "x"], ["sq"]),
            helper.make_node("Add", ["sq", "x"], ["y"]),
        ]
        model = helper.make_model(
            helper.make_graph(nodes, "tiny", [x], [y]),
            opset_imports=[helper.make_opsetid("", 17)],
        )
        model.ir_version = 8
        path = os.path.join(tempfile.mkdtemp(), "tiny.onnx")
        onnx.save(model, path)

        graph = cuda_graph.create(path, {"x": np.zeros((1, 8), np.float32)}, label="tiny")
        if graph is None:
            self.skipTest("CUDA graphs unavailable on this GPU/driver")
        for seed in range(3):
            value = np.random.default_rng(seed).random((1, 8), dtype=np.float32)
            (out,) = graph.run({"x": value})
            np.testing.assert_allclose(out, value * value + value, rtol=1e-6)
        self.assertFalse(graph.accepts({"x": np.zeros((2, 8), np.float32)}))
        self.assertFalse(graph.accepts({"x": np.zeros((1, 8), np.float64)}))


if __name__ == "__main__":
    unittest.main()
