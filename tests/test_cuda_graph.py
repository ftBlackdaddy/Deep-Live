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


class ProbeGraph(cuda_graph.GraphSession):
    """A GraphSession without ONNX Runtime: records which thread did what."""

    def __init__(self, fail_record=False, fail_replay=False):
        self.fail_record = fail_record
        self.fail_replay = fail_replay
        self.replay_threads = []
        super().__init__("probe.onnx", {"x": np.zeros((1, 4), np.float32)})

    def _record(self, model_path, example_feeds, session_options, device_id):
        if self.fail_record:
            raise RuntimeError("recording refused")
        self.recorded_on = threading.get_ident()
        self._specs = {"x": ((1, 4), np.dtype(np.float32))}
        self.output_names = ["y"]

    def _replay(self, feeds):
        if self.fail_replay:
            raise RuntimeError("replay broke")
        self.replay_threads.append(threading.get_ident())
        return [feeds["x"] * 2]


class GraphThreadTest(unittest.TestCase):
    """ONNX Runtime keeps a graph per thread and records it again on any new
    thread. In 1.0.3 the live threads did that mid-stream, broke each other's
    recordings and returned wrong masks and swaps (the real face flickering
    through). Every replay must run on the thread that recorded it."""

    def test_replays_from_any_thread_run_on_the_recording_thread(self):
        graph = ProbeGraph()
        self.addCleanup(graph.close)
        self.assertNotEqual(graph.recorded_on, threading.get_ident())
        outputs = []

        def call(seed):
            value = np.full((1, 4), seed, np.float32)
            outputs.append((seed, graph.run({"x": value})[0]))

        threads = [threading.Thread(target=call, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(2)
        call(99)  # and from the test's own thread
        self.assertEqual(len(graph.replay_threads), 9)
        self.assertEqual(set(graph.replay_threads), {graph.recorded_on})
        for seed, out in outputs:
            np.testing.assert_array_equal(out, np.full((1, 4), seed * 2, np.float32))

    def test_a_failed_replay_raises_in_the_caller(self):
        graph = ProbeGraph(fail_replay=True)
        self.addCleanup(graph.close)
        with self.assertRaises(RuntimeError):
            graph.run({"x": np.zeros((1, 4), np.float32)})

    def test_a_failed_recording_raises_and_stops_the_thread(self):
        before = threading.active_count()
        with self.assertRaises(RuntimeError):
            ProbeGraph(fail_record=True)
        deadline = time.time() + 2
        while threading.active_count() > before and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(threading.active_count(), before)

    def test_create_returns_none_when_recording_fails(self):
        original = cuda_graph.GraphSession
        cuda_graph.GraphSession = lambda *a, **k: ProbeGraph(fail_record=True)
        try:
            self.assertIsNone(cuda_graph.create("probe.onnx", {}, label="probe"))
        finally:
            cuda_graph.GraphSession = original


def _cuda_available():
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    return "CUDAExecutionProvider" in ort.get_available_providers()


def _tiny_model(op):
    """y = x*x (op) x, saved to a temp file."""
    import tempfile

    import onnx
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])
    nodes = [
        helper.make_node("Mul", ["x", "x"], ["sq"]),
        helper.make_node(op, ["sq", "x"], ["y"]),
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "tiny", [x], [y]),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 8
    path = os.path.join(tempfile.mkdtemp(), f"tiny_{op}.onnx")
    onnx.save(model, path)
    return path


@unittest.skipUnless(_cuda_available(), "ONNX Runtime has no CUDA provider here")
class RealGraphTest(unittest.TestCase):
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

    def _graph(self, op):
        graph = cuda_graph.create(_tiny_model(op), {"x": np.zeros((1, 8), np.float32)}, label="tiny")
        if graph is None:
            self.skipTest("CUDA graphs unavailable on this GPU/driver")
        self.addCleanup(graph.close)
        return graph

    def test_replay_matches_and_follows_new_inputs(self):
        graph = self._graph("Add")
        for seed in range(3):
            value = np.random.default_rng(seed).random((1, 8), dtype=np.float32)
            (out,) = graph.run({"x": value})
            np.testing.assert_allclose(out, value * value + value, rtol=1e-6)
        self.assertFalse(graph.accepts({"x": np.zeros((2, 8), np.float32)}))
        self.assertFalse(graph.accepts({"x": np.zeros((1, 8), np.float64)}))

    def test_many_threads_on_two_graphs_stay_correct(self):
        # Like live mode: detector, swap and mask models replayed from the
        # worker and mask threads at once. 1.0.3 failed this ("operation not
        # permitted when stream is capturing") or returned wrong results.
        graphs = {"Add": self._graph("Add"), "Sub": self._graph("Sub")}
        expect = {"Add": lambda v: v * v + v, "Sub": lambda v: v * v - v}
        problems = []

        def worker(seed):
            rng = np.random.default_rng(seed)
            for i in range(150):
                op = "Add" if (seed + i) % 2 else "Sub"
                value = rng.random((1, 8), dtype=np.float32)
                try:
                    (out,) = graphs[op].run({"x": value})
                except Exception as error:
                    problems.append(f"thread {seed}: {error}")
                    return
                if not np.allclose(out, expect[op](value), rtol=1e-5):
                    problems.append(f"thread {seed}: wrong result from {op}")
                    return

        threads = [threading.Thread(target=worker, args=(s,)) for s in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
