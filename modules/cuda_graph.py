"""Run fixed-shape ONNX models through ONNX Runtime CUDA graphs.

A normal ``session.run`` on the CUDA provider launches every layer as its own
small GPU job. A full-screen game keeps the graphics card busy, and Windows
time-slices the card between the game and us: each of those small jobs waits
for its turn, so with a game in front every live model took 4 to 5 times
longer (measured with Rainbow Six Siege: the swap model went from 8.5 ms to
37 ms, the BiSeNet mask model from 2.3 ms to 12.8 ms).

A CUDA graph records the whole model once and replays it as one job. That
roughly halves the time lost waiting while a game runs, and saves 10 to 30%
even when the card is free.

Graphs need fixed input shapes and fixed GPU buffers, so inputs are copied
into buffers allocated once (``update_inplace``) and the session is replayed
with IO binding. Only the CUDA provider supports this: ``create`` returns
None anywhere else, or if recording fails, and callers keep a plain session.

Recording is fragile: while one model records, any other CUDA work in the
process (another model running, a session being created) breaks it, and that
other work fails too. So every recording holds ``GPU_LOCK`` exclusively, and
model runs that could overlap one (graph replays, the plain sessions wrapped
by ``SessionAdapter`` and ``LockedSession``) hold it shared. Shared holders
don't block each other, so the swap and mask models still run in parallel.

ONNX Runtime keeps a session's graph per thread: the first run on a thread
that hasn't recorded it records it again, right there, outside the lock. In
1.0.3 live mode called the models from its worker and mask threads, so they
re-recorded mid-stream, broke each other, and gave wrong masks and swaps for
some frames (parts of the real face flickering through). Now each
GraphSession has one thread of its own that records the model once, at
load, and does every replay; callers on any thread hand it their inputs.
"""

from __future__ import annotations

import os
import queue
import threading
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence

import numpy as np


def cuda_selected(execution_providers: Sequence) -> bool:
    """True when the CUDA provider is among the selected providers."""
    for p in execution_providers or ():
        name = p[0] if isinstance(p, (tuple, list)) else p
        if name == "CUDAExecutionProvider":
            return True
    return False


class GpuLock:
    """Many runs at once, or one recording alone. A waiting recording goes
    before new runs, so a busy live loop can't starve it. Not re-entrant:
    never take it twice on one thread."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._runs = 0
        self._recording = False
        self._waiting = 0

    @contextmanager
    def shared(self):
        with self._cond:
            while self._recording or self._waiting:
                self._cond.wait()
            self._runs += 1
        try:
            yield
        finally:
            with self._cond:
                self._runs -= 1
                if not self._runs:
                    self._cond.notify_all()

    @contextmanager
    def exclusive(self):
        with self._cond:
            self._waiting += 1
            try:
                while self._recording or self._runs:
                    self._cond.wait()
            finally:
                self._waiting -= 1
            self._recording = True
        try:
            yield
        finally:
            with self._cond:
                self._recording = False
                self._cond.notify_all()


GPU_LOCK = GpuLock()


class _Job:
    """One call handed to a GraphSession's thread."""

    __slots__ = ("fn", "args", "done", "result", "error")

    def __init__(self, fn, args) -> None:
        self.fn = fn
        self.args = args
        self.done = threading.Event()
        self.result = None
        self.error = None

    def execute(self) -> None:
        try:
            self.result = self.fn(*self.args)
        except BaseException as error:  # handed back to the caller
            self.error = error
        self.done.set()

    def wait(self):
        self.done.wait()
        if self.error is not None:
            raise self.error
        return self.result


class GraphSession:
    """One model, replayed as a CUDA graph on a thread of its own (see the
    module docstring: a graph must only ever run on the thread that recorded
    it). Thread-safe: callers on any thread queue their replays, which run
    one at a time. Never create one while holding GPU_LOCK: its thread takes
    the lock to record."""

    # ONNX Runtime does one regular run, then records on the next. Extra
    # runs make sure it is recorded (and cuDNN tuned) before live use.
    _WARMUP_RUNS = 3

    def __init__(self, model_path: str, example_feeds: Dict[str, np.ndarray],
                 session_options=None, device_id: int = 0) -> None:
        self._inputs = {}
        self._specs = {}
        self.output_names: List[str] = []
        self._jobs: "queue.SimpleQueue[Optional[_Job]]" = queue.SimpleQueue()
        self._thread = threading.Thread(
            target=self._serve, name=f"cuda-graph {os.path.basename(model_path)}", daemon=True
        )
        self._thread.start()
        try:
            self._call(self._record, model_path, example_feeds, session_options, device_id)
        except BaseException:
            self.close()
            raise

    @property
    def thread(self) -> threading.Thread:
        """The one thread that records and replays this graph."""
        return self._thread

    def _serve(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            job.execute()

    def _call(self, fn, *args):
        job = _Job(fn, args)
        self._jobs.put(job)
        return job.wait()

    def close(self) -> None:
        """Stop the replay thread (queued replays finish first)."""
        self._jobs.put(None)

    def _record(self, model_path, example_feeds, session_options, device_id) -> None:
        import onnxruntime as ort

        options = {"device_id": str(device_id), "enable_cuda_graph": "1"}
        with GPU_LOCK.exclusive():
            self._session = ort.InferenceSession(
                model_path, session_options, providers=[("CUDAExecutionProvider", options)]
            )
            if self._session.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError("CUDA provider not available")
            self._io = self._session.io_binding()
            for name, value in example_feeds.items():
                value = np.ascontiguousarray(value)
                buffer = ort.OrtValue.ortvalue_from_numpy(value, "cuda", device_id)
                self._io.bind_ortvalue_input(name, buffer)
                self._inputs[name] = buffer
                self._specs[name] = (tuple(value.shape), value.dtype)
            self.output_names = [o.name for o in self._session.get_outputs()]
            for name in self.output_names:
                self._io.bind_output(name, "cuda", device_id)
            for _ in range(self._WARMUP_RUNS):
                self._session.run_with_iobinding(self._io)

    def _replay(self, feeds: Dict[str, np.ndarray]) -> List[np.ndarray]:
        with GPU_LOCK.shared():
            for name, value in feeds.items():
                self._inputs[name].update_inplace(value)
            self._session.run_with_iobinding(self._io)
            return self._io.copy_outputs_to_cpu()

    def accepts(self, feeds: Dict[str, np.ndarray]) -> bool:
        """True if these inputs have the recorded names, shapes and types."""
        if feeds.keys() != self._specs.keys():
            return False
        for name, value in feeds.items():
            shape, dtype = self._specs[name]
            if getattr(value, "shape", None) != shape or getattr(value, "dtype", None) != dtype:
                return False
        return True

    def run(self, feeds: Dict[str, np.ndarray],
            output_names: Optional[Sequence[str]] = None) -> List[np.ndarray]:
        """Replay with these inputs; returns the outputs as numpy arrays, in
        ``output_names`` order (all outputs when None)."""
        feeds = {name: np.ascontiguousarray(value) for name, value in feeds.items()}
        outputs = self._call(self._replay, feeds)
        if output_names is None:
            return outputs
        by_name = dict(zip(self.output_names, outputs))
        return [by_name[name] for name in output_names]


def create(model_path: str, example_feeds: Dict[str, np.ndarray],
           session_options=None, label: str = "") -> Optional[GraphSession]:
    """A GraphSession, or None (with one log line) if this model or machine
    can't use CUDA graphs. A failed recording is tried once more: something
    outside the lock (a model loading elsewhere) can break the first one."""
    error = None
    for _attempt in range(2):
        try:
            return GraphSession(model_path, example_feeds, session_options)
        except Exception as e:  # no CUDA, CPU-only nodes, recording refused...
            error = e
    print(f"[cuda-graph] {label or model_path}: using the standard session ({error})")
    return None


class LockedSession:
    """A plain session whose runs hold GPU_LOCK shared, so they never overlap
    a CUDA graph recording. Everything else is the session's own."""

    def __init__(self, session) -> None:
        object.__setattr__(self, "_session", session)

    def run(self, output_names, input_feed, run_options=None):
        with GPU_LOCK.shared():
            return self._session.run(output_names, input_feed, run_options)

    def __getattr__(self, name):
        return getattr(self._session, name)

    def __setattr__(self, name, value):
        setattr(self._session, name, value)


class SessionAdapter:
    """Stands in for an ONNX Runtime session: ``run`` replays the CUDA graph
    when the inputs match it and uses a plain session otherwise (other
    shapes, or after a replay error). Every other attribute is the plain
    session's, so insightface models keep working unchanged.

    Give either the plain session itself (``underlying``) or a function that
    builds one (``make_underlying``). The function is called only when the
    plain session is first needed, so a model that always replays doesn't
    sit in GPU memory twice."""

    def __init__(self, graph: GraphSession, underlying=None, make_underlying=None) -> None:
        if underlying is None and make_underlying is None:
            raise ValueError("SessionAdapter needs underlying or make_underlying")
        object.__setattr__(self, "_graph", graph)
        object.__setattr__(self, "_underlying", underlying)
        object.__setattr__(self, "_make_underlying", make_underlying)
        object.__setattr__(self, "_failed", False)
        object.__setattr__(self, "_plain_lock", threading.Lock())

    @property
    def graph(self) -> GraphSession:
        return self._graph

    def _plain(self):
        if self._underlying is None:
            with self._plain_lock:
                if self._underlying is None:
                    # Creating a session allocates GPU memory, which would
                    # break a recording in progress.
                    with GPU_LOCK.exclusive():
                        session = self._make_underlying()
                    object.__setattr__(self, "_underlying", session)
        return self._underlying

    def run(self, output_names, input_feed, run_options=None):
        graph = self._graph
        if not self._failed and run_options is None and graph.accepts(input_feed):
            try:
                return graph.run(input_feed, output_names)
            except Exception as error:
                object.__setattr__(self, "_failed", True)
                print(f"[cuda-graph] replay failed, using the standard session: {error}")
        plain = self._plain()
        with GPU_LOCK.shared():
            return plain.run(output_names, input_feed, run_options)

    def __getattr__(self, name):
        return getattr(self._plain(), name)

    def __setattr__(self, name, value):
        setattr(self._plain(), name, value)
