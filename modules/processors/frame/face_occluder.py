"""Occlusion-aware swap masks.

Two small segmentation models punch holes in the swap's usual soft ellipse,
per frame, where the real picture should show through:

* XSeg occluder (``xseg_1.onnx``, 256x256, DeepFaceLab via FaceFusion)
  separates visible face from everything else. Only non-face pixels that
  sit in front of the face become holes (hands, mics, cups, hair); see
  ``_occluder_allow``. The background around the face is not a hole, so
  the swap still paints the source's jaw and cheek line past your own
  outline. "Fit to my face outline" clips to the XSeg outline instead.
* BiSeNet face parser (``bisenet_resnet_18.onnx``, 512x512) labels face
  parts. Only the inside of the mouth (teeth, tongue) becomes a hole.

Neither model (nor xseg_2/xseg_3) treats a tongue stuck out past the lips as
anything but face, so that part of the tongue is still swapped over.

Both models run on the swap's own affine transform, so the mask is locked to
the swapped face (no landmark jitter). They run on worker threads while the
swap model runs, so most of their cost overlaps the swap itself.

The originals are rewritten once into GPU-friendly copies next to them:

* XSeg's ConvTranspose layers use asymmetric padding, which the CUDA EP
  rejects, so all six fell back to the CPU (about 15 ms per frame). Each one
  becomes a symmetric ConvTranspose plus a Slice that drops the extra row
  and column. The output matches to float noise and it runs in about 5 ms.
* BiSeNet returns three full-resolution 19-class logit maps (two are training
  heads). The copy keeps only the main head and adds an ArgMax + Cast, so a
  512x512 uint8 label map comes back instead of 60 MB of floats.
* Both copies take the raw uint8 BGR crop and normalize it on the GPU.
  BiSeNet's ImageNet normalization in numpy alone cost 5 ms per frame.

If a model is missing or fails, callers get ``None`` and fall back to the
plain geometric mask, so the swap itself never stops.
"""

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import cv2
import numpy as np

import modules.globals
from modules.paths import MODELS_DIR

XSEG_FILE = "xseg_1.onnx"
PARSER_FILE = "bisenet_resnet_18.onnx"
# Rewritten copies. Bump the suffix whenever a rewrite changes, so stale
# copies from an older version are never picked up.
_XSEG_RT_FILE = "xseg_1_rt.onnx"
_PARSER_RT_FILE = "bisenet_resnet_18_rt.onnx"

XSEG_SIZE = 256
PARSER_SIZE = 512
MASK_SIZE = 256  # resolution of the combined alpha handed to paste-back

# BiSeNet (CelebAMask-HQ) label for the inside of the mouth (teeth, tongue).
_INNER_MOUTH_LABEL = 11

_PARSER_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_PARSER_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_lock = threading.Lock()
_sessions = {}          # kind -> InferenceSession, or None after a failure
_loading = set()        # kinds being loaded on a background thread
_failed_logged = set()
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dlc-occluder")
_OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def _log_once(key: str, message: str) -> None:
    if key not in _failed_logged:
        _failed_logged.add(key)
        print(f"[DLC.FACE-OCCLUDER] {message}")


def model_path(kind: str) -> str:
    return os.path.join(MODELS_DIR, XSEG_FILE if kind == "xseg" else PARSER_FILE)


def model_present(kind: str) -> bool:
    path = model_path(kind)
    return os.path.isfile(path) and os.path.getsize(path) > 0


# --- one-time model rewrites -------------------------------------------------


def _is_fresh(derived: str, source: str) -> bool:
    return (
        os.path.isfile(derived)
        and os.path.getsize(derived) > 0
        and os.path.getmtime(derived) >= os.path.getmtime(source)
    )


def _save_atomic(model, path: str) -> None:
    import onnx

    tmp = path + ".tmp"
    onnx.save(model, tmp)
    os.replace(tmp, path)


def _uint8_image_input(graph, size: int, steps) -> None:
    """Replace the graph's float input with a uint8 [1, size, size, 3] BGR
    image. ``steps(image_name)`` returns (nodes, initializers) that turn the
    image into the old input tensor, which keeps its name, so the rest of the
    graph is untouched."""
    from onnx import TensorProto, helper

    old = graph.input[0].name
    nodes, inits = steps("image", old)
    graph.initializer.extend(inits)
    existing = list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes + existing)
    del graph.input[0]
    graph.input.insert(0, helper.make_tensor_value_info("image", TensorProto.UINT8, [1, size, size, 3]))


def _prepare_xseg(source: str) -> str:
    """Rewrite asymmetric-pad ConvTranspose layers so they run on the GPU,
    and take the uint8 BGR crop directly (XSeg wants BGR / 255, NHWC)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    target = os.path.join(os.path.dirname(source), _XSEG_RT_FILE)
    if _is_fresh(target, source):
        return target
    model = onnx.load(source)
    graph = model.graph
    nodes = []
    for node in graph.node:
        pads_attr = next((a for a in node.attribute if a.name == "pads"), None)
        if node.op_type == "ConvTranspose" and pads_attr is not None and list(pads_attr.ints) == [0, 0, 1, 1]:
            # pads (begin 0, end 1) == unpadded ConvTranspose cropped by one
            # row and column at the end.
            del pads_attr.ints[:]
            pads_attr.ints.extend([0, 0, 0, 0])
            out = node.output[0]
            full = out + "__full"
            node.output[0] = full
            nodes.append(node)
            names = [out + "__starts", out + "__ends", out + "__axes"]
            for name, value in zip(names, ([0, 0], [-1, -1], [2, 3])):
                graph.initializer.append(numpy_helper.from_array(np.array(value, dtype=np.int64), name))
            nodes.append(helper.make_node("Slice", [full] + names, [out], name=node.name + "__crop"))
        else:
            nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)

    def steps(image, out):
        scale = numpy_helper.from_array(np.array(1.0 / 255.0, dtype=np.float32), "image__scale")
        return [
            helper.make_node("Cast", [image], ["image__f"], to=TensorProto.FLOAT, name="image_cast"),
            helper.make_node("Mul", ["image__f", "image__scale"], [out], name="image_scale"),
        ], [scale]

    _uint8_image_input(graph, XSEG_SIZE, steps)
    onnx.checker.check_model(model)
    _save_atomic(model, target)
    return target


def _prepare_parser(source: str) -> str:
    """Keep only BiSeNet's main head, return argmax labels as uint8, and take
    the uint8 BGR crop directly (ImageNet-normalized RGB, NCHW, on the GPU)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    target = os.path.join(os.path.dirname(source), _PARSER_RT_FILE)
    if _is_fresh(target, source):
        return target
    model = onnx.load(source)
    graph = model.graph
    main = graph.output[0].name
    graph.node.append(helper.make_node("ArgMax", [main], ["labels_i64"], axis=1, keepdims=0, name="labels_argmax"))
    graph.node.append(helper.make_node("Cast", ["labels_i64"], ["labels"], to=TensorProto.UINT8, name="labels_cast"))
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info("labels", TensorProto.UINT8, ["batch", PARSER_SIZE, PARSER_SIZE]))
    # Drop the training heads: keep only nodes the new output depends on.
    needed = {"labels"}
    kept = []
    for node in reversed(list(graph.node)):
        if any(o in needed for o in node.output):
            kept.append(node)
            needed.update(i for i in node.input if i)
    kept.reverse()
    del graph.node[:]
    graph.node.extend(kept)
    used = {i for node in graph.node for i in node.input}
    inits = [init for init in graph.initializer if init.name in used]
    del graph.initializer[:]
    graph.initializer.extend(inits)

    def steps(image, out):
        consts = [
            numpy_helper.from_array(np.array([2, 1, 0], dtype=np.int64), "image__bgr2rgb"),
            numpy_helper.from_array((1.0 / (255.0 * _PARSER_STD)).astype(np.float32), "image__scale"),
            numpy_helper.from_array((-_PARSER_MEAN / _PARSER_STD).astype(np.float32), "image__offset"),
        ]
        return [
            helper.make_node("Cast", [image], ["image__f"], to=TensorProto.FLOAT, name="image_cast"),
            helper.make_node("Gather", ["image__f", "image__bgr2rgb"], ["image__rgb"], axis=3, name="image_rgb"),
            helper.make_node("Mul", ["image__rgb", "image__scale"], ["image__scaled"], name="image_scale"),
            helper.make_node("Add", ["image__scaled", "image__offset"], ["image__norm"], name="image_norm"),
            helper.make_node("Transpose", ["image__norm"], [out], perm=[0, 3, 1, 2], name="image_nchw"),
        ], consts

    _uint8_image_input(graph, PARSER_SIZE, steps)
    onnx.checker.check_model(model)
    _save_atomic(model, target)
    return target


# --- sessions ----------------------------------------------------------------


def _providers() -> list:
    providers = []
    for p in modules.globals.execution_providers or ["CPUExecutionProvider"]:
        if p == "CoreMLExecutionProvider":
            providers.append(p)
        elif p == "OpenVINOExecutionProvider":
            from modules.platform_info import OPENVINO_PROVIDER_CONFIG
            providers.append(OPENVINO_PROVIDER_CONFIG)
        else:
            providers.append(p)
    if "CPUExecutionProvider" not in providers:
        providers.append("CPUExecutionProvider")
    return providers


def _load(kind: str) -> None:
    import onnxruntime as ort

    try:
        source = model_path(kind)
        path = _prepare_xseg(source) if kind == "xseg" else _prepare_parser(source)
        options = ort.SessionOptions()
        options.log_severity_level = 3
        session = ort.InferenceSession(path, options, providers=_providers())
        # Warm up so the first live frame doesn't pay cuDNN autotuning.
        size = XSEG_SIZE if kind == "xseg" else PARSER_SIZE
        dummy = np.zeros((1, size, size, 3), dtype=np.uint8)
        session.run(None, {session.get_inputs()[0].name: dummy})
        with _lock:
            _sessions[kind] = session
        print(f"[DLC.FACE-OCCLUDER] {os.path.basename(source)} ready on {session.get_providers()[0]}")
    except Exception as e:  # missing onnx package, bad file, provider error...
        with _lock:
            _sessions[kind] = None
        _log_once(kind, f"Could not load {kind} mask model, using the plain mask: {e}")
    finally:
        with _lock:
            _loading.discard(kind)


def _session(kind: str):
    """Return the session if loaded. Otherwise start loading it in the
    background and return None, so a live frame never waits on a load."""
    with _lock:
        if kind in _sessions:
            return _sessions[kind]
        if kind in _loading or not model_present(kind):
            return None
        _loading.add(kind)
    threading.Thread(target=_load, args=(kind,), name=f"dlc-load-{kind}", daemon=True).start()
    return None


def prewarm() -> None:
    """Start loading the models the current settings need."""
    if _wants_xseg():
        _session("xseg")
    if getattr(modules.globals, "real_mouth", False):
        _session("parser")


def _wants_xseg() -> bool:
    return bool(getattr(modules.globals, "occlusion_mask", False)
                or getattr(modules.globals, "fit_face_outline", False))


# --- masks -------------------------------------------------------------------


def _soften(mask: np.ndarray, sigma: float) -> np.ndarray:
    """FaceFusion-style edge: blur, then keep only the inner half of the
    ramp, so the fade lies inside the kept region and never spills the
    swapped face onto a hand or the tongue."""
    mask = cv2.GaussianBlur(mask, (0, 0), sigma)
    return (np.clip(mask, 0.5, 1.0) - 0.5) * 2.0


def _scaled(M: np.ndarray, size: int, base: int) -> np.ndarray:
    return (M * (size / float(base))).astype(np.float32)


# Where a face sits in the swap's aligned crop (128 px space): the median
# 106-point face contour of 119 faces, with a forehead cap just above the
# brows, shrunk 10% / 5% so it stays inside most real outlines. Unlike the
# visible-face outline it doesn't move when a hand covers half the face.
_FACE_POLY = np.array([
    [99.2, 66.1], [98.7, 71.5], [97.5, 82.3], [96.6, 87.5], [95.2, 92.9], [93.0, 97.9],
    [90.5, 102.8], [87.8, 107.0], [83.8, 111.0], [79.7, 114.4], [75.3, 116.9], [69.8, 118.8],
    [63.8, 119.5], [57.9, 119.1], [52.7, 117.4], [47.7, 114.7], [42.9, 111.2], [39.2, 107.6],
    [35.7, 103.8], [33.0, 99.0], [30.8, 93.9], [29.4, 88.5], [28.6, 82.9], [27.0, 71.9],
    [26.5, 66.6], [26.4, 61.2], [26.4, 55.5], [27.0, 49.9], [30.6, 40.2], [42.4, 35.0],
    [62.9, 32.9], [84.4, 35.0], [96.2, 40.2], [98.1, 49.4], [98.8, 55.2], [99.0, 60.7],
], dtype=np.float64)
# An object counts once this much of it sits deep inside the face (seed
# zone: the shape shrunk to 78%), about two fingers' worth. Smaller specks
# there are usually shadows the occluder misreads.
_SEED_AREA = 0.01
_SEED_SCALE = 0.78
# From a seed the object is followed through connected non-face pixels in
# the shape shrunk to 90%, ignoring strips thinner than ~a finger (the
# background between a narrow or turned face and the shape), and then
# extended up to 12% of the crop past that into non-face pixels, so a hand
# reaching past the jaw is kept without trimming the rest of the outline.
_GROW_SCALE = 0.90
_THICK_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ((int(MASK_SIZE * 0.043) | 1),) * 2)
_REACH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ((int(MASK_SIZE * 0.12) | 1),) * 2)
_zones = None


def _face_zones():
    """(seed zone, grow zone) masks at MASK_SIZE, cached."""
    global _zones
    if _zones is None:
        center = _FACE_POLY.mean(axis=0)
        zones = []
        for scale in (_SEED_SCALE, _GROW_SCALE):
            pts = (_FACE_POLY - center) * scale + center
            zone = np.zeros((MASK_SIZE, MASK_SIZE), dtype=np.uint8)
            cv2.fillConvexPoly(zone, np.round(pts * MASK_SIZE / 128.0).astype(np.int32), 1)
            zones.append(zone)
        _zones = tuple(zones)
    return _zones


def _occluder_allow(face: np.ndarray) -> Optional[np.ndarray]:
    """Holes for things in front of the face, never for the background
    around it, so the swap keeps the source's jaw and cheek line.

    1. Non-face pixels inside the convex hull of the visible face: a hand or
       mic cutting into the face leaves a dent the hull spans.
    2. Objects deep inside the usual face area (``_FACE_POLY``), followed
       outward, for a hand covering so much of the face that the visible
       outline no longer surrounds it.
    """
    binary = (face > 0.5).astype(np.uint8)
    nonface = 1 - binary
    holes = np.zeros_like(binary)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    # Every sizeable face piece counts: a hand across the nose can split the
    # visible face in two.
    min_area = 0.005 * binary.size
    pieces = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    if pieces:
        visible = np.isin(labels, pieces).astype(np.uint8)
        contours, _ = cv2.findContours(visible, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        region = np.zeros_like(visible)
        cv2.fillConvexPoly(region, cv2.convexHull(np.vstack(contours)), 1)
        holes = cv2.morphologyEx(region & nonface, cv2.MORPH_OPEN, _OPEN_KERNEL)

    seed_zone, grow_zone = _face_zones()
    count, labels, stats, _ = cv2.connectedComponentsWithStats(nonface & seed_zone, connectivity=8)
    big = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= _SEED_AREA * nonface.size]
    if big:
        seeds = np.isin(labels, big).astype(np.uint8)
        thick = cv2.morphologyEx(nonface & grow_zone, cv2.MORPH_OPEN, _THICK_KERNEL) | seeds
        _, parts = cv2.connectedComponents(thick, connectivity=8)
        touched = np.unique(parts[seeds > 0])
        grown = np.isin(parts, touched[touched > 0]).astype(np.uint8) | seeds
        holes |= grown | (cv2.dilate(grown, _REACH_KERNEL) & nonface)

    if not holes.any():
        return None
    return _soften(1.0 - holes.astype(np.float32), MASK_SIZE * 0.022)


def _run_xseg(session, frame: np.ndarray, M: np.ndarray, base: int,
              holes: bool, outline: bool) -> Optional[np.ndarray]:
    crop = cv2.warpAffine(frame, _scaled(M, XSEG_SIZE, base), (XSEG_SIZE, XSEG_SIZE),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = session.run(None, {"image": crop[np.newaxis]})[0]
    face = np.clip(out.reshape(XSEG_SIZE, XSEG_SIZE), 0.0, 1.0).astype(np.float32)
    if XSEG_SIZE != MASK_SIZE:
        face = cv2.resize(face, (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_AREA)
    if outline:
        # Clip to the real face outline. That removes anything in front of
        # the face too, so the hole pass isn't needed.
        return _soften(face, MASK_SIZE * 0.022)
    return _occluder_allow(face) if holes else None


def _run_parser(session, frame: np.ndarray, M: np.ndarray, base: int) -> Optional[np.ndarray]:
    crop = cv2.warpAffine(frame, _scaled(M, PARSER_SIZE, base), (PARSER_SIZE, PARSER_SIZE),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    labels = session.run(None, {"image": crop[np.newaxis]})[0][0]
    inner = labels == _INNER_MOUTH_LABEL
    if not inner.any():
        return None
    inner = cv2.resize(inner.astype(np.float32), (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_AREA)
    return _soften(1.0 - inner, MASK_SIZE * 0.015)


class MaskJob:
    """Masks for one face, computed on worker threads. Call ``result()``
    after the swap model has run. It returns a MASK_SIZE x MASK_SIZE uint8
    "allow" mask in the aligned space of ``M`` (scaled from ``base``): 255
    where the swap may paint, lower in the holes. The caller multiplies it
    into its usual template. None means no holes this frame."""

    def __init__(self, futures):
        self._futures = futures

    def result(self) -> Optional[np.ndarray]:
        masks, error = [], None
        for future in self._futures:  # wait for all: they read the frame
            try:
                masks.append(future.result())
            except Exception as e:
                error = e
        if error is not None:
            _log_once("run", f"Mask model failed, using the plain mask: {error}")
            return None
        masks = [m for m in masks if m is not None]
        if not masks:
            return None
        allow = masks[0]
        for mask in masks[1:]:
            allow = np.minimum(allow, mask)
        return (allow * 255.0 + 0.5).astype(np.uint8)


class _Done:
    """Already-finished stand-in for a Future (DirectML runs inline)."""

    def __init__(self, fn, *args):
        self._value = self._error = None
        try:
            self._value = fn(*args)
        except Exception as e:
            self._error = e

    def result(self):
        if self._error is not None:
            raise self._error
        return self._value


def start(frame: np.ndarray, M: np.ndarray, base: int) -> Optional[MaskJob]:
    """Start the enabled mask models for the face aligned by ``M``.

    ``frame`` must not be modified until ``result()`` returns. Returns None
    when no mask model is enabled and loaded, so the caller keeps its plain
    geometric mask.
    """
    jobs = []
    if _wants_xseg():
        session = _session("xseg")
        if session is not None:
            jobs.append((_run_xseg, session, (
                bool(getattr(modules.globals, "occlusion_mask", False)),
                bool(getattr(modules.globals, "fit_face_outline", False)),
            )))
    if getattr(modules.globals, "real_mouth", False):
        session = _session("parser")
        if session is not None:
            jobs.append((_run_parser, session, ()))
    if not jobs:
        return None
    if any("DmlExecutionProvider" in str(p) for p in modules.globals.execution_providers):
        # DirectML shares one device queue that the swapper guards with a
        # lock: run here under the same lock instead of in parallel.
        with modules.globals.dml_lock:
            return MaskJob([_Done(fn, session, frame, M, base, *extra) for fn, session, extra in jobs])
    return MaskJob([_executor.submit(fn, session, frame, M, base, *extra) for fn, session, extra in jobs])
