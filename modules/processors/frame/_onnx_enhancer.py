"""Shared ONNX-based face enhancement utilities for GPEN-BFR models.

Provides session creation, pre/post processing, and the core
enhance-face-via-ONNX pipeline.
"""

import os
import platform
import threading
from typing import Any

import cv2
import numpy as np
import onnxruntime

import modules.globals
from modules.face_analyser import get_many_faces, get_one_face
from modules.platform_info import OPENVINO_PROVIDER_CONFIG

IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"

# Limit concurrent ONNX calls to avoid VRAM exhaustion on multi-face frames
THREAD_SEMAPHORE = threading.Semaphore(min(max(1, (os.cpu_count() or 1)), 8))


def build_provider_config(providers=None):
    """Wrap raw provider name strings with optimised CUDA / CoreML options.

    Providers that are already ``(name, options_dict)`` tuples are passed
    through unchanged.  Non-CUDA providers are left as bare strings.
    """
    if providers is None:
        providers = modules.globals.execution_providers

    config = []
    for p in providers:
        if isinstance(p, tuple):
            # Already configured – pass through
            config.append(p)
        elif p == "CUDAExecutionProvider":
            # Use bare provider — ONNX Runtime's defaults are fastest on
            # modern GPUs (Blackwell/sm_120).  Custom options like
            # EXHAUSTIVE cudnn_conv_algo_search hurt performance on these
            # architectures.
            config.append(p)
        elif p == "CoreMLExecutionProvider" and IS_APPLE_SILICON:
            config.append((
                "CoreMLExecutionProvider",
                {
                    "ModelFormat": "MLProgram",
                    "MLComputeUnits": "ALL",
                    "AllowLowPrecisionAccumulationOnGPU": 1,
                },
            ))
        elif p == "OpenVINOExecutionProvider":
            # AUTO lets OpenVINO select the best device
            config.append(OPENVINO_PROVIDER_CONFIG)
        else:
            config.append(p)
    return config


def run_inference(session: onnxruntime.InferenceSession,
                  input_name: str,
                  input_tensor: "np.ndarray") -> "np.ndarray":
    """Run ONNX inference, using IO binding when a CUDA session is active.

    IO binding avoids redundant host↔device copies by transferring the
    input tensor directly to GPU memory and letting ONNX Runtime allocate
    the output on the device.  Falls back to the standard ``session.run``
    path for non-CUDA providers or if binding fails.
    """
    if "CUDAExecutionProvider" in session.get_providers():
        # Never overlap a CUDA graph recording (modules/cuda_graph.py).
        from modules.cuda_graph import GPU_LOCK

        with GPU_LOCK.shared():
            return _run_cuda(session, input_name, input_tensor)
    return session.run(None, {input_name: input_tensor})[0]


def _run_cuda(session, input_name: str, input_tensor: "np.ndarray") -> "np.ndarray":
    try:
        io_binding = session.io_binding()

        # Input: numpy → GPU
        ort_input = onnxruntime.OrtValue.ortvalue_from_numpy(
            input_tensor, "cuda", 0,
        )
        io_binding.bind_ortvalue_input(input_name, ort_input)

        # Output: allocate on GPU (avoids a CPU-side allocation)
        output_name = session.get_outputs()[0].name
        io_binding.bind_output(output_name, "cuda", 0)

        session.run_with_iobinding(io_binding)

        return io_binding.get_outputs()[0].numpy()
    except Exception:
        # Fall back to standard path (e.g. ORT version mismatch,
        # unsupported op, or VRAM pressure)
        return session.run(None, {input_name: input_tensor})[0]


def create_onnx_session(model_path: str) -> onnxruntime.InferenceSession:
    """Create an ONNX Runtime session with optimised provider config.

    On Apple Silicon, applies CoreML graph optimizations (Pad decomposition,
    Shape/Gather folding, Split decomposition) to reduce CPU↔ANE partition
    boundaries.
    """
    if IS_APPLE_SILICON:
        from modules.onnx_optimize import optimize_for_coreml
        # Infer input shape from the model for Shape/Gather folding
        try:
            import onnx
            m = onnx.load(model_path)
            inp = m.graph.input[0]
            dims = inp.type.tensor_type.shape.dim
            shape = tuple(d.dim_value for d in dims if d.dim_value > 0)
            input_shape = shape if len(shape) == 4 else None
        except Exception:
            input_shape = None
        model_path = optimize_for_coreml(model_path, input_shape=input_shape)

    providers = build_provider_config()
    session_options = onnxruntime.SessionOptions()
    session_options.graph_optimization_level = (
        onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    from modules.cuda_graph import GPU_LOCK, cuda_selected

    if cuda_selected(providers):
        # Loading must not overlap a CUDA graph recording on another thread
        # (modules/cuda_graph.py). Beside normal runs it's safe, so live mode
        # goes on meanwhile.
        with GPU_LOCK.shared():
            return onnxruntime.InferenceSession(
                model_path, sess_options=session_options, providers=providers,
            )
    return onnxruntime.InferenceSession(
        model_path, sess_options=session_options, providers=providers,
    )


def warmup_session(session: onnxruntime.InferenceSession) -> None:
    """Run a dummy inference pass to trigger JIT / compile caching."""
    try:
        input_feed = {
            inp.name: np.zeros(
                [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape],
                dtype=np.float32,
            )
            for inp in session.get_inputs()
        }
        from modules.cuda_graph import GPU_LOCK

        with GPU_LOCK.shared():
            session.run(None, input_feed)
    except Exception as e:
        print(f"ONNX enhancer warmup skipped (non-fatal): {e}")


def preprocess_face(face_img: np.ndarray, input_size: int) -> np.ndarray:
    """Resize, normalize, and convert a BGR face crop to ONNX input blob.

    GPEN-BFR expects [1, 3, H, W] float32 in RGB, normalized to [-1, 1].
    """
    resized = cv2.resize(face_img, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    blob = rgb.astype(np.float32) / 255.0 * 2.0 - 1.0
    blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]
    return blob


def postprocess_face(output: np.ndarray) -> np.ndarray:
    """Convert ONNX output [1, 3, H, W] float32 back to BGR uint8 image."""
    img = output[0].transpose(1, 2, 0)
    img = ((img + 1.0) / 2.0 * 255.0)
    img = np.clip(img, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img


def _get_face_affine(face: Any, input_size: int):
    """Compute affine transform to align a face to GPEN input space.

    Returns (M, inv_M) — forward and inverse affine matrices.
    """
    template = np.array([
        [0.31556875, 0.4615741],
        [0.68262291, 0.4615741],
        [0.50009375, 0.6405054],
        [0.34947187, 0.8246919],
        [0.65343645, 0.8246919],
    ], dtype=np.float32) * input_size

    landmarks = None
    if hasattr(face, "kps") and face.kps is not None:
        landmarks = face.kps.astype(np.float32)
    elif hasattr(face, "landmark_2d_106") and face.landmark_2d_106 is not None:
        lm106 = face.landmark_2d_106
        landmarks = np.array([
            lm106[38],  # left eye
            lm106[88],  # right eye
            lm106[86],  # nose tip
            lm106[52],  # left mouth
            lm106[61],  # right mouth
        ], dtype=np.float32)

    if landmarks is None or len(landmarks) < 5:
        return None, None

    M = cv2.estimateAffinePartial2D(landmarks, template, method=cv2.LMEDS)[0]
    if M is None:
        return None, None
    inv_M = cv2.invertAffineTransform(M)
    return M, inv_M


def faces_to_enhance(frame: np.ndarray, detected_faces=None) -> list:
    """The faces an enhancer works on: all of them when every face (or each
    mapped one) is swapped, else only the leftmost, the one the swapper picks.

    ``detected_faces``: the faces already found in this frame ([] = none).
    None looks for them here.
    """
    if detected_faces is None:
        detected_faces = get_many_faces(frame) or []
    if modules.globals.many_faces or modules.globals.map_faces or len(detected_faces) < 2:
        return list(detected_faces)
    return [get_one_face(frame, detected_faces)]


_blend_masks: dict = {}


def _blend_mask(size: int) -> np.ndarray:
    """Opaque square with feathered edges (uint8), cached per size."""
    mask = _blend_masks.get(size)
    if mask is None:
        mask = np.ones((size, size), dtype=np.float32)
        border = max(1, size // 16)
        ramp = np.linspace(0, 1, border, dtype=np.float32)
        mask[:border, :] = ramp[:, np.newaxis]
        mask[-border:, :] = ramp[::-1, np.newaxis]
        mask[:, :border] = np.minimum(mask[:, :border], ramp[np.newaxis, :])
        mask[:, -border:] = np.minimum(mask[:, -border:], ramp[np.newaxis, ::-1])
        mask = np.round(mask * 255.0).astype(np.uint8)
        _blend_masks[size] = mask
    return mask


def enhance_face_onnx(
    frame: np.ndarray,
    face: Any,
    session: onnxruntime.InferenceSession,
    input_size: int,
) -> np.ndarray:
    """Enhance a single face in the frame using an ONNX face restoration
    model. Changes ``frame`` in place and returns it."""
    M, inv_M = _get_face_affine(face, input_size)
    if M is None:
        return frame

    face_crop = cv2.warpAffine(
        frame, M, (input_size, input_size),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )

    blob = preprocess_face(face_crop, input_size)
    with THREAD_SEMAPHORE:
        input_name = session.get_inputs()[0].name
        output = run_inference(session, input_name, blob)
    enhanced = postprocess_face(output)

    # Blend only the part of the frame the face covers. Doing the whole
    # frame took 95 ms per face at 1080p, more than the model itself.
    h, w = frame.shape[:2]
    corners = np.array([[0, 0], [input_size, 0], [input_size, input_size], [0, input_size]],
                       dtype=np.float64)
    reach = corners @ inv_M[:, :2].T + inv_M[:, 2]
    x1, y1 = np.maximum(np.floor(reach.min(axis=0)).astype(int) - 1, 0)
    x2, y2 = np.minimum(np.ceil(reach.max(axis=0)).astype(int) + 2, (w, h))
    if x2 <= x1 or y2 <= y1:
        return frame
    to_crop = inv_M.copy()
    to_crop[:, 2] -= (x1, y1)
    size = (int(x2 - x1), int(y2 - y1))
    warped = cv2.warpAffine(enhanced, to_crop, size, flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
    alpha = cv2.warpAffine(_blend_mask(input_size), to_crop, size,
                           flags=cv2.INTER_LINEAR, borderValue=0)
    alpha = cv2.merge([alpha, alpha, alpha])
    region = frame[y1:y2, x1:x2]
    frame[y1:y2, x1:x2] = cv2.add(
        cv2.multiply(warped, alpha, scale=1.0 / 255.0),
        cv2.multiply(region, 255 - alpha, scale=1.0 / 255.0),
    )
    return frame
