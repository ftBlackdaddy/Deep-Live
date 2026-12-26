import contextlib
import os
import shutil
from typing import Any
import cv2
import insightface
import threading
import numpy as np

import modules.globals
from modules import file_job, imread_unicode, imwrite_unicode
from tqdm import tqdm
from modules.typing import Frame
from modules.cluster_analysis import find_cluster_centroids, find_closest_centroid
from modules.utilities import get_temp_directory_path, create_temp, extract_frames, clean_temp, get_temp_frame_paths, output_fps
from pathlib import Path

FACE_ANALYSER = None
FACE_ANALYSER_LOCK = threading.Lock()


def _current_det_size() -> tuple:
    s = int(getattr(modules.globals, 'det_size', modules.globals.DEFAULT_DET_SIZE))
    return (s, s)


def reset_face_analyser() -> None:
    """Force re-init on next get_face_analyser() call.

    Called when det_size changes — insightface FaceAnalysis fixes its
    detection input shape at prepare() time, so a new size requires a
    fresh prepare() call.
    """
    global FACE_ANALYSER
    with FACE_ANALYSER_LOCK:
        FACE_ANALYSER = None


def get_face_analyser() -> Any:
    """Get face analyser with thread-safe initialization."""
    global FACE_ANALYSER

    # Snapshot the global so a concurrent reset_face_analyser() (e.g. a
    # det_size change from the UI thread mid-Live) can't null it between our
    # check and the return.
    analyser = FACE_ANALYSER
    if analyser is None:
        with FACE_ANALYSER_LOCK:
            # Double-check after acquiring lock
            if FACE_ANALYSER is None:
                from modules.processors.frame._onnx_enhancer import (
                    build_provider_config,
                )
                from modules.model_downloader import ensure_insightface_pack

                from modules import cuda_graph

                ensure_insightface_pack('buffalo_l')
                providers = build_provider_config()
                # Loading allocates GPU memory: keep it clear of a CUDA graph
                # recording on another thread (see modules/cuda_graph.py).
                with cuda_graph.GPU_LOCK.exclusive():
                    analyser = insightface.app.FaceAnalysis(
                        name='buffalo_l',
                        providers=providers,
                        allowed_modules=['detection', 'recognition', 'landmark_2d_106']
                    )
                    det_size = _current_det_size()
                    analyser.prepare(ctx_id=0, det_size=det_size)
                    _optimize_det_model(analyser, providers, det_size)
                _attach_det_graph(analyser, providers, det_size)
                _lock_plain_sessions(analyser, providers)
                # Publish only after prepare()/optimize() complete, so a
                # lock-free reader can never observe a half-built analyser
                # (insightface fixes det shape at prepare() time).
                FACE_ANALYSER = analyser
            else:
                analyser = FACE_ANALYSER
    return analyser


def _optimize_det_model(fa: Any, providers, det_size: tuple) -> None:
    """Replace the detection model's ONNX session with a CoreML-optimized one.

    Folds dynamic Shape→Gather chains into constants (the input size is
    fixed at det_size), eliminating CPU↔ANE partition boundaries in the
    RetinaFace FPN upsampling path.  21ms → 4ms on M3 Max.
    """
    from modules.onnx_optimize import optimize_for_coreml, IS_APPLE_SILICON
    if not IS_APPLE_SILICON:
        return

    det_model = fa.det_model
    model_path = getattr(det_model, 'model_file', None)
    if model_path is None or not os.path.exists(model_path):
        return

    ds = det_size
    input_shape = (1, 3, ds[1], ds[0])
    optimized_path = optimize_for_coreml(model_path, input_shape=input_shape)
    if optimized_path == model_path:
        return

    import onnxruntime
    session_options = onnxruntime.SessionOptions()
    session_options.graph_optimization_level = (
        onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    # Route detection to GPU shader cores (CPUAndGPU) instead of ANE.
    # This lets detection run concurrently with the swap model on the
    # ANE, overlapping the two inference calls.  Detection is fast
    # enough on GPU (~4ms) and this frees ANE for the heavier swap.
    det_providers = []
    for p in providers:
        name = p[0] if isinstance(p, tuple) else p
        if name == "CoreMLExecutionProvider":
            det_providers.append((
                "CoreMLExecutionProvider",
                {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"},
            ))
        else:
            det_providers.append(p)

    det_model.session = onnxruntime.InferenceSession(
        optimized_path, sess_options=session_options, providers=det_providers,
    )


def _attach_det_graph(fa: Any, providers, det_size: tuple) -> None:
    """Replay the detector as a CUDA graph (modules/cuda_graph.py).

    insightface always feeds it a 1x3xHxW blob at det_size, so the shape is
    fixed until det_size changes, which builds a new analyser anyway. With a
    game in front this took detection from 19 ms to 11 ms. Other shapes and
    other providers use the plain session, which stays loaded (17 MB)."""
    from modules import cuda_graph

    if not cuda_graph.cuda_selected(providers):
        return
    det_model = fa.det_model
    model_path = getattr(det_model, "model_file", None)
    input_name = getattr(det_model, "input_name", None)
    if not model_path or not input_name or not os.path.exists(model_path):
        return
    if isinstance(det_model.session, cuda_graph.SessionAdapter):
        return
    width, height = det_size
    feeds = {input_name: np.zeros((1, 3, height, width), dtype=np.float32)}
    graph = cuda_graph.create(model_path, feeds, label="face detector")
    if graph is not None:
        det_model.session = cuda_graph.SessionAdapter(graph, underlying=det_model.session)


def _lock_plain_sessions(fa: Any, providers) -> None:
    """Make the analyser's plain CUDA sessions (recognition, landmarks, and
    the detector if it has no graph) wait for any CUDA graph recording, so
    one never breaks the other (modules/cuda_graph.py)."""
    from modules import cuda_graph

    if not cuda_graph.cuda_selected(providers):
        return
    for model in getattr(fa, "models", {}).values():
        session = getattr(model, "session", None)
        if session is None or isinstance(session, (cuda_graph.SessionAdapter, cuda_graph.LockedSession)):
            continue
        model.session = cuda_graph.LockedSession(session)


def masking_needs_landmarks() -> bool:
    """The mouth mask and the forehead mask are placed by the face's 106
    landmarks, which plain detection doesn't find."""
    return bool(getattr(modules.globals, "mouth_mask", False)
                or getattr(modules.globals, "forehead_height", 1.0) < 1.0)


def _needs_landmark() -> bool:
    """Check whether any active feature requires 106-point landmarks.

    Landmarks are needed by face enhancers and by the mouth and forehead
    masks, but not by the face swapper alone.
    """
    if masking_needs_landmarks():
        return True
    processors = getattr(modules.globals, "frame_processors", [])
    return any(p in processors for p in
               ("face_enhancer", "face_enhancer_gpen256", "face_enhancer_gpen512"))


def _is_dml() -> bool:
    return any("DmlExecutionProvider" in p for p in modules.globals.execution_providers)


def _analyse_faces(frame: Frame) -> list:
    """Run face detection, then recognition (and optionally landmark).

    Replaces InsightFace's ``FaceAnalysis.get()`` to skip the
    landmark_2d_106 model when only face_swapper is active (saves ~1ms
    per face and avoids an unnecessary ONNX session call).
    """
    fa = get_face_analyser()

    bboxes, kpss = fa.det_model.detect(frame, max_num=0, metric="default")
    if bboxes.shape[0] == 0:
        return []

    need_landmark = _needs_landmark()
    rec_model = fa.models.get("recognition")
    lmk_model = fa.models.get("landmark_2d_106") if need_landmark else None

    from insightface.app.common import Face

    faces = []
    for i in range(bboxes.shape[0]):
        face = Face(bbox=bboxes[i, 0:4],
                    kps=kpss[i] if kpss is not None else None,
                    det_score=bboxes[i, 4])
        if rec_model is not None:
            rec_model.get(frame, face)
        if lmk_model is not None:
            lmk_model.get(frame, face)
        faces.append(face)

    return faces


def get_one_face(frame: Frame, faces: Any = None) -> Any:
    if faces is None:
        if _is_dml():
            with modules.globals.dml_lock:
                faces = _analyse_faces(frame)
        else:
            faces = _analyse_faces(frame)
    try:
        return min(faces, key=lambda x: x.bbox[0])
    except ValueError:
        return None


def get_many_faces(frame: Frame) -> Any:
    try:
        if _is_dml():
            with modules.globals.dml_lock:
                return _analyse_faces(frame)
        else:
            return _analyse_faces(frame)
    except IndexError:
        return None

def detect_one_face_fast(frame: Frame) -> Any:
    """Detection-only — skips landmark and recognition models.

    Returns a Face with bbox, kps, det_score (enough for face swap).
    ~10ms vs ~16ms for full get_one_face() at 1080p.
    """
    from insightface.app.common import Face
    fa = get_face_analyser()
    bboxes, kpss = fa.det_model.detect(frame, max_num=0, metric='default')
    if bboxes.shape[0] == 0:
        return None
    idx = int(bboxes[:, 0].argmin())
    return Face(bbox=bboxes[idx, :4], kps=kpss[idx], det_score=bboxes[idx, 4])


def detect_many_faces_fast(frame: Frame) -> Any:
    """Detection-only multi-face — skips landmark and recognition."""
    from insightface.app.common import Face
    fa = get_face_analyser()
    bboxes, kpss = fa.det_model.detect(frame, max_num=0, metric='default')
    if bboxes.shape[0] == 0:
        return None
    return [Face(bbox=bboxes[i, :4], kps=kpss[i], det_score=bboxes[i, 4])
            for i in range(bboxes.shape[0])]


def find_faces(frame: Frame) -> list:
    """Every face in the frame, left to right, with what swapping needs: box,
    key points and, while a mask uses them, landmarks. It skips the
    recognition model, which only face mapping needs."""
    with modules.globals.dml_lock if _is_dml() else contextlib.nullcontext():
        faces = detect_many_faces_fast(frame) or []
        if faces and masking_needs_landmarks():
            ensure_landmarks(frame, faces)
    return sorted(faces, key=lambda face: face.bbox[0])


def small_gray(frame: Frame) -> Frame:
    """A small gray copy of a frame, for follow_face."""
    scale = min(1.0, 480 / max(frame.shape[:2]))
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def follow_face(face: Any, before: Frame, now: Frame, scale: float) -> Any:
    """The face, moved the way the picture moved there between two frames, or
    None if that isn't clear (a hand passing by, a blur, another scene).

    ``before`` and ``now`` are small_gray() copies, ``scale`` is their size
    compared to the frames. In a 1080p recording with fast head turns this was
    typically 2 pixels off a new detection, where the old position was 20 off.
    It takes 0.3 ms, a detection 5 ms or, without a graphics card, 100."""
    if before.shape != now.shape:
        return None
    box = np.asarray(face.bbox, dtype=np.float32).reshape(2, 2)
    across, down = np.meshgrid(np.linspace(0.15, 0.85, 8), np.linspace(0.15, 0.9, 8))
    spread = np.dstack([across, down]).reshape(-1, 1, 2)
    points = np.float32((box[0] + spread * (box[1] - box[0])) * scale)
    moved, found, _error = cv2.calcOpticalFlowPyrLK(before, now, points, None, winSize=(15, 15), maxLevel=3)
    found = found.ravel() == 1
    enough = len(points) // 2
    if found.sum() < enough:
        return None
    motion, agree = cv2.estimateAffinePartial2D(
        points[found], moved[found], method=cv2.RANSAC, ransacReprojThreshold=1.5)
    if motion is None or agree.sum() < enough:
        return None

    def move(places) -> np.ndarray:
        return cv2.transform(np.float32(places)[None] * scale, motion)[0] / scale

    center = move(box.mean(axis=0, keepdims=True))[0]
    half = (box[1] - box[0]) / 2 * float(np.hypot(motion[0, 0], motion[1, 0]))
    fields = {"bbox": np.concatenate([center - half, center + half]), "kps": move(face.kps)}
    if getattr(face, "landmark_2d_106", None) is not None:
        fields["landmark_2d_106"] = move(face.landmark_2d_106)
    if getattr(face, "det_score", None) is not None:
        fields["det_score"] = face.det_score
    return type(face)(**fields)


def ensure_landmarks(frame: Frame, faces: Any) -> None:
    """Run the 2d106 landmark model in-place on faces that lack it.

    The fast webcam path (detect_one_face_fast / detect_many_faces_fast)
    produces detection-only Face objects with no ``landmark_2d_106``.
    Mouth masking needs those landmarks, so add them on demand only when
    the feature is active — keeping the fast path fast otherwise.
    """
    if faces is None:
        return
    if not isinstance(faces, (list, tuple)):
        faces = [faces]

    fa = get_face_analyser()
    lmk_model = fa.models.get("landmark_2d_106")
    if lmk_model is None:
        return

    for face in faces:
        if face is None:
            continue
        # insightface Face is a dict; missing keys raise AttributeError,
        # so getattr(..., None) is the safe presence check.
        if getattr(face, "landmark_2d_106", None) is None:
            try:
                lmk_model.get(frame, face)
            except Exception as e:  # pragma: no cover - never break the swap
                print(f"Error computing 2d106 landmarks: {e}")


def has_valid_map() -> bool:
    for map in modules.globals.source_target_map:
        if "source" in map and "target" in map:
            return True
    return False

def default_source_face() -> Any:
    for map in modules.globals.source_target_map:
        if "source" in map:
            return map['source']['face']
    return None

def simplify_maps() -> Any:
    centroids = []
    faces = []
    for map in modules.globals.source_target_map:
        if "source" in map and "target" in map:
            centroids.append(map['target']['face'].normed_embedding)
            faces.append(map['source']['face'])

    modules.globals.simple_map = {'source_faces': faces, 'target_embeddings': centroids}
    return None

def add_blank_map() -> Any:
    try:
        max_id = -1
        if len(modules.globals.source_target_map) > 0:
            max_id = max(modules.globals.source_target_map, key=lambda x: x['id'])['id']

        modules.globals.source_target_map.append({
                'id' : max_id + 1
                })
    except ValueError:
        return None
    
def crop_face(frame: Frame, face: Any) -> Any:
    """The picture inside a face's box, or None if there is none. The box can
    reach past the edge of the frame, and a negative index would then cut out
    the wrong part."""
    if frame is None or face is None:
        return None
    height, width = frame.shape[:2]
    x_min, y_min, x_max, y_max = (int(value) for value in face['bbox'])
    x_min, y_min = max(0, x_min), max(0, y_min)
    x_max, y_max = min(width, x_max), min(height, y_max)
    if x_max <= x_min or y_max <= y_min:
        return None
    return frame[y_min:y_max, x_min:x_max]


def get_unique_faces_from_target_image() -> Any:
    try:
        modules.globals.source_target_map = []
        target_frame = imread_unicode(modules.globals.target_path)
        if target_frame is None:
            return None
        for face in get_many_faces(target_frame) or []:
            picture = crop_face(target_frame, face)
            if picture is None:
                continue
            modules.globals.source_target_map.append({
                'id' : len(modules.globals.source_target_map),
                'target' : {'cv2' : picture, 'face' : face}
                })
    except ValueError:
        return None
    
    
def get_unique_faces_from_target_video() -> Any:
    """Find the people in the target video for the mapper. Slow: it looks at
    every frame. Raises file_job.Cancelled if the user cancels."""
    try:
        return _map_target_video()
    finally:
        # Every frame as a PNG takes a lot of space, and start() makes them again.
        clean_temp(modules.globals.target_path)


def _map_target_video() -> Any:
    try:
        modules.globals.source_target_map = []
        frame_face_embeddings = []
        face_embeddings = []
    
        print('Creating temp resources...')
        clean_temp(modules.globals.target_path)
        create_temp(modules.globals.target_path)
        print('Extracting frames...')
        # start() extracts at this rate again, so that a frame's file name
        # means the same picture there.
        modules.globals.mapped_fps = output_fps(modules.globals.target_path)
        if extract_frames(modules.globals.target_path, modules.globals.mapped_fps) is False:
            raise RuntimeError("could not extract the video's frames. Is the disk full? (see the log)")

        temp_frame_paths = get_temp_frame_paths(modules.globals.target_path)

        for i, temp_frame_path in enumerate(tqdm(temp_frame_paths, desc="Extracting face embeddings from frames")):
            file_job.check()
            file_job.report(i, len(temp_frame_paths))
            temp_frame = imread_unicode(temp_frame_path)
            many_faces = get_many_faces(temp_frame) if temp_frame is not None else None
            if many_faces is None:
                continue

            for face in many_faces:
                face_embeddings.append(face.normed_embedding)
            
            frame_face_embeddings.append({'frame': i, 'faces': many_faces, 'location': temp_frame_path})

        centroids = find_cluster_centroids(face_embeddings)

        for frame in frame_face_embeddings:
            for face in frame['faces']:
                closest_centroid_index, _ = find_closest_centroid(centroids, face.normed_embedding)
                face['target_centroid'] = closest_centroid_index

        for i in range(len(centroids)):
            modules.globals.source_target_map.append({
                'id' : i
            })

            temp = []
            for frame in tqdm(frame_face_embeddings, desc=f"Mapping frame embeddings to centroids-{i}"):
                temp.append({'frame': frame['frame'], 'faces': [face for face in frame['faces'] if face['target_centroid'] == i], 'location': frame['location']})

            modules.globals.source_target_map[i]['target_faces_in_frame'] = temp

        # dump_faces(centroids, frame_face_embeddings)
        default_target_face()
    except ValueError:
        return None
    

def default_target_face():
    for map in modules.globals.source_target_map:
        best_face = None
        best_frame = None
        for frame in map['target_faces_in_frame']:
            if len(frame['faces']) > 0:
                best_face = frame['faces'][0]
                best_frame = frame
                break

        if best_face is None:
            continue  # No faces detected in this cluster — skip

        for frame in map['target_faces_in_frame']:
            for face in frame['faces']:
                if face['det_score'] > best_face['det_score']:
                    best_face = face
                    best_frame = frame

        picture = crop_face(imread_unicode(best_frame['location']), best_face)
        if picture is not None:
            map['target'] = {'cv2' : picture, 'face' : best_face}


def dump_faces(centroids: Any, frame_face_embeddings: list):
    temp_directory_path = get_temp_directory_path(modules.globals.target_path)

    for i in range(len(centroids)):
        if os.path.exists(temp_directory_path + f"/{i}") and os.path.isdir(temp_directory_path + f"/{i}"):
            shutil.rmtree(temp_directory_path + f"/{i}")
        Path(temp_directory_path + f"/{i}").mkdir(parents=True, exist_ok=True)

        for frame in tqdm(frame_face_embeddings, desc=f"Copying faces to temp/./{i}"):
            temp_frame = imread_unicode(frame['location'])

            j = 0
            for face in frame['faces']:
                if face['target_centroid'] == i:
                    picture = crop_face(temp_frame, face)
                    if picture is not None:
                        imwrite_unicode(temp_directory_path + f"/{i}/{frame['frame']}_{j}.png", picture)
                j += 1
