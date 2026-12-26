"""GPEN-BFR-512 face enhancer — ONNX-based face restoration at 512x512."""

from typing import Any, List
import os
import threading

import modules.globals
import modules.processors.frame.core
from modules import imread_unicode, imwrite_unicode
from modules.core import update_status
from modules.typing import Frame, Face
from modules.utilities import (
    is_image,
    is_video,
)
from modules.processors.frame._onnx_enhancer import (
    create_onnx_session,
    warmup_session,
    enhance_face_onnx,
    faces_to_enhance,
)

NAME = "DLC.FACE-ENHANCER-GPEN512"
INPUT_SIZE = 512
MODEL_MIRROR_URL = "https://github.com/harisreedhar/Face-Upscalers-ONNX/releases/download/GPEN-BFR/GPEN-BFR-512.onnx"
MODEL_FILE = "GPEN-BFR-512.onnx"

ENHANCER = None
THREAD_LOCK = threading.Lock()

abs_dir = os.path.dirname(os.path.abspath(__file__))
models_dir = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(abs_dir))), "models"
)


def _obtain_model():
    from modules.model_downloader import ensure_model

    model_path = ensure_model(MODEL_FILE)
    if model_path is not None:
        return model_path

    update_status(f"Retrying {MODEL_FILE} from the mirror...", NAME)
    from modules.utilities import conditional_download

    try:
        conditional_download(models_dir, [MODEL_MIRROR_URL])
    except Exception as error:
        update_status(f"Mirror download failed: {error}", NAME)
        return None
    fallback = os.path.join(models_dir, MODEL_FILE)
    return fallback if os.path.exists(fallback) else None


def pre_check() -> bool:
    if _obtain_model() is None:
        update_status(
            f"Could not obtain {MODEL_FILE}. Place it in the models folder "
            "manually or check your internet connection.",
            NAME,
        )
        return False
    return True


def pre_start() -> bool:
    if not is_image(modules.globals.target_path) and not is_video(modules.globals.target_path):
        update_status("Select an image or video for target path.", NAME)
        return False
    try:
        get_enhancer()  # say so now, not once per frame
    except Exception as error:
        update_status(f"The enhancer can't be used: {error}", NAME)
        return False
    return True


def is_loaded() -> bool:
    return ENHANCER is not None


def get_enhancer() -> Any:
    global ENHANCER
    with THREAD_LOCK:
        if ENHANCER is None:
            model_path = _obtain_model()
            if model_path is None:
                raise FileNotFoundError(
                    f"Model file not found: {os.path.join(models_dir, MODEL_FILE)}"
                )
            print(f"{NAME}: Loading ONNX model from {model_path}")
            ENHANCER = create_onnx_session(model_path)
            warmup_session(ENHANCER)
            print(f"{NAME}: Model loaded successfully.")
    return ENHANCER


def enhance_face(temp_frame: Frame, face: Face) -> Frame:
    try:
        session = get_enhancer()
    except Exception as e:
        print(f"{NAME}: {e}")
        return temp_frame
    try:
        return enhance_face_onnx(temp_frame, face, session, INPUT_SIZE)
    except Exception as e:
        print(f"{NAME}: Error during face enhancement: {e}")
        return temp_frame


def process_frame(source_face: Face | None, temp_frame: Frame, detected_faces=None) -> Frame:
    """Enhance the swapped face(s). ``detected_faces``: the faces already
    found in this frame ([] = none); None looks for them here."""
    for face in faces_to_enhance(temp_frame, detected_faces):
        temp_frame = enhance_face(temp_frame, face)
    return temp_frame


def process_frame_v2(temp_frame: Frame) -> Frame:
    return process_frame(None, temp_frame)


def process_frames(
    source_path: str | None, temp_frame_paths: List[str], progress: Any = None
) -> None:
    for temp_frame_path in temp_frame_paths:
        temp_frame = imread_unicode(temp_frame_path)
        if temp_frame is None:
            if progress:
                progress.update(1)
            continue
        result = process_frame(None, temp_frame)
        imwrite_unicode(temp_frame_path, result)
        if progress:
            progress.update(1)


def process_image(source_path: str | None, target_path: str, output_path: str) -> bool:
    """True if the output was written; otherwise the status line says why not."""
    target_frame = imread_unicode(target_path)
    if target_frame is None:
        update_status(f"Could not read the image: {target_path}", NAME)
        return False
    if not imwrite_unicode(output_path, process_frame(None, target_frame)):
        update_status(f"Could not write the image: {output_path}", NAME)
        return False
    return True


def process_video(source_path: str | None, temp_frame_paths: List[str]) -> None:
    modules.processors.frame.core.process_video(source_path, temp_frame_paths, process_frames)
