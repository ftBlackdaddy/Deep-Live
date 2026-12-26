from typing import Any
import cv2


def get_video_frame(video_path: str, frame_number: int = 0) -> Any:
    """Frame ``frame_number`` (the first is 1) as BGR, or None."""
    capture = cv2.VideoCapture(video_path)
    frame_total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_total <= 0:
        capture.release()
        return None

    target_index = 0 if frame_number <= 1 else min(frame_total - 1, frame_number - 1)
    capture.set(cv2.CAP_PROP_POS_FRAMES, target_index)
    has_frame, frame = capture.read()
    capture.release()
    return frame if has_frame else None


def get_video_frame_total(video_path: str) -> int:
    capture = cv2.VideoCapture(video_path)
    video_frame_total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    return video_frame_total
