"""What the live output shows when the face swap is NOT being applied.

The swap can drop out when no face is detected (you turn away, cover your
face, bad lighting), when no source face is selected, or when transparency is
at 0%. With the default the raw camera then shows through; the other modes
hide it so your real face never reaches the preview or virtual camera.
"""

from typing import Optional

import cv2
import numpy as np

# (setting value, label shown in the UI)
FALLBACK_OPTIONS = [
    ("original", "Show real camera"),
    ("black", "Black screen"),
    ("blur", "Heavy blur"),
    ("freeze", "Freeze last swapped frame"),
]
FALLBACK_VALUES = [value for value, _label in FALLBACK_OPTIONS]

# Short detection dropouts (a blink, a fast head turn) shouldn't make the
# output flash: for this long we hold the last good swapped frame instead.
GRACE_SECONDS = 0.3


def _heavy_blur(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (max(1, w // 24), max(1, h // 24)), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), (0, 0), 8)


class NoSwapGuard:
    def __init__(self, fps: float):
        self._grace_frames = max(1, round(max(fps, 1.0) * GRACE_SECONDS))
        self._last_good: Optional[np.ndarray] = None
        self._misses = 0

    def reset(self) -> None:
        """Forget the last swapped frame (e.g. while showing the real camera),
        so a later dropout never freezes on something stale."""
        self._last_good = None
        self._misses = 0

    def apply(self, frame: np.ndarray, swapped: bool, mode: str) -> np.ndarray:
        if swapped:
            self._misses = 0
            if mode != "original":
                self._last_good = frame.copy()
            return frame
        if mode == "original":
            return frame

        self._misses += 1
        if self._last_good is not None and self._last_good.shape == frame.shape:
            if mode == "freeze" or self._misses <= self._grace_frames:
                return self._last_good.copy()
        if mode == "blur":
            return _heavy_blur(frame)
        return np.zeros_like(frame)  # "black", or "freeze" with nothing to freeze yet
