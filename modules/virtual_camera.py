"""Mirror the live face-swap output to a system virtual webcam.

Uses pyvirtualcam, which on Windows writes into the "OBS Virtual Camera"
device (OBS Studio must be installed; it does not need to be running).
Other apps (Zoom, Discord, Teams, browsers...) then pick "OBS Virtual Camera"
as their webcam. Every failure here is non-fatal: live preview keeps working.

Color: the device carries NV12 (YUV), and the frame doesn't say which YUV
flavor it is, so every receiving app guesses. Standard webcams and most apps
use Rec. 601 limited range. If an app is set to read the virtual camera
differently, the picture looks gray and washed out (or too contrasty), e.g.
an OBS "Video Capture Device" source with Color Range = Full. So we do the
BGR -> NV12 conversion ourselves, in whichever flavor the user picks, instead
of letting pyvirtualcam always use Rec. 601 limited.
"""

from typing import Callable, Dict, Optional

import cv2
import numpy as np

try:
    import pyvirtualcam
except ImportError:  # optional dependency
    pyvirtualcam = None

# (setting value, label shown in the UI)
COLOR_MODES = [
    ("rec601_limited", "Standard (Rec. 601, limited)"),
    ("rec709_limited", "Rec. 709, limited"),
    ("rec709_full", "Rec. 709, full range"),
    ("rec601_full", "Rec. 601, full range"),
]
COLOR_MODE_VALUES = [value for value, _label in COLOR_MODES]
DEFAULT_COLOR_MODE = "rec601_limited"

# A frame that can't be sent is skipped. This many in a row, about a second,
# mean that the camera is gone.
GIVE_UP_AFTER = 30

_MATRICES: Dict[str, np.ndarray] = {}


def color_matrix(mode: str) -> np.ndarray:
    """3x4 matrix taking a BGR pixel (plus 1) to (Y, Cb, Cr)."""
    if mode not in COLOR_MODE_VALUES:
        mode = DEFAULT_COLOR_MODE
    cached = _MATRICES.get(mode)
    if cached is not None:
        return cached
    space, value_range = mode.split("_")
    kr, kb = (0.299, 0.114) if space == "rec601" else (0.2126, 0.0722)
    kg = 1.0 - kr - kb
    if value_range == "full":
        y_scale, y_offset, c_scale = 1.0, 0.0, 1.0
    else:  # limited / "partial": Y 16-235, chroma 16-240
        y_scale, y_offset, c_scale = 219.0 / 255.0, 16.0, 224.0 / 255.0
    cb = c_scale / (2.0 * (1.0 - kb))  # scales (B - Y)
    cr = c_scale / (2.0 * (1.0 - kr))  # scales (R - Y)
    matrix = np.array([
        # B                 G             R                 offset
        [kb * y_scale,      kg * y_scale, kr * y_scale,     y_offset],
        [(1.0 - kb) * cb,  -kg * cb,     -kr * cb,          128.0],
        [-kb * cr,         -kg * cr,     (1.0 - kr) * cr,   128.0],
    ], dtype=np.float32)
    _MATRICES[mode] = matrix
    return matrix


def bgr_to_nv12(bgr: np.ndarray, mode: str = DEFAULT_COLOR_MODE) -> np.ndarray:
    """BGR frame -> NV12 buffer of shape (h * 3/2, w). Odd sizes are cropped
    by one pixel, since NV12 needs even dimensions."""
    h, w = bgr.shape[:2]
    h, w = h & ~1, w & ~1
    bgr = bgr[:h, :w]
    matrix = color_matrix(mode)
    out = np.empty((h * 3 // 2, w), dtype=np.uint8)
    # Luma at full resolution. OpenCV's I420 converter is Rec. 601 limited
    # and SIMD-fast, so the default mode takes its Y plane; other modes use
    # the general matrix (cv2.transform only has a fast path for 3 outputs).
    if mode == DEFAULT_COLOR_MODE:
        out[:h] = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)[:h]
    else:
        cv2.mixChannels([cv2.transform(bgr, matrix)], [out[:h]], [0, 0])
    # 4:2:0 chroma as a 2x2 average (like libyuv; OpenCV's I420 converter
    # point-samples instead). The conversion is linear, so averaging BGR
    # first and converting the quarter-size image gives the same result for
    # a quarter of the work. Cb, Cr interleaved = NV12's second plane, which
    # mixChannels writes in place (a numpy strided copy is ~10x slower).
    half = cv2.resize(bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    uv_plane = out[h:].reshape(h // 2, w // 2, 2)
    cv2.mixChannels([cv2.transform(half, matrix)], [uv_plane], [1, 0, 2, 1])
    return out


class VirtualCameraOutput:
    def __init__(self, fps: float, tell: Callable[[str], None] = lambda problem: None):
        """``tell`` gets a line for the user if the camera can't be used."""
        self._fps = max(1.0, float(fps or 30))
        self._tell = tell
        self._cam: Optional["pyvirtualcam.Camera"] = None
        self._size = None
        self._failed = 0  # frames in a row that could not be sent
        self._disabled = pyvirtualcam is None
        if self._disabled:
            print("[virtualcam] pyvirtualcam not installed; virtual camera off.")
            tell("OBS Virtual Camera is not available: pyvirtualcam is not installed")

    def send(self, bgr_frame: np.ndarray, color_mode: str = DEFAULT_COLOR_MODE) -> None:
        if self._disabled or bgr_frame is None:
            return
        h, w = bgr_frame.shape[:2]
        size = (w & ~1, h & ~1)
        if self._cam is not None and self._size != size:
            self.close()  # resolution changed: reopen at the new size
        if self._cam is None:
            try:
                self._cam = pyvirtualcam.Camera(
                    width=size[0], height=size[1], fps=self._fps,
                    fmt=pyvirtualcam.PixelFormat.NV12,
                )
                self._size = size
                print(
                    f"[virtualcam] Streaming to '{self._cam.device}' at "
                    f"{size[0]}x{size[1]}@{self._fps:.0f}fps"
                )
            except Exception as error:
                print(f"[virtualcam] Could not start virtual camera: {error}")
                self._disabled = True
                self._tell(
                    "OBS Virtual Camera could not start. Is OBS Studio installed, "
                    "and its own virtual camera stopped?"
                )
                return
        try:
            self._cam.send(bgr_to_nv12(bgr_frame, color_mode))
            self._failed = 0
        except Exception as error:
            self._failed += 1
            if self._failed < GIVE_UP_AFTER:
                return
            print(f"[virtualcam] Send failed, disabling: {error}")
            self.close()
            self._disabled = True
            self._tell(f"OBS Virtual Camera stopped: {error}")

    def close(self) -> None:
        if self._cam is not None:
            try:
                self._cam.close()
            except Exception:
                pass
            self._cam = None
