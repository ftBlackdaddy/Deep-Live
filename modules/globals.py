# --- START OF FILE globals.py ---

import os
from typing import List, Dict, Any

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKFLOW_DIR = os.path.join(ROOT_DIR, "workflow")

# Canonical media extensions, defined once so the file dialogs and
# has_image_extension never drift. GIF is intentionally excluded: OpenCV's
# cv2.imread/imwrite (the only image I/O this app uses) cannot decode or
# encode GIF on 4.10 or 4.11, so offering it would silently fail. WEBP works
# via the libwebp bundled with opencv-python.
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
VIDEO_EXTENSIONS = (".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v")
# What a finished video can be saved as (H.264 doesn't fit in .webm).
VIDEO_OUTPUT_EXTENSIONS = (".mp4", ".mkv", ".mov")

# Face Mapping Data
source_target_map: List[Dict[str, Any]] = [] # Stores detailed map for image/video processing
simple_map: Dict[str, Any] = {}             # Stores simplified map (embeddings/faces) for live/simple mode
mapped_fps: float | None = None             # Frame rate a mapped video's faces were found at

# Paths
source_path: str | None = None
# Add one when the file at source_path changes but its name doesn't (random
# face): the live worker then reads it again.
source_revision: int = 0
target_path: str | None = None
output_path: str | None = None

# Processing Options
frame_processors: List[str] = []
keep_fps: bool = True
keep_audio: bool = True
keep_frames: bool = False
many_faces: bool = False         # Process all detected faces with default source
map_faces: bool = False          # Use source_target_map or simple_map for specific swaps
poisson_blend: bool = False      # Enable Poisson Blending for smoother face swaps
color_correction: bool = False   # "Fix blueish camera": the camera delivers red and blue swapped
nsfw_filter: bool = False

# Video Output Options
video_encoder: str | None = None
video_quality: int | None = None # Typically a CRF value or bitrate

# Live Mode Options
live_mirror: bool = False
live_resizable: bool = True
camera_input_combobox: Any | None = None # Placeholder for UI element if needed
webcam_preview_running: bool = False
show_fps: bool = False
# Also send the live output to the "OBS Virtual Camera" device for other apps
virtual_camera: bool = True
# YUV flavor sent to the virtual camera (see virtual_camera.COLOR_MODES).
# Must match how the receiving app reads it, or the picture looks washed out.
vcam_color: str = "rec601_limited"
# Live output when the swap is not applied: original | black | blur | freeze
no_swap_fallback: str = "original"
# "Real camera" chosen (button or hotkey): live output is the plain webcam,
# no swap and no no-swap fallback. Picking a face turns it off again.
live_passthrough: bool = False
# Name of the camera last used for Live, so it is preselected next launch.
camera_name: str | None = None
# Measured live output rate, written by the processing worker (UI reads it).
live_fps: float = 0.0
# "Stay fast while gaming": while live, raise this process's GPU and CPU
# priority and opt out of power throttling (modules/process_priority.py),
# and lighten the mask work when a game holds the GPU (live_gpu_busy).
priority_boost: bool = True
# Written by the live worker: True while frames take longer than the camera
# interval with priority_boost on. The occlusion masks then refresh on
# alternate frames (face_occluder.py).
live_gpu_busy: bool = False

# System Configuration
max_memory: int | None = None        # Memory limit in GB? (Needs clarification)
execution_providers: List[str] = []  # e.g., ['CUDAExecutionProvider', 'CPUExecutionProvider']
execution_threads: int | None = None # Number of threads for CPU execution
headless: bool | None = None         # Run without UI?
log_level: str = "error"             # Logging level (e.g., 'debug', 'info', 'warning', 'error')

# Face Processor UI Toggles (Example)
fp_ui: Dict[str, bool] = {"face_enhancer": False, "face_enhancer_gpen256": False, "face_enhancer_gpen512": False}

# Forehead mask: how much of the forehead is swapped. 1 = all of it (off),
# 0 = your own forehead down to the brows.
forehead_height: float = 1.0
# "Smooth motion": live mode doesn't wait for the swap model but pastes its
# last result at the face's current position (face_swapper.AsyncLiveSwapper).
live_async_swap: bool = False

# Face Swapper Specific Options
face_swapper_enabled: bool = True # General toggle for the swapper processor
opacity: float = 1.0              # Blend factor for the swapped face (0.0-1.0)
sharpness: float = 0.0            # Sharpness enhancement for swapped face (0.0-1.0+)

# Mouth Mask Options
mouth_mask: bool = False           # Enable mouth area masking/pasting
show_mouth_mask_box: bool = False  # Visualize the mouth mask area (for debugging)
mask_feather_ratio: int = 12       # Denominator for feathering calculation (higher = smaller feather)
mask_down_size: float = 0.1        # Expansion factor for lower lip mask (relative)
mask_size: float = 1.0             # Expansion factor for upper lip mask (relative)
mouth_mask_size: float = 0.0       # Mouth mask size (0-100; 0=off, 100=mouth to chin)

# Occlusion-aware masking (modules/processors/frame/face_occluder.py)
occlusion_mask: bool = True        # Keep hands, mics and other objects in front of the face real (models/xseg_1.onnx)
real_mouth: bool = True            # Keep the inside of the mouth (teeth, tongue) real (models/bisenet_resnet_18.onnx)
fit_face_outline: bool = False     # Clip the swap to your real face outline (loses the source's face shape)

# --- START: Added for Frame Interpolation ---
enable_interpolation: bool = True # Toggle temporal smoothing
interpolation_weight: float = 0  # Blend weight for current frame (0.0-1.0). Lower=smoother.
# --- END: Added for Frame Interpolation ---

# Face detection resolution (160, 320, or 640).
# Lower = faster detection, fewer FLOPs, less accurate at distance.
# Changes require face analyser re-init (handled in UI by clearing FACE_ANALYSER).
# DEFAULT_DET_SIZE is the single source of truth for the default — UI,
# face_analyser, and CLI all reference it so they can't drift apart.
DEFAULT_DET_SIZE: int = 640
det_size: int = DEFAULT_DET_SIZE

# Webcam capture resolution requested via cv2.CAP_PROP_FRAME_WIDTH/HEIGHT.
# Camera may negotiate to its nearest supported size — actual size is
# printed in console as "[VideoCapturer] WxH @ FPS".
# Default 640x480: native on virtually every webcam, fastest reliable mode
# on USB 2.0. Higher 16:9 tiers (540/720/1080) selectable in UI.
capture_resolution: tuple = (640, 480)

# --- END OF FILE globals.py ---

import threading
dml_lock = threading.Lock()
