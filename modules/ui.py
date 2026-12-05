"""PySide6 UI for Deep-Live-Cam.

Public API kept stable for the rest of the codebase:
    init(start, destroy, lang) -> _Window
        Returned object has .mainloop() that core.py calls.
    update_status(text)
        Thread-safe; routed through Qt signal when called off-UI.
    check_and_ignore_nsfw(target, destroy=None) -> bool

Layout: a face library on the left (click a face or press its hotkey to swap
it in; "Real camera" shows the plain webcam), settings tabs on the right, and
Go Live in the header. Hotkeys are system-wide on Windows (face_hotkeys).
"""

from __future__ import annotations

import os
import platform
import queue
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps
from PySide6.QtCore import (
    QObject,
    QPoint,
    QSize,
    QThread,
    QTimer,
    Qt,
    Signal,
)
from PySide6.QtGui import QColor, QFont, QIcon, QImage, QKeySequence, QPalette, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

import modules.globals
import modules.metadata
from modules.capturer import get_video_frame, get_video_frame_total
from modules.face_analyser import (
    add_blank_map,
    detect_many_faces_fast,
    detect_one_face_fast,
    ensure_landmarks,
    get_one_face,
    get_unique_faces_from_target_image,
    get_unique_faces_from_target_video,
    has_valid_map,
    reset_face_analyser,
    simplify_maps,
)
from modules.face_hotkeys import (
    FACE_PREFIX,
    NEXT,
    ORIGINAL,
    PREVIOUS,
    FaceLibrary,
    Win32GlobalHotkeys,
    global_hotkeys_supported,
    parse_hotkey,
)
from modules.gettext import LanguageManager
from modules.gpu_processing import gpu_cvt_color, gpu_flip, gpu_resize
from modules.processors.frame.core import get_frame_processors_modules
from modules import process_priority
from modules.process_priority import LoadMonitor
from modules.ui_theme import COLORS, FONT_FAMILIES, build_stylesheet
from modules.ui_update import UpdateController
from modules.ui_widgets import (
    THUMB_SIZE,
    AddFaceCard,
    Card,
    FaceCard,
    FlowLayout,
    HotkeyButton,
    NoWheelComboBox,
    SegmentedNav,
    SettingRow,
    SliderRow,
    ToggleSwitch,
    circle_pixmap,
    glyph_icon,
    load_thumbnail,
    make_icon_button,
    placeholder_tile,
    repolish,
    rounded_pixmap,
)
from modules.utilities import (
    has_image_extension,
    is_image,
    is_video,
)
from modules import imread_unicode
from modules.video_capture import VideoCapturer
from modules.virtual_camera import COLOR_MODE_VALUES, COLOR_MODES, VirtualCameraOutput
from modules.no_swap_fallback import FALLBACK_OPTIONS, FALLBACK_VALUES, NoSwapGuard

if platform.system() == "Windows":
    from pygrabber.dshow_graph import FilterGraph

import json


# ─── constants ────────────────────────────────────────────────────────────

ROOT_WIDTH = 1200
ROOT_HEIGHT = 780
ROOT_MIN_WIDTH = 940
ROOT_MIN_HEIGHT = 620
SETTINGS_PANEL_WIDTH = 408

PREVIEW_MAX_HEIGHT = 700
PREVIEW_MAX_WIDTH = 1200
PREVIEW_DEFAULT_WIDTH = 640
PREVIEW_DEFAULT_HEIGHT = 360

POPUP_WIDTH = 750
POPUP_HEIGHT = 810
POPUP_SCROLL_WIDTH = 720
POPUP_SCROLL_HEIGHT = 700

POPUP_LIVE_WIDTH = 900
POPUP_LIVE_HEIGHT = 820
POPUP_LIVE_SCROLL_WIDTH = 870
POPUP_LIVE_SCROLL_HEIGHT = 700

MAPPER_PREVIEW_SIZE = 100
SOURCE_TARGET_PREVIEW_SIZE = 200
TARGET_PREVIEW_SIZE = (320, 180)
HOTKEYS_TAB = 3
STARTUP_READY_MARKER = "[startup] ready"
# Set by launcher.pyw: where this run's console output is being written.
LOG_FILE = os.environ.get("DLC_LOG_FILE") or None
APP_ICON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui_assets", "app.ico")


# ─── module-level state ───────────────────────────────────────────────────

_APP: Optional[QApplication] = None
_MAIN: Optional["MainWindow"] = None
_PREVIEW: Optional["PreviewWindow"] = None
_WEBCAM_PREVIEW: Optional["WebcamPreviewWindow"] = None
# How long to wait quietly for a live-preview worker to notice the stop flag
# before saying so. Shutdown then keeps waiting: it has to finish.
WORKER_SHUTDOWN_GRACE_MS = 30000
_MAPPER: Optional["MapperDialog"] = None
_LIVE_MAPPER: Optional["LiveMapperDialog"] = None
_LANG: Optional[LanguageManager] = None
_BRIDGE: Optional["_UIBridge"] = None


def _(text: str) -> str:
    """Translate via LanguageManager; falls back to identity."""
    if _LANG is None:
        return text
    return _LANG._(text)


# Preserve original cwd state for file dialogs.
_RECENT_SOURCE_DIR: Optional[str] = None
_RECENT_TARGET_DIR: Optional[str] = None
_RECENT_OUTPUT_DIR: Optional[str] = None

# QFileDialog filter strings, built from the canonical extension sets in
# globals so every dialog stays in sync (no hand-copied lists to drift).
_IMAGE_FILE_FILTER = "Images (" + " ".join(
    f"*{ext}" for ext in modules.globals.IMAGE_EXTENSIONS
) + ")"
_MEDIA_FILE_FILTER = "Media (" + " ".join(
    f"*{ext}" for ext in (*modules.globals.IMAGE_EXTENSIONS, *modules.globals.VIDEO_EXTENSIONS)
) + ")"
_VIDEO_FILE_FILTER = "Videos (" + " ".join(
    f"*{ext}" for ext in modules.globals.VIDEO_EXTENSIONS
) + ")"


# ─── image utilities ─────────────────────────────────────────────────────


def fit_image_to_size(image, width: int, height: int):
    """BGR ndarray → BGR ndarray scaled to fit within (width, height)."""
    if width is None and height is None or width <= 0 or height <= 0:
        return image
    h, w = image.shape[:2]
    ratio_w = width / w
    ratio_h = height / h
    ratio = min(ratio_w, ratio_h)
    new_size = (max(1, int(w * ratio)), max(1, int(h * ratio)))
    return gpu_resize(image, dsize=new_size)


def _bgr_to_qpixmap(bgr: np.ndarray) -> QPixmap:
    """Zero-copy BGR ndarray → QPixmap."""
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _pil_to_qpixmap(image: Image.Image) -> QPixmap:
    """PIL.Image → QPixmap."""
    image = image.convert("RGBA")
    data = image.tobytes("raw", "RGBA")
    qimg = QImage(data, image.width, image.height, QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(qimg.copy())


def render_image_preview(image_path: str, size: Tuple[int, int]) -> QPixmap:
    image = Image.open(image_path)
    image = ImageOps.exif_transpose(image)
    if size:
        image = ImageOps.fit(image, size, Image.LANCZOS)
    return _pil_to_qpixmap(image)


def render_video_preview(
    video_path: str, size: Tuple[int, int], frame_number: int = 0
) -> Optional[QPixmap]:
    capture = cv2.VideoCapture(video_path)
    try:
        if frame_number:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        has_frame, frame = capture.read()
        if not has_frame:
            return None
        image = Image.fromarray(gpu_cvt_color(frame, cv2.COLOR_BGR2RGB))
        if size:
            image = ImageOps.fit(image, size, Image.LANCZOS)
        return _pil_to_qpixmap(image)
    finally:
        capture.release()


# ─── persistence ─────────────────────────────────────────────────────────


def save_switch_states():
    state = {
        "keep_fps": modules.globals.keep_fps,
        "keep_audio": modules.globals.keep_audio,
        "keep_frames": modules.globals.keep_frames,
        "many_faces": modules.globals.many_faces,
        "map_faces": modules.globals.map_faces,
        "poisson_blend": modules.globals.poisson_blend,
        "color_correction": modules.globals.color_correction,
        "nsfw_filter": modules.globals.nsfw_filter,
        "live_mirror": modules.globals.live_mirror,
        "live_resizable": modules.globals.live_resizable,
        "fp_ui": modules.globals.fp_ui,
        "show_fps": modules.globals.show_fps,
        "mouth_mask": modules.globals.mouth_mask,
        "show_mouth_mask_box": modules.globals.show_mouth_mask_box,
        "mouth_mask_size": modules.globals.mouth_mask_size,
        "occlusion_mask": modules.globals.occlusion_mask,
        "real_mouth": modules.globals.real_mouth,
        "fit_face_outline": modules.globals.fit_face_outline,
        "capture_resolution": list(modules.globals.capture_resolution),
        "det_size": modules.globals.det_size,
        "no_swap_fallback": modules.globals.no_swap_fallback,
        "virtual_camera": modules.globals.virtual_camera,
        "vcam_color": modules.globals.vcam_color,
        "camera_name": modules.globals.camera_name,
        "priority_boost": modules.globals.priority_boost,
    }
    try:
        with open("switch_states.json", "w") as f:
            json.dump(state, f)
    except OSError:
        pass


def load_switch_states():
    try:
        with open("switch_states.json", "r") as f:
            state = json.load(f)
        modules.globals.keep_fps = state.get("keep_fps", True)
        modules.globals.keep_audio = state.get("keep_audio", True)
        modules.globals.keep_frames = state.get("keep_frames", False)
        modules.globals.many_faces = state.get("many_faces", False)
        modules.globals.map_faces = state.get("map_faces", False)
        modules.globals.poisson_blend = state.get("poisson_blend", False)
        modules.globals.color_correction = state.get("color_correction", False)
        modules.globals.nsfw_filter = state.get("nsfw_filter", False)
        modules.globals.live_mirror = state.get("live_mirror", False)
        modules.globals.live_resizable = state.get("live_resizable", False)
        modules.globals.fp_ui = state.get("fp_ui", {"face_enhancer": False})
        modules.globals.show_fps = state.get("show_fps", False)
        # Mouth mask always starts disabled (slider at 0) on launch,
        # regardless of the persisted value — enable it explicitly each session.
        modules.globals.mouth_mask_size = 0.0
        modules.globals.mouth_mask = False
        modules.globals.show_mouth_mask_box = False
        # Validate persisted camera settings before trusting them — a hand-
        # edited/corrupt file shouldn't push a bad size into cv2/insightface.
        res = state.get("capture_resolution")
        if isinstance(res, (list, tuple)) and len(res) == 2:
            try:
                w, h = int(res[0]), int(res[1])
                if w > 0 and h > 0:
                    modules.globals.capture_resolution = (w, h)
            except (TypeError, ValueError):
                pass
        if state.get("det_size") in (160, 320, 640):
            modules.globals.det_size = int(state["det_size"])
        if state.get("no_swap_fallback") in FALLBACK_VALUES:
            modules.globals.no_swap_fallback = state["no_swap_fallback"]
        if isinstance(state.get("virtual_camera"), bool):
            modules.globals.virtual_camera = state["virtual_camera"]
        if state.get("vcam_color") in COLOR_MODE_VALUES:
            modules.globals.vcam_color = state["vcam_color"]
        if isinstance(state.get("camera_name"), str):
            modules.globals.camera_name = state["camera_name"]
        for key in ("occlusion_mask", "real_mouth", "fit_face_outline", "priority_boost"):
            if isinstance(state.get(key), bool):
                setattr(modules.globals, key, state[key])
    except FileNotFoundError:
        pass
    except (OSError, json.JSONDecodeError):
        pass


# ─── thread-safe status bridge ───────────────────────────────────────────


class _UIBridge(QObject):
    """Single QObject that owns cross-thread signals."""

    statusChanged = Signal(str)
    # Emitted from the global-hotkey thread; delivered queued on the UI thread.
    hotkeyTriggered = Signal(str)


def _emit_status(text: str) -> None:
    if _BRIDGE is None:
        print(text)
        return
    _BRIDGE.statusChanged.emit(text)


# ─── public API ──────────────────────────────────────────────────────────


def update_status(text: str) -> None:
    """Thread-safe status update — uses signal if called off-UI thread."""
    _emit_status(_(text))
    if _APP is not None and QThread.currentThread() is _APP.thread():
        # On UI thread — flush events so the user sees the update during
        # long synchronous start() runs.
        _APP.processEvents()


def check_and_ignore_nsfw(target, destroy: Optional[Callable] = None) -> bool:
    from numpy import ndarray
    from modules.predicter import predict_frame, predict_image, predict_video

    check_nsfw = None
    if isinstance(target, str):
        check_nsfw = predict_image if has_image_extension(target) else predict_video
    elif isinstance(target, ndarray):
        check_nsfw = predict_frame

    if check_nsfw and check_nsfw(target):
        if destroy:
            destroy(to_quit=False)
        update_status("Processing ignored!")
        return True
    return False


# ─── camera enumeration (unchanged from tk version) ──────────────────────


def get_available_cameras() -> Tuple[List[int], List[str]]:
    if platform.system() == "Windows":
        try:
            graph = FilterGraph()
            devices = graph.get_input_devices()
            if devices:
                return list(range(len(devices))), devices
            return [], ["No cameras found"]
        except Exception as exc:
            print(f"Error detecting cameras: {exc}")
            return [], ["No cameras found"]

    if platform.system() == "Darwin":
        return [0, 1], ["Camera 0", "Camera 1"]

    # Linux probe
    indices: List[int] = []
    names: List[str] = []
    for i in range(10):
        cap = cv2.VideoCapture(f"/dev/video{i}")
        if cap.isOpened():
            indices.append(i)
            names.append(f"Camera {i}")
            cap.release()
    return (indices, names) if names else ([], ["No cameras found"])


# ─── main window ─────────────────────────────────────────────────────────


def _make_image_drop(text: str, size: Tuple[int, int]) -> QLabel:
    label = QLabel(text)
    label.setObjectName("imageDrop")
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setFixedSize(size[0], size[1])
    label.setText(text)
    return label


def _combo(items, current: int, on_change: Callable[[int], None], tooltip: str = "") -> QComboBox:
    combo = NoWheelComboBox()
    combo.addItems(items)
    combo.setCurrentIndex(max(0, current))
    combo.currentIndexChanged.connect(on_change)
    combo.setCursor(Qt.CursorShape.PointingHandCursor)
    if tooltip:
        combo.setToolTip(tooltip)
    return combo


def _scroll_page(content: QWidget) -> QScrollArea:
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setWidget(content)
    return scroll


def _page() -> Tuple[QWidget, QVBoxLayout]:
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(0, 0, 6, 0)
    layout.setSpacing(12)
    return page, layout


def _show_in_folder(path: str) -> None:
    try:
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", path])
        else:
            subprocess.Popen(["xdg-open", os.path.dirname(path)])
    except OSError as error:
        update_status(f"Could not open folder: {error}")


class _AvatarLabel(QLabel):
    """Round avatar of the active face in the header. Accepts any pixmap."""

    SIZE = 38

    def __init__(self):
        super().__init__()
        self.setObjectName("avatar")
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)

    def setPixmap(self, pixmap: QPixmap) -> None:  # noqa: N802 (Qt naming)
        if pixmap is None or pixmap.isNull():
            self.clear()
            return
        super().setPixmap(circle_pixmap(pixmap, self.SIZE))


class _FacesPanel(QFrame):
    """Left panel. Accepts image files dropped anywhere on it."""

    filesDropped = Signal(list)

    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        self.setAcceptDrops(True)

    @staticmethod
    def _image_paths(event) -> List[str]:
        if not event.mimeData().hasUrls():
            return []
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        return [p for p in paths if has_image_extension(p)]

    def dragEnterEvent(self, event) -> None:
        if self._image_paths(event):
            event.acceptProposedAction()

    def dragMoveEvent(self, event) -> None:
        if self._image_paths(event):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = self._image_paths(event)
        if paths:
            event.acceptProposedAction()
            self.filesDropped.emit(paths)


class _QtShortcutHotkeys:
    """Fallback for systems without global hotkeys: in-app shortcuts only
    (they work while a Deep-Live-Cam window has focus). Same interface as
    Win32GlobalHotkeys."""

    def __init__(self, window: QWidget, on_trigger: Callable[[str], None]):
        self._window = window
        self._on_trigger = on_trigger
        self._shortcuts: List[QShortcut] = []
        self._bindings: Dict[str, str] = {}
        self._suspended = False

    def set_bindings(self, bindings: Dict[str, str]) -> Dict[str, str]:
        self._bindings = dict(bindings)
        return self._apply()

    def suspend(self) -> None:
        self._suspended = True
        self._apply()

    def resume(self) -> Dict[str, str]:
        self._suspended = False
        return self._apply()

    def stop(self) -> None:
        self._bindings = {}
        self._apply()

    def _apply(self) -> Dict[str, str]:
        for shortcut in self._shortcuts:
            shortcut.setEnabled(False)
            shortcut.deleteLater()
        self._shortcuts = []
        errors: Dict[str, str] = {}
        if self._suspended:
            return errors
        for action, combo in self._bindings.items():
            parsed = parse_hotkey(combo)
            if parsed is None:
                errors[action] = "unsupported key"
                continue
            mods, key = parsed
            qt_mods = ["Meta" if m == "Win" else m for m in mods]
            qt_key = f"Num+{key[3:]}" if key.startswith("Num") and key[3:].isdigit() else key
            sequence = QKeySequence("+".join(qt_mods + [qt_key]))
            if sequence.isEmpty():
                errors[action] = "unsupported key"
                continue
            shortcut = QShortcut(sequence, self._window)
            shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
            shortcut.activated.connect(lambda a=action: self._on_trigger(a))
            self._shortcuts.append(shortcut)
        return errors


def _source_changed_outside_library() -> None:
    """A source was picked some other way (random face): no library card is
    active any more, and the swap is back on."""
    if _MAIN is not None:
        _MAIN.on_external_source()


class MainWindow(QMainWindow):
    def __init__(self, start_cb: Callable, destroy_cb: Callable):
        super().__init__()
        load_switch_states()
        self._start_cb = start_cb
        self._destroy_cb = destroy_cb
        self._library = FaceLibrary()
        self._library.load()
        self._face_cards: Dict[str, FaceCard] = {}
        self._hotkey_buttons: Dict[str, HotkeyButton] = {}
        self._face_hotkey_buttons: Dict[str, HotkeyButton] = {}
        self._hotkey_errors: Dict[str, str] = {}
        self._thumbs: Dict[str, Tuple[float, Optional[QPixmap]]] = {}
        self._hotkeys = None
        self._live = False
        self._live_view: Optional["WebcamPreviewWindow"] = None
        self._preview_collapsed = False

        self.setWindowTitle(f"{modules.metadata.name} {modules.metadata.version}")
        self.setMinimumSize(ROOT_MIN_WIDTH, ROOT_MIN_HEIGHT)
        self.resize(ROOT_WIDTH, ROOT_HEIGHT)

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_header())

        body = QHBoxLayout()
        body.setContentsMargins(18, 18, 18, 18)
        body.setSpacing(18)
        body.addWidget(self._build_faces_panel(), 1)
        body.addWidget(self._build_settings_panel(), 0)
        outer.addLayout(body, 1)
        outer.addWidget(self._build_status_bar())

        self._live_timer = QTimer(self)
        self._live_timer.setInterval(1000)
        self._live_timer.timeout.connect(self._refresh_live_pill)

        self._restore_active_face()
        self._rebuild_faces()
        self._init_hotkeys()
        self.set_status(_("Ready"))

        # Installed copies check GitHub for a newer release (modules/updater.py).
        self._updates = UpdateController(
            self, self.btn_update, quit_app=self.close, is_busy=lambda: self._live
        )
        self._updates.start()

    # ── header ───────────────────────────────────────────────────────────

    def _build_header(self) -> QFrame:
        header = QFrame()
        header.setObjectName("header")
        header.setFixedHeight(68)
        row = QHBoxLayout(header)
        row.setContentsMargins(20, 0, 20, 0)
        row.setSpacing(12)

        logo = QLabel("DL")
        logo.setObjectName("logo")
        logo.setFixedSize(36, 36)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        row.addWidget(logo)
        titles = QVBoxLayout()
        titles.setSpacing(0)
        title = QLabel(modules.metadata.name)
        title.setObjectName("appTitle")
        version = QLabel(f"v{modules.metadata.version}")
        version.setObjectName("appVersion")
        titles.addStretch(1)
        titles.addWidget(title)
        titles.addWidget(version)
        titles.addStretch(1)
        row.addLayout(titles)
        row.addStretch(1)

        self.source_label = _AvatarLabel()
        row.addWidget(self.source_label)
        active = QVBoxLayout()
        active.setSpacing(0)
        caption = QLabel(_("ACTIVE FACE"))
        caption.setObjectName("activeCaption")
        self._active_name = QLabel(_("None"))
        self._active_name.setObjectName("activeName")
        active.addStretch(1)
        active.addWidget(caption)
        active.addWidget(self._active_name)
        active.addStretch(1)
        row.addLayout(active)
        row.addSpacing(18)

        # Hidden until modules/ui_update.py finds a newer release.
        self.btn_update = QPushButton()
        self.btn_update.setObjectName("updatePill")
        self.btn_update.setFixedHeight(26)
        self.btn_update.setCursor(Qt.CursorShape.PointingHandCursor)
        row.addWidget(self.btn_update, 0, Qt.AlignmentFlag.AlignVCenter)

        self._live_pill = QLabel(_("OFFLINE"))
        self._live_pill.setObjectName("livePill")
        self._live_pill.setProperty("live", False)
        self._live_pill.setFixedHeight(26)
        self._live_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        row.addWidget(self._live_pill, 0, Qt.AlignmentFlag.AlignVCenter)

        self.btn_live = QPushButton(_("Go Live"))
        self.btn_live.setObjectName("liveButton")
        self.btn_live.setProperty("live", False)
        self.btn_live.setIcon(glyph_icon("play", "#ffffff", 14))
        self.btn_live.setIconSize(QSize(14, 14))
        self.btn_live.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_live.setToolTip(_("Start real-time face swap using the webcam"))
        self.btn_live.clicked.connect(self._on_live)
        row.addWidget(self.btn_live)
        return header

    def _build_status_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("statusBar")
        bar.setFixedHeight(34)
        row = QHBoxLayout(bar)
        row.setContentsMargins(20, 0, 20, 0)
        self._status_label = QLabel("")
        self._status_label.setObjectName("statusLabel")
        self._hotkey_status = QLabel("")
        self._hotkey_status.setObjectName("statusRight")
        row.addWidget(self._status_label, 1)
        row.addWidget(self._hotkey_status)
        if LOG_FILE:
            # Only when started by launcher.pyw, which captures the output.
            log_button = QPushButton(_("Log"))
            log_button.setObjectName("ghost")
            log_button.setStyleSheet("padding: 2px 8px; font-size: 12px;")
            log_button.setCursor(Qt.CursorShape.PointingHandCursor)
            log_button.setToolTip(_("Open this session's console log"))
            log_button.clicked.connect(self._open_log)
            row.addSpacing(8)
            row.addWidget(log_button)
        return bar

    def _open_log(self) -> None:
        if not (LOG_FILE and os.path.exists(LOG_FILE)):
            return
        try:
            if sys.platform == "win32":
                os.startfile(LOG_FILE)
            else:
                subprocess.Popen(["xdg-open", LOG_FILE])
        except OSError as error:
            update_status(f"Could not open the log: {error}")

    # ── faces panel ──────────────────────────────────────────────────────

    def _build_faces_panel(self) -> QFrame:
        panel = _FacesPanel()
        panel.filesDropped.connect(self._add_face_paths)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(22, 20, 14, 16)
        layout.setSpacing(16)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 8, 0)
        titles = QVBoxLayout()
        titles.setSpacing(3)
        title = QLabel(_("Faces"))
        title.setObjectName("sectionTitle")
        subtitle = QLabel(_("Click a face, or press its hotkey from any app, to switch instantly."))
        subtitle.setObjectName("sectionSub")
        subtitle.setWordWrap(True)
        titles.addWidget(title)
        titles.addWidget(subtitle)
        top.addLayout(titles, 1)

        self.btn_random_face = make_icon_button(
            "shuffle", _("Use a random face from thispersondoesnotexist.com")
        )
        self.btn_random_face.clicked.connect(self._on_random_face)
        top.addWidget(self.btn_random_face, 0, Qt.AlignmentFlag.AlignTop)
        btn_add = QPushButton(_("Add faces"))
        btn_add.setObjectName("primary")
        btn_add.setIcon(glyph_icon("add", "#ffffff", 14))
        btn_add.setIconSize(QSize(14, 14))
        btn_add.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_add.setFixedHeight(34)
        btn_add.clicked.connect(self._on_add_faces)
        top.addWidget(btn_add, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(top)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        host = QWidget()
        self._faces_flow = FlowLayout(host, spacing=14)
        scroll.setWidget(host)
        layout.addWidget(scroll, 1)
        return panel

    def _thumbnail(self, path: str) -> Optional[QPixmap]:
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            return None
        cached = self._thumbs.get(path)
        if cached and cached[0] == mtime:
            return cached[1]
        pixmap = load_thumbnail(path, THUMB_SIZE)
        self._thumbs[path] = (mtime, pixmap)
        return pixmap

    def _rebuild_faces(self) -> None:
        while self._faces_flow.count():
            item = self._faces_flow.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.deleteLater()
        self._face_cards.clear()

        cards: List[FaceCard] = [
            FaceCard(
                ORIGINAL, _("Real camera"),
                placeholder_tile(THUMB_SIZE, "camera", 10),
                self._library.hotkey_for(ORIGINAL),
            )
        ]
        for face in self._library.faces:
            exists = face.exists()
            cards.append(FaceCard(
                face.id, face.name,
                self._thumbnail(face.path) if exists else None,
                face.hotkey, missing=not exists,
            ))
        for card in cards:
            card.clicked.connect(self.activate)
            card.menuRequested.connect(self._show_face_menu)
            self._face_cards[card.key] = card
            self._faces_flow.addWidget(card)
        add_card = AddFaceCard()
        add_card.setFixedHeight(cards[0].sizeHint().height())
        add_card.clicked.connect(self._on_add_faces)
        self._faces_flow.addWidget(add_card)

        self._rebuild_face_hotkey_rows()
        self._refresh_active()
        self._refresh_hotkey_ui()

    # ── settings panel ───────────────────────────────────────────────────

    def _build_settings_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("panel")
        panel.setFixedWidth(SETTINGS_PANEL_WIDTH)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 14, 8, 14)
        layout.setSpacing(14)

        # Docked live preview: only visible while live (show_live_view).
        self._preview_card = QFrame()
        self._preview_card.setObjectName("previewCard")
        self._preview_host = QVBoxLayout(self._preview_card)
        self._preview_host.setContentsMargins(1, 1, 1, 1)
        self._preview_host.setSpacing(0)
        self._preview_card.hide()
        # Slim bar shown instead while the preview is hidden or popped out.
        self._preview_bar = QFrame()
        self._preview_bar.setObjectName("previewBar")
        self._preview_bar.setFixedHeight(46)
        bar = QHBoxLayout(self._preview_bar)
        bar.setContentsMargins(14, 0, 8, 0)
        bar.setSpacing(8)
        dot = QLabel("●")
        dot.setObjectName("previewBarDot")
        self._preview_bar_text = QLabel("")
        self._preview_bar_text.setObjectName("previewBarText")
        self._preview_bar_button = QPushButton("")
        self._preview_bar_button.setObjectName("smallButton")
        self._preview_bar_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._preview_bar_button.clicked.connect(self._on_preview_bar_button)
        bar.addWidget(dot)
        bar.addWidget(self._preview_bar_text, 1)
        bar.addWidget(self._preview_bar_button)
        self._preview_bar.hide()
        preview_wrap = QVBoxLayout()
        preview_wrap.setContentsMargins(0, 0, 6, 0)
        preview_wrap.setSpacing(0)
        preview_wrap.addWidget(self._preview_card)
        preview_wrap.addWidget(self._preview_bar)
        layout.addLayout(preview_wrap)

        self._nav = SegmentedNav([
            (_("Live"), "video"),
            (_("Enhance"), "sparkle"),
            (_("File"), "folder"),
            (_("Hotkeys"), "keyboard"),
        ])
        nav_wrap = QHBoxLayout()
        nav_wrap.setContentsMargins(0, 0, 6, 0)
        nav_wrap.addWidget(self._nav)
        layout.addLayout(nav_wrap)

        self._stack = QStackedWidget()
        for page in (
            self._build_live_page(),
            self._build_enhance_page(),
            self._build_file_page(),
            self._build_hotkeys_page(),
        ):
            self._stack.addWidget(_scroll_page(page))
        self._nav.currentChanged.connect(self._stack.setCurrentIndex)
        layout.addWidget(self._stack, 1)
        return panel

    def _switch(self, card: Card, field: str, title: str, desc: str = "",
                tooltip: str = "", on_change: Optional[Callable[[bool], None]] = None) -> ToggleSwitch:
        switch = ToggleSwitch(bool(getattr(modules.globals, field)))

        def changed(value: bool) -> None:
            setattr(modules.globals, field, value)
            save_switch_states()
            if on_change is not None:
                on_change(value)

        switch.toggled.connect(changed)
        card.add_row(SettingRow(_(title), _(desc), switch, _(tooltip)))
        return switch

    def _masking_switch(self, card: Card, field: str, kind: str, title: str, desc: str) -> ToggleSwitch:
        """Switch for a mask that needs a model file; greyed out without it."""
        from modules.processors.frame import face_occluder

        present = face_occluder.model_present(kind)
        tooltip = "" if present else _("Needs {file} in the models folder").format(
            file=os.path.basename(face_occluder.model_path(kind))
        )
        switch = self._switch(
            card, field, title, desc, tooltip,
            on_change=lambda value: face_occluder.prewarm() if value else None,
        )
        if not present:
            switch.setEnabled(False)
        return switch

    # Live tab

    def _build_live_page(self) -> QWidget:
        page, v = _page()

        camera = Card(_("Camera"))
        self._camera_indices, self._camera_names = get_available_cameras()
        cam_ok = bool(self._camera_indices)
        self.cb_camera = NoWheelComboBox()
        self.cb_camera.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cb_camera.addItems(self._camera_names if cam_ok else [_("No cameras found")])
        self.cb_camera.setEnabled(cam_ok)
        if cam_ok and modules.globals.camera_name in self._camera_names:
            self.cb_camera.setCurrentIndex(self._camera_names.index(modules.globals.camera_name))
        self.cb_camera.setToolTip(_("Select which camera to use for live mode"))
        camera.add_row(SettingRow(_("Webcam"), "", self.cb_camera, stacked=True))
        self.btn_live.setEnabled(cam_ok)

        self._resolution_options = [
            ("640 x 480", (640, 480)),
            ("960 x 540 (qHD)", (960, 540)),
            ("1280 x 720 (HD)", (1280, 720)),
            ("1920 x 1080 (FHD)", (1920, 1080)),
        ]
        cur = tuple(modules.globals.capture_resolution)
        idx = next((i for i, (_l, wh) in enumerate(self._resolution_options) if wh == cur), 0)
        self.cb_resolution = _combo(
            [label for label, _wh in self._resolution_options], idx, self._on_resolution_change,
            _(
                "Requested webcam resolution. Camera may negotiate to its "
                "nearest supported size — actual size printed in console as "
                "'[VideoCapturer] WxH @ FPS'. Applies on next Live start.\n\n"
                "640x480 is native on virtually every webcam and the safest "
                "30fps choice. qHD often works too. HD/FHD typically drop to "
                "~10fps on USB 2.0 webcams due to isochronous bandwidth limits."
            ),
        )
        camera.add_row(SettingRow(
            _("Resolution"), _("Applies the next time you go live. 640 x 480 is the fastest."),
            self.cb_resolution, stacked=True,
        ))
        v.addWidget(camera)

        fallback = Card(_("When your face isn't swapped"))
        cur_mode = modules.globals.no_swap_fallback
        self.cb_no_swap = _combo(
            [_(label) for _value, label in FALLBACK_OPTIONS],
            FALLBACK_VALUES.index(cur_mode) if cur_mode in FALLBACK_VALUES else 0,
            self._on_no_swap_change,
            _(
                "What the live preview and virtual camera show when no face is "
                "being swapped (no face detected, or transparency at 0%). "
                "Choosing Real camera always shows the plain webcam."
            ),
        )
        fallback.add_row(SettingRow(
            _("Show instead"),
            _("Covers you when your face isn't detected, so your real face never leaks."),
            self.cb_no_swap, stacked=True,
        ))
        v.addWidget(fallback)

        output = Card(_("Output"))
        self.sw_vcam = self._switch(
            output, "virtual_camera", "OBS Virtual Camera",
            "Send the output to Zoom, Discord, OBS and other apps",
        )
        cur_color = modules.globals.vcam_color
        self.cb_vcam_color = _combo(
            [_(label) for _value, label in COLOR_MODES],
            COLOR_MODE_VALUES.index(cur_color) if cur_color in COLOR_MODE_VALUES else 0,
            self._on_vcam_color_change,
            _(
                "The virtual camera's picture can be read in different color "
                "formats, and every app guesses. Standard suits Zoom, Discord, "
                "Teams and browsers. Pick the one that matches the app showing "
                "the camera, e.g. an OBS Video Capture Device source set to "
                "Rec. 709 + Full range needs 'Rec. 709, full range'. "
                "Takes effect immediately."
            ),
        )
        output.add_row(SettingRow(
            _("Virtual camera colors"),
            _("Looks gray or washed out in an app? Match that app's color range."),
            self.cb_vcam_color, stacked=True,
        ))
        self.sw_mirror = self._switch(output, "live_mirror", "Mirror camera", "Flip the picture horizontally")
        self.sw_show_fps = self._switch(output, "show_fps", "Show FPS", "In the preview's LIVE badge")
        v.addWidget(output)

        swapping = Card(_("Swapping"))
        self.sw_many_faces = self._switch(
            swapping, "many_faces", "Swap every face", "Not just the main face in view"
        )
        self.sw_map_faces = self._switch(
            swapping, "map_faces", "Map faces", "Give different people different faces",
            on_change=self._on_map_faces_toggled,
        )
        v.addWidget(swapping)

        performance = Card(_("Performance"))
        self.sw_priority_boost = self._switch(
            performance, "priority_boost", "Stay fast while gaming",
            "Gives live mode priority on the CPU and graphics card so games don't slow it down",
            "While live, Windows is asked to run the face swap's graphics "
            "card work at high priority, the CPU priority is raised to "
            "above normal, and background power throttling is turned off. "
            "When a game still makes live slower than the camera, the "
            "occlusion masks refresh on alternate frames. Capping the game's "
            "frame rate helps most. Takes effect immediately.",
            on_change=self._on_priority_boost_toggled,
        )
        v.addWidget(performance)
        v.addStretch(1)
        return page

    # Enhance tab

    def _build_enhance_page(self) -> QWidget:
        page, v = _page()

        enhancer = Card(_("Face enhancer"))
        options = ["None", "GFPGAN", "GPEN-512", "GPEN-256"]
        initial = "None"
        if modules.globals.fp_ui.get("face_enhancer", False):
            initial = "GFPGAN"
        elif modules.globals.fp_ui.get("face_enhancer_gpen512", False):
            initial = "GPEN-512"
        elif modules.globals.fp_ui.get("face_enhancer_gpen256", False):
            initial = "GPEN-256"
        self.cb_enhancer = NoWheelComboBox()
        self.cb_enhancer.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cb_enhancer.addItems(options)
        self.cb_enhancer.setCurrentText(initial)
        self.cb_enhancer.currentTextChanged.connect(self._on_enhancer_change)
        self.cb_enhancer.setToolTip(_("Select a face enhancement model (None = no enhancement)"))
        enhancer.add_row(SettingRow(
            _("Model"), _("Sharper, cleaner faces. Costs FPS."), self.cb_enhancer, stacked=True
        ))
        v.addWidget(enhancer)

        blend = Card(_("Blend"))
        self.s_transparency = SliderRow(
            _("Transparency"), 0.0, 1.0, float(getattr(modules.globals, "opacity", 1.0)), 100,
            lambda value: f"{int(round(value * 100))}%",
            desc=_("0% shows your real face, 100% the swapped face"),
        )
        self.s_transparency.valueChanged.connect(self._on_transparency_change)
        blend.add_row(self.s_transparency)
        self.s_sharpness = SliderRow(
            _("Sharpness"), 0.0, 5.0, float(modules.globals.sharpness), 10,
            lambda value: f"{value:.1f}",
            tooltip=_("Sharpen the enhanced face output"),
        )
        self.s_sharpness.valueChanged.connect(self._on_sharpness_change)
        blend.add_row(self.s_sharpness)
        self.s_mouth = SliderRow(
            _("Mouth mask"), 0.0, 100.0, 0.0, 1,
            lambda value: _("Off") if value <= 0 else f"{int(value)}%",
            desc=_("Show your real mouth. Hold the slider to see the area."),
        )
        self.s_mouth.valueChanged.connect(self._on_mouth_mask_change)
        self.s_mouth.slider.sliderPressed.connect(self._on_mouth_mask_pressed)
        self.s_mouth.slider.sliderReleased.connect(self._on_mouth_mask_released)
        blend.add_row(self.s_mouth)
        v.addWidget(blend)

        masking = Card(_("Masking"))
        self.sw_occlusion = self._masking_switch(
            masking, "occlusion_mask", "xseg", "Keep hands & objects visible",
            "Hands, mics, hair, anything in front of your face stays real",
        )
        self.sw_real_mouth = self._masking_switch(
            masking, "real_mouth", "parser", "Real mouth",
            "Your own teeth and tongue show when your mouth opens",
        )
        self.sw_fit_outline = self._masking_switch(
            masking, "fit_face_outline", "xseg", "Fit to my face outline",
            "Cuts the swap to your own jaw and cheek line instead of the other person's",
        )
        v.addWidget(masking)

        corrections = Card(_("Corrections"))
        self.sw_poisson = self._switch(
            corrections, "poisson_blend", "Poisson blend", "Smoother face edges"
        )
        self.sw_color_fix = self._switch(
            corrections, "color_correction", "Fix blueish camera", "Corrects a blue or green color cast"
        )
        v.addWidget(corrections)

        detection = Card(_("Detection"))
        self._det_size_options = [160, 320, 640]
        cur_det = int(getattr(modules.globals, "det_size", modules.globals.DEFAULT_DET_SIZE))
        if cur_det not in self._det_size_options:
            cur_det = (modules.globals.DEFAULT_DET_SIZE
                       if modules.globals.DEFAULT_DET_SIZE in self._det_size_options
                       else self._det_size_options[-1])
        self.cb_det_size = _combo(
            [f"{s} x {s}" for s in self._det_size_options],
            self._det_size_options.index(cur_det),
            self._on_det_size_change,
            _(
                "Face detection input resolution. Lower = faster, less accurate at "
                "distance. Changes take effect on next face analyser init."
            ),
        )
        detection.add_row(SettingRow(
            _("Detection size"), _("Lower is faster but can miss small or distant faces."),
            self.cb_det_size, stacked=True,
        ))
        v.addWidget(detection)
        v.addStretch(1)
        return page

    # File tab

    def _build_file_page(self) -> QWidget:
        page, v = _page()

        target = Card(_("Target image or video"))
        self.target_label = _make_image_drop(_("No file chosen"), TARGET_PREVIEW_SIZE)
        target.add_widget(self.target_label, spacing_before=4)
        target.layout().setAlignment(self.target_label, Qt.AlignmentFlag.AlignHCenter)
        self.btn_select_target = QPushButton(_("Choose image or video"))
        self.btn_select_target.setIcon(glyph_icon("folder", COLORS["text"], 14))
        self.btn_select_target.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_select_target.setToolTip(_("Choose the target image or video to apply face swap to"))
        self.btn_select_target.clicked.connect(self._on_select_target)
        target.add_widget(self.btn_select_target, spacing_before=10)
        target.add_widget(QWidget(), spacing_before=4)
        v.addWidget(target)

        output = Card(_("Video output"))
        self.sw_keep_fps = self._switch(output, "keep_fps", "Keep original FPS", "Output keeps the source frame rate")
        self.sw_keep_audio = self._switch(output, "keep_audio", "Keep audio", "Copy the audio track into the output")
        self.sw_keep_frames = self._switch(output, "keep_frames", "Keep frames", "Leave extracted frames on disk")
        v.addWidget(output)

        actions = QHBoxLayout()
        actions.setSpacing(10)
        self.btn_preview = QPushButton(_("Preview"))
        self.btn_preview.setIcon(glyph_icon("view", COLORS["text"], 14))
        self.btn_preview.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_preview.setToolTip(_("Show/hide a preview of the processed output"))
        self.btn_preview.clicked.connect(self._on_toggle_preview)
        self.btn_start = QPushButton(_("Swap faces in file"))
        self.btn_start.setObjectName("primary")
        self.btn_start.setIcon(glyph_icon("play", "#ffffff", 14))
        self.btn_start.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_start.setToolTip(_("Begin processing the target image/video with the active face"))
        self.btn_start.clicked.connect(self._on_start)
        actions.addWidget(self.btn_preview, 1)
        actions.addWidget(self.btn_start, 2)
        v.addLayout(actions)

        hint = QLabel(_("Uses the active face. Turn on Map faces (Live tab) to choose a face per person."))
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        v.addWidget(hint)
        v.addStretch(1)
        return page

    # Hotkeys tab

    def _build_hotkeys_page(self) -> QWidget:
        page, v = _page()

        general = Card()
        self.sw_hotkeys = ToggleSwitch(self._library.hotkeys_enabled)
        self.sw_hotkeys.toggled.connect(self._on_hotkeys_enabled)
        desc = (
            _("Work even when Deep-Live-Cam is in the background (OBS, Discord, games).")
            if global_hotkeys_supported()
            else _("Work while a Deep-Live-Cam window is focused.")
        )
        general.add_row(SettingRow(_("Hotkeys"), desc, self.sw_hotkeys))
        v.addWidget(general)

        quick = Card(_("Quick switch"))
        for action, title, row_desc in (
            (ORIGINAL, _("Real camera"), _("Your normal webcam, no face swap")),
            (NEXT, _("Next face"), ""),
            (PREVIOUS, _("Previous face"), ""),
        ):
            button = HotkeyButton(self._library.hotkey_for(action))
            button.hotkeyChanged.connect(lambda combo, a=action: self._set_hotkey(a, combo))
            button.recordingChanged.connect(self._on_hotkey_recording)
            self._hotkey_buttons[action] = button
            quick.add_row(SettingRow(title, row_desc, button))
        v.addWidget(quick)

        self._face_hotkeys_card = Card(_("Faces"))
        self._face_hotkey_rows = QWidget()
        QVBoxLayout(self._face_hotkey_rows).setContentsMargins(0, 0, 0, 0)
        self._face_hotkeys_card.add_widget(self._face_hotkey_rows)
        v.addWidget(self._face_hotkeys_card)

        hint = QLabel(_("Click a hotkey, then press the keys. Esc cancels, Delete clears."))
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        v.addWidget(hint)
        v.addStretch(1)
        return page

    def _rebuild_face_hotkey_rows(self) -> None:
        old = self._face_hotkey_rows
        new = QWidget()
        rows = QVBoxLayout(new)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(0)
        self._face_hotkey_buttons.clear()
        if not self._library.faces:
            empty = QLabel(_("Add faces on the left and they show up here."))
            empty.setObjectName("rowDesc")
            empty.setWordWrap(True)
            empty.setContentsMargins(0, 8, 0, 8)
            rows.addWidget(empty)
        for i, face in enumerate(self._library.faces):
            if i:
                line = QFrame()
                line.setObjectName("divider")
                rows.addWidget(line)
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 7, 0, 7)
            h.setSpacing(10)
            thumb = QLabel()
            thumb.setFixedSize(30, 30)
            pixmap = self._thumbnail(face.path) if face.exists() else None
            if pixmap is None:
                pixmap = placeholder_tile(30, "person", 7, accent=False)
            else:
                pixmap = pixmap.scaled(
                    60, 60, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                    Qt.TransformationMode.SmoothTransformation,
                )
                pixmap.setDevicePixelRatio(2)
            thumb.setPixmap(rounded_pixmap(pixmap, 7))
            h.addWidget(thumb)
            name = QLabel(face.name)
            name.setObjectName("rowTitle")
            name.setMinimumWidth(40)
            name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            name.setToolTip(face.name)
            h.addWidget(name, 1)
            button = HotkeyButton(face.hotkey)
            button.hotkeyChanged.connect(lambda combo, a=face.action: self._set_hotkey(a, combo))
            button.recordingChanged.connect(self._on_hotkey_recording)
            self._face_hotkey_buttons[face.action] = button
            h.addWidget(button)
            rows.addWidget(row)
        self._face_hotkeys_card.layout().replaceWidget(old, new)
        old.deleteLater()
        self._face_hotkey_rows = new

    # ── active face ──────────────────────────────────────────────────────

    def _restore_active_face(self) -> None:
        active = self._library.active
        if active == ORIGINAL:
            modules.globals.live_passthrough = True
            return
        face = self._library.find(active)
        if face is not None and face.exists():
            modules.globals.source_path = face.path
            modules.globals.live_passthrough = False

    def activate(self, key: str) -> None:
        """Make a library entry the live source (ORIGINAL = real camera)."""
        global _RECENT_SOURCE_DIR
        if key == ORIGINAL:
            modules.globals.live_passthrough = True
            self._library.active = ORIGINAL
            update_status(_("Showing your real camera (no face swap)"))
        else:
            face = self._library.find(key)
            if face is None:
                return
            if not face.exists():
                update_status(_("Image not found:") + f" {face.path}")
                return
            modules.globals.source_path = face.path
            modules.globals.live_passthrough = False
            self._library.active = face.id
            _RECENT_SOURCE_DIR = os.path.dirname(face.path)
            update_status(_("Face:") + f" {face.name}")
        self._library.save()
        self._refresh_active()

    def on_external_source(self) -> None:
        modules.globals.live_passthrough = False
        self._library.active = None
        self._library.save()
        self._refresh_active()

    def _refresh_active(self) -> None:
        active = self._library.active
        for key, card in self._face_cards.items():
            card.set_active(key == active)
        face = self._library.find(active)
        if modules.globals.live_passthrough:
            self.source_label.setPixmap(placeholder_tile(_AvatarLabel.SIZE, "camera", 0))
            self._active_name.setText(_("Real camera"))
        elif face is not None:
            pixmap = self._thumbnail(face.path)
            self.source_label.setPixmap(pixmap or placeholder_tile(_AvatarLabel.SIZE, "person", 0, False))
            self._active_name.setText(face.name)
        elif modules.globals.source_path and os.path.isfile(modules.globals.source_path):
            self.source_label.setPixmap(
                load_thumbnail(modules.globals.source_path, _AvatarLabel.SIZE)
                or placeholder_tile(_AvatarLabel.SIZE, "person", 0, False)
            )
            name = os.path.basename(modules.globals.source_path)
            if name.startswith("deep_live_cam_random_face"):
                name = _("Random face")
            self._active_name.setText(name)
        else:
            self.source_label.setPixmap(placeholder_tile(_AvatarLabel.SIZE, "person", 0, False))
            self._active_name.setText(_("None"))
        if self._live_view is not None:
            self._live_view.set_caption(self._active_name.text())

    # ── face library actions ─────────────────────────────────────────────

    def _on_add_faces(self) -> None:
        paths, _filter = QFileDialog.getOpenFileNames(
            self, _("Add face images"), _RECENT_SOURCE_DIR or "", _IMAGE_FILE_FILTER,
        )
        if paths:
            self._add_face_paths(paths)

    def _add_face_paths(self, paths: List[str]) -> None:
        global _RECENT_SOURCE_DIR
        added = []
        first = None
        for path in paths:
            if not is_image(path):
                continue
            entry, is_new = self._library.add(path)
            first = first or entry
            if is_new:
                added.append(entry)
            _RECENT_SOURCE_DIR = os.path.dirname(path)
        if first is None:
            update_status(_("Those files aren't images Deep-Live-Cam can read."))
            return
        self._library.save()
        self._rebuild_faces()
        self._apply_hotkeys()
        nothing_active = self._library.active is None and not modules.globals.source_path
        if nothing_active:
            self.activate(first.id)
        if added:
            update_status(
                _("Added") + f" {len(added)} " + (_("face") if len(added) == 1 else _("faces"))
            )
        else:
            update_status(_("Already in your library"))

    def _show_face_menu(self, key: str, pos: QPoint) -> None:
        menu = QMenu(self)
        face = self._library.find(key)
        action_id = ORIGINAL if key == ORIGINAL else (face.action if face else None)
        if action_id is None:
            return
        use = menu.addAction(_("Show real camera") if key == ORIGINAL else _("Use this face"))
        set_key = menu.addAction(_("Set hotkey…"))
        clear_key = menu.addAction(_("Clear hotkey"))
        clear_key.setEnabled(bool(self._library.hotkey_for(action_id)))
        rename = left = right = folder = remove = None
        if face is not None:
            menu.addSeparator()
            rename = menu.addAction(_("Rename…"))
            left = menu.addAction(_("Move left"))
            right = menu.addAction(_("Move right"))
            index = self._library.faces.index(face)
            left.setEnabled(index > 0)
            right.setEnabled(index < len(self._library.faces) - 1)
            folder = menu.addAction(_("Show in folder"))
            menu.addSeparator()
            remove = menu.addAction(_("Remove from library"))
        chosen = menu.exec(pos)
        if chosen is None:
            return
        if chosen is use:
            self.activate(key)
        elif chosen is set_key:
            QTimer.singleShot(0, lambda: self._record_hotkey_for(action_id))
        elif chosen is clear_key:
            self._set_hotkey(action_id, "")
        elif chosen is rename and face is not None:
            name, ok = QInputDialog.getText(self, _("Rename face"), _("Name:"), text=face.name)
            if ok and name.strip():
                face.name = name.strip()
                self._library.save()
                self._rebuild_faces()
        elif chosen in (left, right) and face is not None:
            self._library.move(face.id, -1 if chosen is left else 1)
            self._library.save()
            self._rebuild_faces()
        elif chosen is folder and face is not None:
            _show_in_folder(face.path)
        elif chosen is remove and face is not None:
            self._library.remove(face.id)
            self._library.save()
            self._rebuild_faces()
            self._apply_hotkeys()
            update_status(_("Removed from library (the image file was not deleted):") + f" {face.name}")

    def _record_hotkey_for(self, action: str) -> None:
        button = self._hotkey_buttons.get(action) or self._face_hotkey_buttons.get(action)
        if button is None:
            return
        self._nav.set_current(HOTKEYS_TAB)
        self._stack.setCurrentIndex(HOTKEYS_TAB)
        scroll = self._stack.currentWidget()
        if isinstance(scroll, QScrollArea):
            scroll.ensureWidgetVisible(button)
        button.start_recording()

    # ── hotkeys ──────────────────────────────────────────────────────────

    def _init_hotkeys(self) -> None:
        if global_hotkeys_supported():
            try:
                self._hotkeys = Win32GlobalHotkeys(MainWindow._emit_hotkey)
            except Exception as error:
                print(f"[hotkeys] Global hotkeys unavailable ({error}); using in-app shortcuts.")
        if self._hotkeys is None:
            self._hotkeys = _QtShortcutHotkeys(self, self._on_hotkey)
        self._apply_hotkeys()

    @staticmethod
    def _emit_hotkey(action: str) -> None:
        # Runs on the hotkey thread; the bridge hands it to the UI thread.
        if _BRIDGE is not None:
            _BRIDGE.hotkeyTriggered.emit(action)

    def _apply_hotkeys(self) -> None:
        if self._hotkeys is None:
            return
        bindings = self._library.bindings() if self._library.hotkeys_enabled else {}
        self._hotkey_errors = self._hotkeys.set_bindings(bindings) or {}
        self._refresh_hotkey_ui()

    def _refresh_hotkey_ui(self) -> None:
        errors = self._hotkey_errors
        for key, card in self._face_cards.items():
            action = ORIGINAL if key == ORIGINAL else FACE_PREFIX + key
            card.set_hotkey(self._library.hotkey_for(action), errors.get(action, ""))
        for action, button in list(self._hotkey_buttons.items()) + list(self._face_hotkey_buttons.items()):
            if not button.is_recording():
                button.set_hotkey(self._library.hotkey_for(action))
                button.set_error(errors.get(action, ""))
        if not self._library.hotkeys_enabled:
            text = _("Hotkeys off")
        else:
            bound = len(self._library.bindings())
            working = bound - len(errors)
            scope = _("global") if isinstance(self._hotkeys, Win32GlobalHotkeys) else _("in-app")
            text = f"{working} {scope} " + (_("hotkey") if working == 1 else _("hotkeys"))
            if errors:
                text += "  ·  " + f"{len(errors)} " + _("in use by other apps")
        self._hotkey_status.setText(text)

    def _set_hotkey(self, action: str, combo: str) -> None:
        taken_from = self._library.set_hotkey(action, combo)
        self._library.save()
        self._apply_hotkeys()
        label = self._library.label_for(action)
        if not combo:
            update_status(_("Hotkey cleared:") + f" {label}")
            return
        message = f"{label}: {combo}"
        if taken_from:
            message += "  (" + _("moved from") + f" {self._library.label_for(taken_from)})"
        if action in self._hotkey_errors:
            message += "  — " + _("already used by another app, pick another")
        update_status(message)

    def _on_hotkey_recording(self, recording: bool) -> None:
        if self._hotkeys is None:
            return
        if recording:
            self._hotkeys.suspend()
        else:
            self._hotkey_errors = self._hotkeys.resume() or {}
            self._refresh_hotkey_ui()

    def _on_hotkeys_enabled(self, enabled: bool) -> None:
        self._library.hotkeys_enabled = enabled
        self._library.save()
        self._apply_hotkeys()

    def _on_hotkey(self, action: str) -> None:
        if not self._library.hotkeys_enabled:
            return
        if action == ORIGINAL:
            self.activate(ORIGINAL)
        elif action in (NEXT, PREVIOUS):
            face = self._library.cycle(1 if action == NEXT else -1)
            if face is None:
                update_status(_("Add some faces first"))
            else:
                self.activate(face.id)
        elif action.startswith(FACE_PREFIX):
            self.activate(action[len(FACE_PREFIX):])

    # ── live state ───────────────────────────────────────────────────────

    def set_live_state(self, live: bool) -> None:
        self._live = live
        self.btn_live.setText(_("Stop Live") if live else _("Go Live"))
        self.btn_live.setIcon(glyph_icon("stop" if live else "play", "#ffffff", 14))
        self.btn_live.setProperty("live", live)
        repolish(self.btn_live)
        self._live_pill.setProperty("live", live)
        repolish(self._live_pill)
        if live:
            modules.globals.live_fps = 0.0
            self._live_timer.start()
        else:
            self._live_timer.stop()
        self._refresh_live_pill()

    def _refresh_live_pill(self) -> None:
        if not self._live:
            self._live_pill.setText(_("OFFLINE"))
            return
        fps = modules.globals.live_fps
        self._live_pill.setText(f"● LIVE  {fps:.0f} FPS" if fps > 0 else "● LIVE")

    # ── docked live preview ──────────────────────────────────────────────

    def show_live_view(self, view: "WebcamPreviewWindow") -> None:
        """Dock a new live session's view at the top of the settings column."""
        self._live_view = view
        view.popOutRequested.connect(self._pop_out_live_view)
        view.dockRequested.connect(self._dock_live_view)
        view.hideRequested.connect(lambda: self._set_preview_collapsed(True))
        view.set_caption(self._active_name.text())
        self._dock_live_view()

    def _dock_live_view(self) -> None:
        view = self._live_view
        if view is None:
            return
        view.setParent(self._preview_card)
        self._preview_host.addWidget(view)
        view.set_docked(True)
        width = SETTINGS_PANEL_WIDTH - 28  # panel + wrap margins
        aspect = view.aspect or 4 / 3
        self._preview_card.setFixedHeight(int(min(300, max(150, width / aspect))) + 2)
        self._set_preview_collapsed(self._preview_collapsed)

    def _pop_out_live_view(self) -> None:
        view = self._live_view
        if view is None:
            return
        self._preview_host.removeWidget(view)
        view.setParent(None, Qt.WindowType.Window)
        view.set_docked(False)
        view.setWindowTitle("Live Preview")
        view.resize(int(400 * (view.aspect or 4 / 3)), 400)
        view.show()
        view.raise_()
        view.activateWindow()
        self._preview_card.hide()
        self._show_preview_bar(_("Preview is in its own window"), _("Bring back"))

    def _set_preview_collapsed(self, collapsed: bool) -> None:
        self._preview_collapsed = collapsed
        view = self._live_view
        if view is None or view.is_popped_out():
            return
        self._preview_card.setVisible(not collapsed)
        view.setVisible(not collapsed)
        if collapsed:
            self._show_preview_bar(_("Preview hidden, still live"), _("Show"))
        else:
            self._preview_bar.hide()

    def _show_preview_bar(self, text: str, button: str) -> None:
        self._preview_bar_text.setText(text)
        self._preview_bar_button.setText(button)
        self._preview_bar.show()

    def _on_preview_bar_button(self) -> None:
        view = self._live_view
        if view is None:
            return
        if view.is_popped_out():
            self._dock_live_view()
        else:
            self._set_preview_collapsed(False)

    def on_live_view_closed(self, view: "WebcamPreviewWindow") -> None:
        if view is not self._live_view:
            return
        self._live_view = None
        self._preview_host.removeWidget(view)
        self._preview_card.hide()
        self._preview_bar.hide()
        view.deleteLater()

    # ── settings handlers ────────────────────────────────────────────────

    def _on_resolution_change(self, idx: int) -> None:
        if 0 <= idx < len(self._resolution_options):
            _label, wh = self._resolution_options[idx]
            modules.globals.capture_resolution = wh
            save_switch_states()
            # Pre-translate the static template; append the dynamic size after
            # so the message still participates in localization (update_status
            # only translates whole-string keys).
            update_status(
                _("Capture resolution set (applies on next Live start):")
                + f" {wh[0]}x{wh[1]}"
            )

    def _on_det_size_change(self, idx: int) -> None:
        if 0 <= idx < len(self._det_size_options):
            v = self._det_size_options[idx]
            modules.globals.det_size = v
            reset_face_analyser()
            save_switch_states()
            update_status(
                _("Face detection size set (analyser re-inits on next call):")
                + f" {v}x{v}"
            )

    def _on_vcam_color_change(self, idx: int) -> None:
        if 0 <= idx < len(COLOR_MODES):
            value, label = COLOR_MODES[idx]
            modules.globals.vcam_color = value
            save_switch_states()
            update_status(_("Virtual camera colors:") + f" {_(label)}")

    def _on_no_swap_change(self, idx: int) -> None:
        if 0 <= idx < len(FALLBACK_OPTIONS):
            value, label = FALLBACK_OPTIONS[idx]
            modules.globals.no_swap_fallback = value
            save_switch_states()
            update_status(_("If swap stops:") + f" {_(label)}")

    def set_status(self, text: str) -> None:
        self._status_label.setText(text)

    def _on_select_target(self) -> None:
        global _RECENT_TARGET_DIR
        if _PREVIEW is not None:
            _PREVIEW.hide()
        path, _filter = QFileDialog.getOpenFileName(
            self, _("select an target image or video"),
            _RECENT_TARGET_DIR or "",
            _MEDIA_FILE_FILTER,
        )
        if not path:
            return
        if is_image(path):
            modules.globals.target_path = path
            _RECENT_TARGET_DIR = os.path.dirname(path)
            self.target_label.setPixmap(
                rounded_pixmap(render_image_preview(path, TARGET_PREVIEW_SIZE), 10)
            )
            self.target_label.setText("")
        elif is_video(path):
            modules.globals.target_path = path
            _RECENT_TARGET_DIR = os.path.dirname(path)
            pm = render_video_preview(path, TARGET_PREVIEW_SIZE)
            if pm:
                self.target_label.setPixmap(rounded_pixmap(pm, 10))
                self.target_label.setText("")
        else:
            modules.globals.target_path = None
            self.target_label.clear()
            self.target_label.setText(_("No file chosen"))

    def _on_random_face(self) -> None:
        if _PREVIEW is not None:
            _PREVIEW.hide()
        try:
            response = requests.get(
                "https://thispersondoesnotexist.com/random-person.jpeg",
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=10,
            )
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            if not content_type.startswith("image/"):
                raise ValueError(f"expected an image, got {content_type!r}")
            temp_path = os.path.join(tempfile.gettempdir(), "deep_live_cam_random_face.jpg")
            staging_path = f"{temp_path}.part"
            # Download into a staging file and validate there. Writing straight
            # to temp_path would destroy the image currently in use whenever a
            # later fetch comes back bad, and content-type alone does not prove
            # the bytes decode.
            try:
                with open(staging_path, "wb") as f:
                    f.write(response.content)
                pixmap = render_image_preview(staging_path, (200, 200))
                if imread_unicode(staging_path) is None:
                    raise ValueError("downloaded image could not be decoded")
                os.replace(staging_path, temp_path)
            except Exception:
                try:
                    os.remove(staging_path)
                except OSError:
                    pass
                raise
            modules.globals.source_path = temp_path
            modules.globals.live_passthrough = False
            self.source_label.setPixmap(pixmap)
            self.source_label.setText("")
            _source_changed_outside_library()
        except Exception as exc:
            print(f"Failed to fetch random face: {exc}")
            update_status("Could not fetch a random face (check your internet connection)")

    def _on_map_faces_toggled(self, value: bool) -> None:
        if not value:
            close_mapper_window()

    def _on_priority_boost_toggled(self, value: bool) -> None:
        # Applies to the running session right away; the next one reads the
        # global in _open_webcam_preview.
        if _WEBCAM_PREVIEW is not None:
            summary = _WEBCAM_PREVIEW.apply_priority_boost(value)
            if summary:
                update_status(summary)

    def _on_enhancer_change(self, choice: str) -> None:
        key_map = {
            "None": None,
            "GFPGAN": "face_enhancer",
            "GPEN-512": "face_enhancer_gpen512",
            "GPEN-256": "face_enhancer_gpen256",
        }
        for key in ("face_enhancer", "face_enhancer_gpen256", "face_enhancer_gpen512"):
            _update_tumbler(key, False)
        selected = key_map.get(choice)
        if selected:
            _update_tumbler(selected, True)
        save_switch_states()

    def _on_transparency_change(self, value: float) -> None:
        modules.globals.opacity = value
        pct = int(round(value * 100))
        if pct == 0:
            modules.globals.fp_ui["face_enhancer"] = False
            update_status("Transparency set to 0% - Face swapping disabled.")
        elif pct == 100:
            modules.globals.face_swapper_enabled = True
            update_status("Transparency set to 100%.")
        else:
            modules.globals.face_swapper_enabled = True
            update_status(f"Transparency set to {pct}%")

    def _on_sharpness_change(self, value: float) -> None:
        modules.globals.sharpness = value
        update_status(f"Sharpness set to {value:.1f}")

    def _on_mouth_mask_change(self, value: float) -> None:
        modules.globals.mouth_mask_size = value
        modules.globals.mouth_mask = value > 0
        if value <= 0:
            modules.globals.show_mouth_mask_box = False

    def _on_mouth_mask_pressed(self) -> None:
        if modules.globals.mouth_mask_size > 0:
            modules.globals.show_mouth_mask_box = True

    def _on_mouth_mask_released(self) -> None:
        modules.globals.show_mouth_mask_box = False

    def _has_face_for_file(self) -> bool:
        if modules.globals.map_faces:
            return True
        if modules.globals.live_passthrough or not modules.globals.source_path:
            update_status("Pick a face on the left first (Real camera has no face to swap in).")
            return False
        return True

    def _on_start(self) -> None:
        if _MAPPER is not None and _MAPPER.isVisible():
            update_status("Please complete pop-up or close it.")
            return
        if not modules.globals.target_path:
            update_status("Choose a target image or video first.")
            return
        if not self._has_face_for_file():
            return
        if modules.globals.map_faces:
            modules.globals.source_target_map = []
            if is_image(modules.globals.target_path):
                update_status("Getting unique faces")
                get_unique_faces_from_target_image()
            elif is_video(modules.globals.target_path):
                update_status("Getting unique faces")
                get_unique_faces_from_target_video()
            if modules.globals.source_target_map:
                _open_mapper_dialog(self._start_cb, modules.globals.source_target_map)
            else:
                update_status("No faces found in target")
        else:
            self._select_output_and_start()

    def _select_output_and_start(self) -> None:
        global _RECENT_OUTPUT_DIR
        if is_image(modules.globals.target_path):
            path, _f = QFileDialog.getSaveFileName(
                self, _("save image output file"),
                os.path.join(_RECENT_OUTPUT_DIR or "", "output.png"),
                _IMAGE_FILE_FILTER,
            )
        elif is_video(modules.globals.target_path):
            path, _f = QFileDialog.getSaveFileName(
                self, _("save video output file"),
                os.path.join(_RECENT_OUTPUT_DIR or "", "output.mp4"),
                _VIDEO_FILE_FILTER,
            )
        else:
            return
        if path:
            modules.globals.output_path = path
            _RECENT_OUTPUT_DIR = os.path.dirname(path)
            self._start_cb()

    def _on_toggle_preview(self) -> None:
        if _PREVIEW is None:
            return
        if _PREVIEW.isVisible():
            _PREVIEW.hide()
            return
        if not modules.globals.target_path:
            update_status("Choose a target image or video first.")
            return
        if modules.globals.live_passthrough or not modules.globals.source_path:
            update_status("Pick a face on the left first (Real camera has no face to swap in).")
            return
        _PREVIEW.init_for_target()
        _PREVIEW.refresh_frame(0)
        _PREVIEW.show()

    def _on_live(self) -> None:
        if self._live and _WEBCAM_PREVIEW is not None:
            _WEBCAM_PREVIEW.stop()
            return
        idx = self.cb_camera.currentIndex()
        if idx < 0 or idx >= len(self._camera_indices):
            update_status("No camera available")
            return
        camera_index = self._camera_indices[idx]
        modules.globals.camera_name = self._camera_names[idx]
        save_switch_states()
        if _LIVE_MAPPER is not None and _LIVE_MAPPER.isVisible():
            update_status("Source x Target Mapper is already open.")
            _LIVE_MAPPER.raise_()
            return
        if not modules.globals.map_faces:
            if modules.globals.source_path is None and not modules.globals.live_passthrough:
                update_status("Pick a face on the left first (or Real camera)")
                return
            update_status("Loading face models…")
            # Load even for Real camera, so a hotkey to a face later is instant.
            from modules.face_analyser import get_face_analyser
            from modules.processors.frame.face_swapper import get_face_swapper
            get_face_analyser()
            get_face_swapper()
            _open_webcam_preview(camera_index)
            update_status("Live")
        else:
            modules.globals.source_target_map = []
            _open_live_mapper_dialog(camera_index, modules.globals.source_target_map)

    def closeEvent(self, event):
        if self._hotkeys is not None:
            try:
                self._hotkeys.stop()
            except Exception:
                pass
        # Treat OS-level close as Destroy click
        self._destroy_cb()
        event.accept()


def _update_tumbler(var: str, value: bool) -> None:
    modules.globals.fp_ui[var] = value
    save_switch_states()
    # If we're currently in a live preview, refresh frame processors so
    # toggling enhancers takes effect immediately.
    if _WEBCAM_PREVIEW is not None:
        get_frame_processors_modules(modules.globals.frame_processors)


# ─── preview window (still-image / video scrub) ──────────────────────────


class PreviewWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(_("Preview"))
        self.setObjectName("root")
        self.resize(PREVIEW_DEFAULT_WIDTH, PREVIEW_DEFAULT_HEIGHT)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 8)

        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self._image_label, 1)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, 0)
        self._slider.valueChanged.connect(self.refresh_frame)
        layout.addWidget(self._slider)

    def init_for_target(self) -> None:
        if is_image(modules.globals.target_path):
            self._slider.hide()
        elif is_video(modules.globals.target_path):
            total = get_video_frame_total(modules.globals.target_path)
            self._slider.setRange(0, max(0, total - 1))
            self._slider.setValue(0)
            self._slider.show()

    def refresh_frame(self, frame_number: int = 0) -> None:
        if not (modules.globals.source_path and modules.globals.target_path):
            return
        update_status("Processing...")
        temp_frame = get_video_frame(modules.globals.target_path, frame_number)
        if modules.globals.nsfw_filter and check_and_ignore_nsfw(temp_frame):
            return
        source_frame = imread_unicode(modules.globals.source_path)
        if source_frame is None:
            update_status(
                f"Could not read source image: {modules.globals.source_path}"
            )
            return
        from modules.processors.frame.core import get_frame_processors_modules as _gfpm
        for fp in _gfpm(modules.globals.frame_processors):
            temp_frame = fp.process_frame(get_one_face(source_frame), temp_frame)
        # Fit to current widget size while preserving aspect ratio.
        h, w = temp_frame.shape[:2]
        bound_w = min(PREVIEW_MAX_WIDTH, max(self.width(), PREVIEW_DEFAULT_WIDTH))
        bound_h = min(PREVIEW_MAX_HEIGHT, max(self.height(), PREVIEW_DEFAULT_HEIGHT))
        ratio = min(bound_w / w, bound_h / h)
        new_size = (max(1, int(w * ratio)), max(1, int(h * ratio)))
        temp_frame = cv2.resize(temp_frame, new_size, interpolation=cv2.INTER_LANCZOS4)
        self._image_label.setPixmap(_bgr_to_qpixmap(temp_frame))
        update_status("Processing succeed!")


# ─── webcam preview window ───────────────────────────────────────────────


class _CaptureWorker(QThread):
    """Reads frames from the camera into a bounded queue. Drops on overflow."""

    def __init__(self, cap, capture_queue: queue.Queue, stop_event: threading.Event):
        super().__init__()
        self._cap = cap
        self._queue = capture_queue
        self._stop = stop_event

    def run(self) -> None:
        while not self._stop.is_set():
            ret, frame = self._cap.read()
            if not ret:
                self._stop.set()
                break
            try:
                self._queue.put_nowait(frame)
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(frame)
                except queue.Full:
                    pass


def _swap_possible(source_face) -> bool:
    """True if swap_face would really change the frame for this source."""
    return (
        source_face is not None
        and getattr(source_face, "normed_embedding", None) is not None
        and getattr(modules.globals, "opacity", 1.0) > 0
    )


class _ProcessingWorker(QThread):
    """Pulls raw frames, runs detect/swap/enhance, pushes processed frames."""

    def __init__(self, capture_queue, processed_queue, stop_event, camera_fps: float):
        super().__init__()
        self._cq = capture_queue
        self._pq = processed_queue
        self._stop = stop_event
        self._fps = camera_fps

    def run(self) -> None:
        frame_processors = get_frame_processors_modules(modules.globals.frame_processors)
        source_image = None
        last_source_path = None
        reported_source_error = None
        reported_no_face = None
        # path -> ((mtime_ns, size), face). Hotkeys flip between a handful of
        # faces; re-running full face analysis on each switch is wasted work.
        source_face_cache = {}
        prev_time = time.time()
        fps_update_interval = 0.5
        frame_count = 0
        fps = 0.0
        det_count = 0
        cached_target_face = None
        cached_many_faces = None
        det_interval = max(1, round(self._fps * 0.08))
        vcam = None  # opened lazily; the toggle can change while live
        no_swap_guard = NoSwapGuard(self._fps)
        # "Stay fast while gaming": notices when a game holding the GPU makes
        # frames slower than the camera, so the masks can lighten up.
        load_monitor = LoadMonitor(self._fps)
        modules.globals.live_gpu_busy = False
        told_busy = False  # the "cap your game's frame rate" tip, once per session

        while not self._stop.is_set():
            try:
                frame = self._cq.get(timeout=0.05)
            except queue.Empty:
                continue
            # When processing falls behind the camera (a game holding the GPU),
            # work on the newest frame rather than one that is already stale.
            try:
                while True:
                    frame = self._cq.get_nowait()
            except queue.Empty:
                pass
            frame_started = time.perf_counter()

            swapped = False  # did a face swap actually land on this frame?
            temp_frame = frame
            if modules.globals.live_mirror:
                temp_frame = gpu_flip(temp_frame, 1)

            passthrough = modules.globals.live_passthrough
            if passthrough:
                # "Real camera": plain webcam, no detection, no swap. Drop the
                # cached detections so the first swapped frame after leaving
                # passthrough detects afresh instead of pasting a stale box.
                cached_target_face = None
                cached_many_faces = None
                det_count = det_interval - 1
            elif not modules.globals.map_faces:
                if modules.globals.source_path and (
                    modules.globals.source_path != last_source_path
                ):
                    source_frame = imread_unicode(modules.globals.source_path)
                    if source_frame is None:
                        # Clear the cached path along with the image. It keeps
                        # a source that is only transiently unreadable (still
                        # being written, on a volume that just went away) from
                        # being given up on, and it keeps a bad pick from
                        # sticking: with the path cached, A -> unreadable B -> A
                        # never reloaded A, so swapping stayed off. Retrying
                        # every frame is cheap; the message is reported once per
                        # path so it cannot flood the status line.
                        source_image = None
                        last_source_path = None
                        if reported_source_error != modules.globals.source_path:
                            reported_source_error = modules.globals.source_path
                            update_status(
                                f"Could not read source image: {modules.globals.source_path}"
                            )
                    else:
                        path = modules.globals.source_path
                        last_source_path = path
                        reported_source_error = None
                        try:
                            stat = os.stat(path)
                            signature = (stat.st_mtime_ns, stat.st_size)
                        except OSError:
                            signature = None
                        cached = source_face_cache.get(path)
                        if signature is not None and cached and cached[0] == signature:
                            source_image = cached[1]
                        else:
                            source_image = get_one_face(source_frame)
                            if signature is not None and source_image is not None:
                                source_face_cache[path] = (signature, source_image)
                        if source_image is None and reported_no_face != path:
                            reported_no_face = path
                            update_status(
                                "No face found in that image: "
                                + os.path.basename(path)
                            )

                det_count += 1
                if det_count % det_interval == 0:
                    if modules.globals.many_faces:
                        cached_target_face = None
                        cached_many_faces = detect_many_faces_fast(temp_frame)
                    else:
                        cached_target_face = detect_one_face_fast(temp_frame)
                        cached_many_faces = None

                cached_faces = None
                if cached_many_faces:
                    cached_faces = cached_many_faces
                elif cached_target_face is not None:
                    cached_faces = [cached_target_face]

                # Fast detection skips the 2d106 landmark model, but the mouth
                # mask needs it. Attach landmarks on demand (computed once per
                # detection cycle — the helper no-ops if already present).
                if modules.globals.mouth_mask and cached_faces:
                    ensure_landmarks(temp_frame, cached_faces)

                for fp in frame_processors:
                    if fp.NAME == "DLC.FACE-ENHANCER":
                        if modules.globals.fp_ui["face_enhancer"]:
                            temp_frame = fp.process_frame(
                                None, temp_frame, detected_faces=cached_faces
                            )
                    elif fp.NAME == "DLC.FACE-ENHANCER-GPEN256":
                        if modules.globals.fp_ui.get("face_enhancer_gpen256", False):
                            temp_frame = fp.process_frame(
                                None, temp_frame, detected_faces=cached_faces
                            )
                    elif fp.NAME == "DLC.FACE-ENHANCER-GPEN512":
                        if modules.globals.fp_ui.get("face_enhancer_gpen512", False):
                            temp_frame = fp.process_frame(
                                None, temp_frame, detected_faces=cached_faces
                            )
                    elif fp.NAME == "DLC.FACE-SWAPPER":
                        swapped_bboxes = []
                        bad_before = getattr(fp, "bad_swaps", 0)
                        if modules.globals.many_faces and cached_many_faces:
                            result = temp_frame.copy()
                            for t_face in cached_many_faces:
                                result = fp.swap_face(source_image, t_face, result)
                                if hasattr(t_face, "bbox") and t_face.bbox is not None:
                                    swapped_bboxes.append(t_face.bbox.astype(int))
                            temp_frame = result
                        elif cached_target_face is not None:
                            temp_frame = fp.swap_face(
                                source_image, cached_target_face, temp_frame
                            )
                            if (
                                hasattr(cached_target_face, "bbox")
                                and cached_target_face.bbox is not None
                            ):
                                swapped_bboxes.append(cached_target_face.bbox.astype(int))
                        temp_frame = fp.apply_post_processing(temp_frame, swapped_bboxes)
                        # A face the model failed on was left unswapped:
                        # treat the frame as not swapped, so the no-swap
                        # fallback hides it.
                        swapped = (
                            bool(swapped_bboxes)
                            and _swap_possible(source_image)
                            and getattr(fp, "bad_swaps", 0) == bad_before
                        )
                    else:
                        temp_frame = fp.process_frame(source_image, temp_frame)
            else:
                modules.globals.target_path = None
                for fp in frame_processors:
                    if fp.NAME == "DLC.FACE-ENHANCER":
                        if modules.globals.fp_ui["face_enhancer"]:
                            temp_frame = fp.process_frame_v2(temp_frame)
                    elif fp.NAME in ("DLC.FACE-ENHANCER-GPEN256", "DLC.FACE-ENHANCER-GPEN512"):
                        fp_key = fp.NAME.split(".")[-1].lower().replace("-", "_")
                        if modules.globals.fp_ui.get(fp_key, False):
                            temp_frame = fp.process_frame_v2(temp_frame)
                    elif fp.NAME == "DLC.FACE-SWAPPER":
                        # Mapped mode gives no "swapped" result, so compare
                        # against a copy (the swapper may write in place).
                        before = temp_frame.copy()
                        temp_frame = fp.process_frame_v2(temp_frame)
                        swapped = (
                            getattr(modules.globals, "opacity", 1.0) > 0
                            and not np.array_equal(before, temp_frame)
                        )
                    else:
                        temp_frame = fp.process_frame_v2(temp_frame)

            if passthrough:
                no_swap_guard.reset()
            else:
                temp_frame = no_swap_guard.apply(
                    temp_frame, swapped, modules.globals.no_swap_fallback
                )

            current_time = time.time()
            frame_count += 1
            if current_time - prev_time >= fps_update_interval:
                fps = frame_count / (current_time - prev_time)
                frame_count = 0
                prev_time = current_time
                modules.globals.live_fps = fps

            # Feed the virtual webcam before the FPS overlay so other apps get a clean image.
            if modules.globals.virtual_camera:
                if vcam is None:
                    vcam = VirtualCameraOutput(self._fps)
                vcam.send(temp_frame, modules.globals.vcam_color)
            elif vcam is not None:
                vcam.close()
                vcam = None

            # FPS is shown in the preview's LIVE badge (see _VideoView), not
            # burned into the frame, so it can't cover the badge or the face.

            if modules.globals.priority_boost:
                busy = load_monitor.update(time.perf_counter() - frame_started)
            else:
                busy = False
                load_monitor.reset()
            if busy != modules.globals.live_gpu_busy:
                modules.globals.live_gpu_busy = busy
                if busy:
                    print(
                        "[webcam] Frames are slower than the camera (is a game "
                        "using the graphics card?): occlusion masks now refresh "
                        "on alternate frames",
                        flush=True,
                    )
                    if not told_busy:
                        told_busy = True
                        update_status(
                            "Live is slower than your camera. If a game is running, "
                            "cap its frame rate (for example to your monitor's refresh "
                            "rate) so the graphics card has room for the face swap."
                        )
                else:
                    print("[webcam] Keeping up again: masks refresh every frame", flush=True)

            try:
                self._pq.put_nowait(temp_frame)
            except queue.Full:
                try:
                    self._pq.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._pq.put_nowait(temp_frame)
                except queue.Full:
                    pass

        modules.globals.live_gpu_busy = False
        if vcam is not None:
            vcam.close()


class _VideoView(QWidget):
    """Paints the latest live frame scaled to fit, letterboxed in black, with
    rounded corners when docked, plus a LIVE/FPS pill and a caption. The
    overlays are UI-only: frames sent to the virtual camera stay clean."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(160, 90)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._image: Optional[QImage] = None
        self.caption = ""
        self.radius = 0.0

    def set_frame(self, bgr: np.ndarray) -> None:
        ratio = self.devicePixelRatioF()
        bgr = fit_image_to_size(bgr, int(self.width() * ratio), int(self.height() * ratio))
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        image.setDevicePixelRatio(ratio)
        self._image = image
        self.update()

    def clear_frame(self) -> None:
        self._image = None
        self.update()

    def paintEvent(self, _event) -> None:
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QPainter, QPainterPath

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        rect = QRectF(self.rect())
        if self.radius:
            path = QPainterPath()
            path.addRoundedRect(rect, self.radius, self.radius)
            painter.setClipPath(path)
        painter.fillRect(rect, QColor("#000000"))
        if self._image is not None:
            ratio = self._image.devicePixelRatio()
            w, h = self._image.width() / ratio, self._image.height() / ratio
            target = QRectF((rect.width() - w) / 2, (rect.height() - h) / 2, w, h)
            painter.drawImage(target, self._image)
        else:
            painter.setPen(QColor(COLORS["faint"]))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, _("Starting camera…"))

        font = painter.font()
        font.setPixelSize(11)
        font.setBold(True)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        fps = modules.globals.live_fps
        show = modules.globals.show_fps and fps > 0
        pill = f"●  LIVE  {fps:.0f} FPS" if show else "●  LIVE"
        self._pill(painter, metrics, pill, 10, 10, QColor(240, 68, 82, 215), QColor("#ffffff"))
        if self.caption:
            caption = metrics.elidedText(self.caption, Qt.TextElideMode.ElideRight, int(rect.width()) - 44)
            y = int(rect.height()) - 10 - (metrics.height() + 8)
            self._pill(painter, metrics, caption, 10, y, QColor(13, 15, 20, 190), QColor(COLORS["text"]))
        painter.end()

    @staticmethod
    def _pill(painter, metrics, text, x, y, background, foreground) -> None:
        from PySide6.QtCore import QRectF

        width = metrics.horizontalAdvance(text) + 16
        height = metrics.height() + 8
        box = QRectF(x, y, width, height)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(background)
        painter.drawRoundedRect(box, 7, 7)
        painter.setPen(foreground)
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)


class WebcamPreviewWindow(QWidget):
    """Owns one live session: the camera, the capture + processing workers,
    and the view that shows their output.

    Normally docked inside the main window (MainWindow.show_live_view). It
    can be popped out into its own window and docked back; closing the
    popped-out window docks it instead of stopping. stop() always ends the
    session. Without a main window (tests) it behaves as a plain window.
    """

    popOutRequested = Signal()
    dockRequested = Signal()
    hideRequested = Signal()

    def __init__(self, camera_index: int):
        super().__init__()
        self.setWindowTitle("Live Preview")
        self.resize(PREVIEW_DEFAULT_WIDTH, PREVIEW_DEFAULT_HEIGHT)
        self._popped_out = False
        self._stopping = False
        self._docked = False
        self._boosted = False  # process_priority.enable() done for this session
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._view = _VideoView()
        self._view.mouseDoubleClickEvent = lambda _e: self._toggle_pop()
        layout.addWidget(self._view, 1)

        self._btn_hide = self._overlay_button("up", _("Hide preview (keeps streaming)"))
        self._btn_hide.clicked.connect(self.hideRequested.emit)
        self._btn_pop = self._overlay_button("popout", _("Open in its own window"))
        self._btn_pop.clicked.connect(self._toggle_pop)
        self._update_buttons()

        self.aspect = 4 / 3
        self._cap = VideoCapturer(camera_index)
        req_w, req_h = modules.globals.capture_resolution
        if not self._cap.start(req_w, req_h, 60):
            update_status("Failed to start camera")
            QTimer.singleShot(0, self.stop)
            return

        camera_fps = self._cap.actual_fps
        if self._cap.actual_width and self._cap.actual_height:
            self.aspect = self._cap.actual_width / self._cap.actual_height
        print(
            f"[webcam] Camera running at {self._cap.actual_width}x"
            f"{self._cap.actual_height}@{camera_fps:.0f}fps"
        )

        self._capture_queue: queue.Queue = queue.Queue(maxsize=2)
        self._processed_queue: queue.Queue = queue.Queue(maxsize=2)
        self._stop_event = threading.Event()

        self._capture_worker = _CaptureWorker(
            self._cap, self._capture_queue, self._stop_event
        )
        self._processing_worker = _ProcessingWorker(
            self._capture_queue, self._processed_queue, self._stop_event, camera_fps
        )
        self._capture_worker.start()
        self._processing_worker.start()

        # Poll at ~2x camera fps so we never block but also don't burn CPU.
        poll_ms = max(1, min(16, int(500 / max(camera_fps, 1))))
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(poll_ms)

    # ── docking ──────────────────────────────────────────────────────────

    def _overlay_button(self, glyph: str, tooltip: str) -> QPushButton:
        button = QPushButton(self)
        button.setObjectName("overlayButton")
        button.setIcon(glyph_icon(glyph, "#ffffff", 14))
        button.setIconSize(QSize(14, 14))
        button.setFixedSize(28, 28)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setToolTip(tooltip)
        return button

    def set_docked(self, docked: bool) -> None:
        """Docked in the main window (True) or a free window (False)."""
        self._docked = docked
        self._popped_out = not docked
        self._view.radius = 11.0 if docked else 0.0
        self._update_buttons()
        self._view.update()

    def is_popped_out(self) -> bool:
        return self._popped_out

    def set_caption(self, text: str) -> None:
        self._view.caption = text
        self._view.update()

    def _toggle_pop(self) -> None:
        # Deferred: the handler reparents this widget, which shouldn't happen
        # in the middle of its own (or a child's) event handler.
        signal = self.dockRequested if self._popped_out else self.popOutRequested
        QTimer.singleShot(0, signal.emit)

    def _update_buttons(self) -> None:
        self._btn_hide.setVisible(self._docked)
        self._btn_pop.setVisible(self._docked or self._popped_out)
        self._btn_pop.setIcon(glyph_icon("dock" if self._popped_out else "popout", "#ffffff", 14))
        self._btn_pop.setToolTip(
            _("Put back in the main window") if self._popped_out else _("Open in its own window")
        )
        self._place_buttons()

    def _place_buttons(self) -> None:
        x = self.width() - 10 - self._btn_pop.width()
        self._btn_pop.move(x, 10)
        self._btn_hide.move(x - 6 - self._btn_hide.width(), 10)
        self._btn_pop.raise_()
        self._btn_hide.raise_()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._place_buttons()

    # ── priority ─────────────────────────────────────────────────────────

    def apply_priority_boost(self, enabled: bool) -> str:
        """Turn "Stay fast while gaming" on or off for this session.

        On: the capture and processing threads run at the highest thread
        priority, and the process gets the GPU/CPU/throttling boost from
        modules.process_priority. Off: both are undone. A session whose
        camera failed to start (no running workers) is left alone. Returns
        the summary, which is also printed to the log."""
        workers = [
            worker
            for worker in (
                getattr(self, "_capture_worker", None),
                getattr(self, "_processing_worker", None),
            )
            if worker is not None and worker.isRunning()
        ]
        if enabled and not workers:
            return ""
        # setPriority only acts on a running thread (checked above).
        thread_priority = (
            QThread.Priority.HighestPriority if enabled else QThread.Priority.NormalPriority
        )
        for worker in workers:
            worker.setPriority(thread_priority)
        summary = ""
        if enabled:
            summary = process_priority.enable()
            self._boosted = True
        elif self._boosted:
            summary = process_priority.disable()
            self._boosted = False
        if summary:
            print(f"[webcam] {summary}", flush=True)
        if enabled:
            hint = process_priority.hint()
            if hint:
                print(f"[webcam] {hint}", flush=True)
        return summary

    # ── frames ───────────────────────────────────────────────────────────

    def _tick(self) -> None:
        if self._stop_event.is_set():
            self.stop()  # camera went away
            return
        try:
            bgr_frame = self._processed_queue.get_nowait()
        except queue.Empty:
            return
        # Hidden (preview collapsed) or minimized: keep draining so the workers
        # never stall and the virtual camera keeps streaming, but skip the
        # drawing work. isVisible() stays True for a minimized window, so its
        # top-level window (the main window when docked) is checked too.
        if self.isVisible() and not self.window().isMinimized():
            self._view.set_frame(bgr_frame)

    # ── shutdown ─────────────────────────────────────────────────────────

    def stop(self) -> None:
        """End the live session, wherever the view is."""
        self._stopping = True
        self.close()

    def closeEvent(self, event) -> None:
        if self._popped_out and not self._stopping:
            # The popped-out window's X means "put it back", not "stop live".
            event.ignore()
            QTimer.singleShot(0, self.dockRequested.emit)
            return
        # __init__ can bail out before these exist (e.g. the camera fails to open),
        # and closeEvent still runs.
        stop_event = getattr(self, "_stop_event", None)
        if stop_event is not None:
            stop_event.set()
        timer = getattr(self, "_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except Exception:
                pass
        # Shutdown has to actually complete. Qt aborts the process when a
        # running QThread is destroyed, and holding a straggler in a module
        # global only moves that abort to interpreter exit. Both loops re-check
        # the stop flag between bounded operations (a camera read, a 50ms queue
        # get, one inference), so waiting terminates; a first-time model load
        # is simply slow, which is what the grace period absorbs quietly.
        for name in ("_capture_worker", "_processing_worker"):
            worker = getattr(self, name, None)
            if worker is None:
                continue
            if not worker.wait(WORKER_SHUTDOWN_GRACE_MS):
                print(
                    f"[webcam] still waiting for {name[1:]} to stop...",
                    flush=True,
                )
                worker.wait()
        # Only now: releasing the capture while the capture thread could still
        # be inside cap.read() is not safe.
        cap = getattr(self, "_cap", None)
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        # The workers are joined, so nothing runs boosted any more: give the
        # process its normal priorities back.
        if getattr(self, "_boosted", False):
            summary = process_priority.disable()
            self._boosted = False
            if summary:
                print(f"[webcam] {summary}", flush=True)
        global _WEBCAM_PREVIEW
        if _WEBCAM_PREVIEW is self:
            _WEBCAM_PREVIEW = None
            if _MAIN is not None:
                _MAIN.set_live_state(False)
                _MAIN.on_live_view_closed(self)
        event.accept()


def _open_webcam_preview(camera_index: int) -> None:
    global _WEBCAM_PREVIEW
    if _WEBCAM_PREVIEW is not None:
        _WEBCAM_PREVIEW.stop()
    _WEBCAM_PREVIEW = WebcamPreviewWindow(camera_index)
    if modules.globals.priority_boost:
        _WEBCAM_PREVIEW.apply_priority_boost(True)
    if _MAIN is not None:
        _MAIN.set_live_state(True)
        _MAIN.show_live_view(_WEBCAM_PREVIEW)
    else:
        _WEBCAM_PREVIEW.show()


# ─── mapper dialogs (image/video + live) ────────────────────────────────


def _make_thumb(cv2_img: np.ndarray) -> QPixmap:
    rgb = gpu_cvt_color(cv2_img, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb).resize(
        (MAPPER_PREVIEW_SIZE, MAPPER_PREVIEW_SIZE), Image.LANCZOS
    )
    return _pil_to_qpixmap(image)


class MapperDialog(QDialog):
    """Source × Target mapper for image / video processing."""

    def __init__(self, start_cb: Callable, mapping: list):
        super().__init__(_MAIN)
        self._start_cb = start_cb
        self._map = mapping
        self.setWindowTitle(_("Source x Target Mapper"))
        self.resize(POPUP_WIDTH, POPUP_HEIGHT)
        layout = QVBoxLayout(self)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        layout.addWidget(self._scroll, 1)

        self._status = QLabel("")
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._status)

        btn_submit = QPushButton(_("Submit"))
        btn_submit.clicked.connect(self._on_submit)
        layout.addWidget(btn_submit, alignment=Qt.AlignmentFlag.AlignCenter)

        self._rebuild()

    def set_status(self, text: str) -> None:
        self._status.setText(_(text))

    def _rebuild(self) -> None:
        body = QWidget()
        grid = QGridLayout(body)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for item in self._map:
            row = item["id"]
            btn = QPushButton(_("Select source image"))
            btn.setFixedWidth(200)
            btn.clicked.connect(lambda _c, n=row: self._select_source(n))
            grid.addWidget(btn, row, 0)

            src_label = QLabel(f"S-{row}")
            src_label.setFixedSize(MAPPER_PREVIEW_SIZE, MAPPER_PREVIEW_SIZE)
            src_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            src_label.setStyleSheet("border: 1px dashed #555;")
            grid.addWidget(src_label, row, 1)
            if "source" in item:
                src_label.setPixmap(_make_thumb(item["source"]["cv2"]))
                src_label.setText("")

            x_label = QLabel("×")
            x_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(x_label, row, 2)

            tgt_label = QLabel(f"T-{row}")
            tgt_label.setFixedSize(MAPPER_PREVIEW_SIZE, MAPPER_PREVIEW_SIZE)
            tgt_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tgt_label.setStyleSheet("border: 1px solid #555;")
            grid.addWidget(tgt_label, row, 3)
            if "target" in item:
                tgt_label.setPixmap(_make_thumb(item["target"]["cv2"]))
                tgt_label.setText("")

        grid.setRowStretch(grid.rowCount(), 1)
        self._scroll.setWidget(body)

    def _select_source(self, row: int) -> None:
        path, _f = QFileDialog.getOpenFileName(
            self, _("select an source image"),
            _RECENT_SOURCE_DIR or "",
            _IMAGE_FILE_FILTER,
        )
        if not path:
            return
        cv2_img = imread_unicode(path)
        face = get_one_face(cv2_img)
        if face is None:
            self.set_status("Face could not be detected in last upload!")
            return
        x_min, y_min, x_max, y_max = face["bbox"]
        self._map[row]["source"] = {
            "cv2": cv2_img[int(y_min):int(y_max), int(x_min):int(x_max)],
            "face": face,
        }
        self._rebuild()

    def _on_submit(self) -> None:
        if has_valid_map():
            self.accept()
            _MAIN._select_output_and_start()
        else:
            self.set_status("Atleast 1 source with target is required!")


class LiveMapperDialog(QDialog):
    """Source × Target mapper for live webcam mode."""

    def __init__(self, camera_index: int, mapping: list):
        super().__init__(_MAIN)
        self._camera_index = camera_index
        self._map = mapping
        self.setWindowTitle(_("Source x Target Mapper"))
        self.resize(POPUP_LIVE_WIDTH, POPUP_LIVE_HEIGHT)
        layout = QVBoxLayout(self)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        layout.addWidget(self._scroll, 1)

        self._status = QLabel("")
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._status)

        btn_row = QHBoxLayout()
        for text, slot in (
            (_("Add"), self._on_add),
            (_("Clear"), self._on_clear),
            (_("Submit"), self._on_submit),
        ):
            b = QPushButton(text)
            b.clicked.connect(slot)
            btn_row.addWidget(b)
        layout.addLayout(btn_row)

        self._rebuild()

    def set_status(self, text: str) -> None:
        self._status.setText(_(text))

    def _rebuild(self) -> None:
        body = QWidget()
        grid = QGridLayout(body)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for item in self._map:
            row = item["id"]
            btn_s = QPushButton(_("Select source image"))
            btn_s.setFixedWidth(200)
            btn_s.clicked.connect(lambda _c, n=row: self._select_face(n, "source"))
            grid.addWidget(btn_s, row, 0)

            src_label = QLabel(f"S-{row}")
            src_label.setFixedSize(MAPPER_PREVIEW_SIZE, MAPPER_PREVIEW_SIZE)
            src_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            src_label.setStyleSheet("border: 1px dashed #555;")
            grid.addWidget(src_label, row, 1)
            if "source" in item:
                src_label.setPixmap(_make_thumb(item["source"]["cv2"]))
                src_label.setText("")

            x_label = QLabel("×")
            x_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(x_label, row, 2)

            btn_t = QPushButton(_("Select target image"))
            btn_t.setFixedWidth(200)
            btn_t.clicked.connect(lambda _c, n=row: self._select_face(n, "target"))
            grid.addWidget(btn_t, row, 3)

            tgt_label = QLabel(f"T-{row}")
            tgt_label.setFixedSize(MAPPER_PREVIEW_SIZE, MAPPER_PREVIEW_SIZE)
            tgt_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tgt_label.setStyleSheet("border: 1px dashed #555;")
            grid.addWidget(tgt_label, row, 4)
            if "target" in item:
                tgt_label.setPixmap(_make_thumb(item["target"]["cv2"]))
                tgt_label.setText("")

        grid.setRowStretch(grid.rowCount(), 1)
        self._scroll.setWidget(body)

    def _select_face(self, row: int, kind: str) -> None:
        path, _f = QFileDialog.getOpenFileName(
            self, _("select an source image"),
            _RECENT_SOURCE_DIR or "",
            _IMAGE_FILE_FILTER,
        )
        if not path:
            return
        cv2_img = imread_unicode(path)
        face = get_one_face(cv2_img)
        if face is None:
            self.set_status("Face could not be detected in last upload!")
            return
        x_min, y_min, x_max, y_max = face["bbox"]
        self._map[row][kind] = {
            "cv2": cv2_img[int(y_min):int(y_max), int(x_min):int(x_max)],
            "face": face,
        }
        self._rebuild()

    def _on_add(self) -> None:
        add_blank_map()
        self._rebuild()
        self.set_status("Please provide mapping!")

    def _on_clear(self) -> None:
        for item in self._map:
            item.pop("source", None)
            item.pop("target", None)
        self._rebuild()
        self.set_status("All mappings cleared!")

    def _on_submit(self) -> None:
        if has_valid_map():
            simplify_maps()
            self.set_status("Mappings successfully submitted!")
            self.accept()
            _open_webcam_preview(self._camera_index)
        else:
            self.set_status("At least 1 source with target is required!")


def _open_mapper_dialog(start_cb: Callable, mapping: list) -> None:
    global _MAPPER
    close_mapper_window()
    _MAPPER = MapperDialog(start_cb, mapping)
    _MAPPER.show()


def _open_live_mapper_dialog(camera_index: int, mapping: list) -> None:
    global _LIVE_MAPPER
    close_mapper_window()
    _LIVE_MAPPER = LiveMapperDialog(camera_index, mapping)
    _LIVE_MAPPER.show()


def close_mapper_window() -> None:
    global _MAPPER, _LIVE_MAPPER
    if _MAPPER is not None:
        _MAPPER.close()
        _MAPPER = None
    if _LIVE_MAPPER is not None:
        _LIVE_MAPPER.close()
        _LIVE_MAPPER = None


# ─── entry point ─────────────────────────────────────────────────────────


def _close_live_windows() -> None:
    """Close every window that owns worker threads, so the threads stop."""
    for win in (_WEBCAM_PREVIEW, _LIVE_MAPPER):
        if win is None:
            continue
        try:
            # stop(): a popped-out live view would otherwise just dock back.
            (win.stop if isinstance(win, WebcamPreviewWindow) else win.close)()
        except Exception:
            pass


class _Window:
    """Thin wrapper exposing .mainloop() for core.py compatibility."""

    def __init__(self, app: QApplication, main_window: MainWindow):
        self._app = app
        self._main = main_window

    def mainloop(self) -> None:
        self._main.show()
        # Tells launcher.pyw the window is up (it then hides its loading
        # screen). Runs once the event loop has painted the window.
        QTimer.singleShot(0, lambda: print(STARTUP_READY_MARKER, flush=True))
        self._app.exec()


def init(
    start: Callable[[], None], destroy: Callable[[], None], lang: str
) -> _Window:
    global _APP, _MAIN, _PREVIEW, _LANG, _BRIDGE

    _LANG = LanguageManager(lang)
    if sys.platform == "win32":
        # Own taskbar identity, so Windows shows our icon rather than
        # Python's and groups us with the launcher's loading card.
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("DeepLiveCam.App")
        except Exception:
            pass
    if QApplication.instance() is None:
        _APP = QApplication(sys.argv)
    else:
        _APP = QApplication.instance()
    _apply_theme(_APP)

    _BRIDGE = _UIBridge()
    def _destroy_with_cleanup(*args, **kwargs):
        # core.destroy() ends in a bare quit(), which raises SystemExit and tears
        # the interpreter down without unwinding Qt. Destroying a running QThread
        # is fatal in Qt, so stop the live-preview workers before that happens.
        _close_live_windows()
        return destroy(*args, **kwargs)

    _MAIN = MainWindow(start, _destroy_with_cleanup)
    _PREVIEW = PreviewWindow()

    # Route status updates onto the UI thread regardless of caller.
    _BRIDGE.statusChanged.connect(_MAIN.set_status)
    # Global hotkeys fire on their own thread; this delivers them queued.
    _BRIDGE.hotkeyTriggered.connect(_MAIN._on_hotkey)

    # Load the occlusion mask models now, once the window has painted:
    # creating their GPU sessions briefly holds the GIL (~0.3 s), which would
    # otherwise land as a hitch on the first live frames.
    def _prewarm_masks() -> None:
        from modules.processors.frame import face_occluder
        face_occluder.prewarm()
    QTimer.singleShot(800, _prewarm_masks)

    return _Window(_APP, _MAIN)


def _apply_theme(app: QApplication) -> None:
    """Fusion + dark palette + stylesheet: renders the same on every OS and
    keeps native dialogs and plain windows dark too."""
    app.setStyle("Fusion")
    palette = QPalette()
    c = COLORS
    for role, color in (
        (QPalette.ColorRole.Window, c["bg"]),
        (QPalette.ColorRole.WindowText, c["text"]),
        (QPalette.ColorRole.Base, c["bg"]),
        (QPalette.ColorRole.AlternateBase, c["surface2"]),
        (QPalette.ColorRole.Text, c["text"]),
        (QPalette.ColorRole.Button, c["surface3"]),
        (QPalette.ColorRole.ButtonText, c["text"]),
        (QPalette.ColorRole.Highlight, c["accent"]),
        (QPalette.ColorRole.HighlightedText, "#ffffff"),
        (QPalette.ColorRole.ToolTipBase, c["surface3"]),
        (QPalette.ColorRole.ToolTipText, c["text"]),
        (QPalette.ColorRole.PlaceholderText, c["faint"]),
        (QPalette.ColorRole.Link, c["accent_text"]),
    ):
        palette.setColor(role, QColor(color))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(c["faint"]))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(c["faint"]))
    app.setPalette(palette)
    font = QFont()
    font.setFamilies(FONT_FAMILIES)
    font.setPixelSize(13)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    app.setFont(font)
    app.setStyleSheet(build_stylesheet())
    if os.path.isfile(APP_ICON):
        app.setWindowIcon(QIcon(APP_ICON))
