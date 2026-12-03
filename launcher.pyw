"""Deep-Live-Cam launcher: starts the app with no console window.

Run with pythonw.exe. It shows a small loading card right away, starts
run.py as a hidden child process whose console output is written to
logs/latest.log (the previous run is kept as logs/previous.log), and hides
the card once the main window is up. It then waits in the background, with
its memory trimmed, and if the app exits with an error or dies before its
window appears, it shows the log in a dialog (open, copy, restart).

The child runs under python.exe with CREATE_NO_WINDOW rather than pythonw:
it still gets a (hidden) console, so the ffmpeg processes it starts inherit
that instead of each flashing a new console window, and output from native
libraries (onnxruntime, CUDA) reaches the log too.

Usage: pythonw launcher.pyw [extra run.py arguments]
"""

import glob
import importlib.util
import os
import subprocess
import sys
import time
import traceback
from typing import List, Optional

from PySide6.QtCore import QPoint, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QGuiApplication, QIcon, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
RUN_SCRIPT = os.path.join(ROOT, "run.py")
LOG_DIR = os.path.join(ROOT, "logs")
LOG_FILE = os.path.join(LOG_DIR, "latest.log")
PREVIOUS_LOG = os.path.join(LOG_DIR, "previous.log")
APP_ICON = os.path.join(ROOT, "modules", "ui_assets", "app.ico")
READY_MARKER = "[startup] ready"
STATUS_PREFIX = "[startup] "
DEFAULT_ARGS = ["--execution-provider", "cuda"]
APP_ID = "DeepLiveCam.App"
IS_WINDOWS = sys.platform == "win32"
CREATE_NO_WINDOW = 0x08000000


def _load_theme():
    # Load ui_theme.py on its own: importing it through the `modules` package
    # would run modules/__init__.py, which pulls in OpenCV and NumPy.
    spec = importlib.util.spec_from_file_location(
        "dlc_ui_theme", os.path.join(ROOT, "modules", "ui_theme.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


THEME = _load_theme()
C = THEME.COLORS


# ─── helpers ─────────────────────────────────────────────────────────────


def python_for_child() -> str:
    candidate = os.path.join(os.path.dirname(sys.executable), "python.exe")
    if os.path.isfile(candidate):
        return candidate
    venv = os.path.join(ROOT, "venv", "Scripts", "python.exe")
    return venv if os.path.isfile(venv) else sys.executable


def child_env() -> dict:
    env = dict(os.environ)
    extra = []
    local = os.environ.get("LOCALAPPDATA", "")
    links = os.path.join(local, "Microsoft", "WinGet", "Links")
    if os.path.isdir(links):
        extra.append(links)
    pattern = os.path.join(local, "Microsoft", "WinGet", "Packages", "Gyan.FFmpeg*", "ffmpeg-*", "bin")
    for folder in glob.glob(pattern):
        if os.path.isfile(os.path.join(folder, "ffmpeg.exe")):
            extra.append(folder)
    env["PATH"] = os.pathsep.join(extra + [env.get("PATH", "")])
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"  # the log is a file, not a console
    env["DLC_LOG_FILE"] = LOG_FILE
    return env


def error_summary(lines: List[str]) -> str:
    """The most telling line of a failed run, for the dialog's headline."""
    keywords = ("error", "exception", "failed", "not installed", "not found", "could not")
    for line in reversed(lines):
        text = line.strip()
        if text and any(k in text.lower() for k in keywords) and not text.startswith("File "):
            return text
    for line in reversed(lines):
        if line.strip():
            return line.strip()
    return ""


def exit_code_text(code) -> str:
    text = f"Exit code {code}"
    if isinstance(code, int) and not 0 <= code <= 255:  # Windows crash codes
        text += f" (0x{code & 0xFFFFFFFF:08X})"
    return text


def open_log() -> None:
    if not os.path.exists(LOG_FILE):
        return
    try:
        if IS_WINDOWS:
            os.startfile(LOG_FILE)
        else:
            subprocess.Popen(["xdg-open", LOG_FILE])
    except OSError:
        pass


def set_app_id() -> None:
    if IS_WINDOWS:
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        except Exception:
            pass


def trim_memory() -> None:
    """Hand the launcher's idle pages back to Windows; it only waits now."""
    if not IS_WINDOWS:
        return
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetProcessWorkingSetSize.argtypes = [wintypes.HANDLE, ctypes.c_size_t, ctypes.c_size_t]
        k32.SetProcessWorkingSetSize(k32.GetCurrentProcess(), ctypes.c_size_t(-1), ctypes.c_size_t(-1))
    except Exception:
        pass


_INSTANCE_MUTEX = None


def already_running() -> bool:
    global _INSTANCE_MUTEX
    if not IS_WINDOWS:
        return False
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateMutexW.restype = wintypes.HANDLE
    k32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    _INSTANCE_MUTEX = k32.CreateMutexW(None, False, "Local\\DeepLiveCamLauncher")
    return ctypes.get_last_error() == 183  # ERROR_ALREADY_EXISTS


def app_icon() -> QIcon:
    return QIcon(APP_ICON) if os.path.isfile(APP_ICON) else QIcon()


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    font = QFont()
    font.setFamilies(THEME.FONT_FAMILIES)
    font.setPixelSize(13)
    app.setFont(font)
    app.setStyleSheet(THEME.build_stylesheet())
    app.setWindowIcon(app_icon())


# ─── loading card ────────────────────────────────────────────────────────


class Spinner(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(34, 34)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._step)
        self._timer.start(16)

    def _step(self) -> None:
        self._angle = (self._angle + 6) % 360
        self.update()

    def stop(self) -> None:
        self._timer.stop()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(3, 3, self.width() - 6, self.height() - 6)
        pen = QPen(QColor(C["surface4"]), 3.5)
        p.setPen(pen)
        p.drawEllipse(rect)
        pen.setColor(QColor(C["accent"]))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawArc(rect, -self._angle * 16, 100 * 16)
        p.end()


class Splash(QWidget):
    """Small rounded card: logo, spinner, current startup step."""

    def __init__(self, on_cancel, on_log):
        super().__init__(None, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setWindowTitle("Deep-Live-Cam (starting)")
        self.setFixedSize(300, 236)
        self._drag: Optional[QPoint] = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 12, 12, 12)
        top = QHBoxLayout()
        top.addStretch(1)
        close = QPushButton("✕")
        close.setObjectName("ghost")
        close.setFixedSize(26, 26)
        close.setStyleSheet("padding: 0; font-size: 12px;")
        close.setToolTip("Cancel starting")
        close.setCursor(Qt.CursorShape.PointingHandCursor)
        close.clicked.connect(on_cancel)
        top.addWidget(close)
        outer.addLayout(top)
        logo = QLabel()
        logo.setPixmap(app_icon().pixmap(52, 52))
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(logo)
        outer.addSpacing(6)
        title = QLabel("Deep-Live-Cam")
        title.setObjectName("appTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(title)
        outer.addSpacing(10)
        row = QHBoxLayout()
        row.addStretch(1)
        self.spinner = Spinner()
        row.addWidget(self.spinner)
        row.addStretch(1)
        outer.addLayout(row)
        outer.addSpacing(8)
        self.status = QLabel("Starting…")
        self.status.setObjectName("sectionSub")
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(self.status)
        outer.addStretch(1)
        log = QPushButton("View log")
        log.setObjectName("ghost")
        log.setStyleSheet("padding: 2px 8px; font-size: 11px;")
        log.setCursor(Qt.CursorShape.PointingHandCursor)
        log.clicked.connect(on_log)
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        bottom.addWidget(log)
        bottom.addStretch(1)
        outer.addLayout(bottom)

    def set_status(self, text: str) -> None:
        metrics = self.status.fontMetrics()
        self.status.setText(metrics.elidedText(text, Qt.TextElideMode.ElideRight, self.width() - 40))

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(C["border2"]), 1))
        p.setBrush(QColor(C["surface"]))
        p.drawRoundedRect(QRectF(0.5, 0.5, self.width() - 1, self.height() - 1), 16, 16)
        p.end()

    # Frameless, so let the card be dragged anywhere.
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event) -> None:
        if self._drag is not None:
            self.move(event.globalPosition().toPoint() - self._drag)

    def mouseReleaseEvent(self, _event) -> None:
        self._drag = None


# ─── crash dialog ────────────────────────────────────────────────────────


class CrashDialog(QDialog):
    """Shows the run's log after a crash. accept() = Restart, reject() = Close."""

    def __init__(self, started: bool, code, on_restart):
        super().__init__()
        self.setWindowTitle("Deep-Live-Cam")
        self.resize(760, 520)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        try:
            with open(LOG_FILE, "r", encoding="utf-8", errors="replace") as handle:
                lines = handle.read().replace("\r", "\n").split("\n")
        except OSError:
            lines = ["(the log file could not be read)"]
        lines = [line for line in lines if line.strip()]
        self.summary = error_summary(lines)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(10)
        self.heading = QLabel(
            "Deep-Live-Cam stopped unexpectedly" if started else "Deep-Live-Cam couldn't start"
        )
        self.heading.setObjectName("sectionTitle")
        layout.addWidget(self.heading)
        detail = QLabel((self.summary + "\n" if self.summary else "") + exit_code_text(code))
        detail.setWordWrap(True)
        detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        detail.setStyleSheet(f"color: {C['danger_text']}; font-size: 12px;")
        layout.addWidget(detail)
        text = QPlainTextEdit()
        text.setReadOnly(True)
        mono = QFont()
        mono.setFamilies(["Cascadia Mono", "Consolas", "Courier New"])
        mono.setPixelSize(12)
        text.setFont(mono)
        text.setStyleSheet(
            f"QPlainTextEdit {{ background: {C['bg']}; border: 1px solid {C['border2']};"
            f" border-radius: 8px; padding: 6px; color: {C['dim']}; }}"
        )
        self._full_text = "\n".join(lines)
        text.setPlainText("\n".join(lines[-400:]))
        text.moveCursor(text.textCursor().MoveOperation.End)
        layout.addWidget(text, 1)
        hint = QLabel(f"Full log: {os.path.normpath(LOG_FILE)}")
        hint.setObjectName("hint")
        hint.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(hint)
        buttons = QHBoxLayout()
        open_button = QPushButton("Open log file")
        open_button.clicked.connect(open_log)
        self._copy_button = QPushButton("Copy log")
        self._copy_button.clicked.connect(self._copy)
        buttons.addWidget(open_button)
        buttons.addWidget(self._copy_button)
        buttons.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        restart = QPushButton("Restart")
        restart.setObjectName("primary")
        restart.clicked.connect(lambda: (self.accept(), on_restart()))
        buttons.addWidget(close)
        buttons.addWidget(restart)
        layout.addLayout(buttons)

    def _copy(self) -> None:
        QGuiApplication.clipboard().setText(self._full_text)
        self._copy_button.setText("Copied")


# ─── process supervision ─────────────────────────────────────────────────


class Launcher:
    """Starts the app, drives the loading card from its log, and reports
    a crash. `on_exit()` is called when the launcher should quit."""

    def __init__(self, on_exit, args: Optional[List[str]] = None):
        self.on_exit = on_exit
        self.args = DEFAULT_ARGS + list(sys.argv[1:] if args is None else args)
        self.proc: Optional[subprocess.Popen] = None
        self.ready = False
        self.cancelled = False
        self.splash: Optional[Splash] = None
        self.dialog: Optional[CrashDialog] = None
        self._reader = None
        self._pending = ""
        self.timer = QTimer()
        self.timer.timeout.connect(self.poll)

    def start(self) -> None:
        os.makedirs(LOG_DIR, exist_ok=True)
        try:
            if os.path.exists(LOG_FILE):
                os.replace(LOG_FILE, PREVIOUS_LOG)
        except OSError:
            pass
        with open(LOG_FILE, "wb") as log:
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            log.write(f"=== Deep-Live-Cam started {stamp} ===\n".encode())
            log.flush()
            self.proc = subprocess.Popen(
                [python_for_child(), "-u", RUN_SCRIPT, *self.args],
                cwd=ROOT, env=child_env(),
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=CREATE_NO_WINDOW if IS_WINDOWS else 0,
            )
        self.ready = False
        self.cancelled = False
        self._pending = ""
        self._reader = open(LOG_FILE, "rb")
        self.splash = Splash(self.cancel, open_log)
        screen = QGuiApplication.primaryScreen().availableGeometry()
        self.splash.move(screen.center() - self.splash.rect().center())
        self.splash.show()
        self.timer.start(100)

    def _read_log(self) -> None:
        if self._reader is None:
            return
        chunk = self._reader.read()
        if not chunk:
            return
        self._pending += chunk.decode("utf-8", errors="replace")
        *lines, self._pending = self._pending.replace("\r", "\n").split("\n")
        for line in lines:
            line = line.strip()
            if line == READY_MARKER:
                self.on_ready()
            elif self.splash is None:
                continue
            elif line.startswith(STATUS_PREFIX):
                self.splash.set_status(line[len(STATUS_PREFIX):])
            elif line.startswith("[DLC.MODELS]") and "download" in line.lower():
                self.splash.set_status("Downloading models (first run only)…")

    def _close_splash(self) -> None:
        if self.splash is not None:
            self.splash.spinner.stop()
            self.splash.close()
            self.splash.deleteLater()
            self.splash = None

    def _close_reader(self) -> None:
        if self._reader is not None:
            self._reader.close()
            self._reader = None

    def on_ready(self) -> None:
        if self.ready:
            return
        self.ready = True
        self._close_splash()
        self._close_reader()
        self.timer.start(1000)  # from now on only watch for the app to exit
        QTimer.singleShot(1500, trim_memory)

    def poll(self) -> None:
        if not self.ready:
            self._read_log()
        code = self.proc.poll()
        if code is None:
            return
        self._read_log()
        self.timer.stop()
        self._close_reader()
        self._close_splash()
        if self.cancelled or (self.ready and code == 0):
            self.on_exit()
            return
        self.dialog = CrashDialog(self.ready, code, self.start)
        self.dialog.rejected.connect(self.on_exit)
        self.dialog.show()
        self.dialog.raise_()
        self.dialog.activateWindow()

    def cancel(self) -> None:
        self.cancelled = True
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()


# ─── entry point ─────────────────────────────────────────────────────────


def main() -> int:
    set_app_id()
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)  # hiding the loading card must not quit
    apply_theme(app)
    if already_running():
        QMessageBox.information(None, "Deep-Live-Cam", "Deep-Live-Cam is already running.")
        return 0
    launcher = Launcher(app.quit)
    launcher.start()
    return app.exec()


def _report_launcher_error() -> None:
    text = traceback.format_exc()
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(os.path.join(LOG_DIR, "launcher-error.log"), "w", encoding="utf-8") as handle:
            handle.write(text)
    except OSError:
        pass
    if IS_WINDOWS:
        import ctypes
        ctypes.windll.user32.MessageBoxW(
            None, "The Deep-Live-Cam launcher failed:\n\n" + text[-1500:], "Deep-Live-Cam", 0x10
        )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        _report_launcher_error()
        sys.exit(1)
