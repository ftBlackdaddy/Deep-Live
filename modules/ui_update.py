"""Update prompt for the main window (logic lives in modules/updater.py).

A few seconds after start-up the controller asks GitHub, on a background
thread, whether a newer release exists. If one does, the header shows an
"Update" pill and a dialog offers it: Update now downloads the installer
(with progress), starts it and closes the app; the installer restarts the
app when it is done. Later just closes the dialog; the pill stays.
"""

from __future__ import annotations

import threading
from typing import Callable, Optional

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from modules import updater
from modules.ui_theme import COLORS

CHECK_DELAY_MS = 4000


def _mb(size: int) -> str:
    return f"{size / (1024 * 1024):.1f} MB"


class _Signals(QObject):
    found = Signal(object)          # updater.Release
    progress = Signal(int, int)     # bytes done, total
    downloaded = Signal(str)        # installer path
    failed = Signal(str)            # message


class UpdateDialog(QDialog):
    def __init__(self, parent: QWidget, release: updater.Release, quit_app: Callable[[], None]):
        super().__init__(parent)
        self._release = release
        self._quit_app = quit_app
        self._cancel = threading.Event()
        self._busy = False
        self._signals = _Signals()
        self._signals.progress.connect(self._on_progress)
        self._signals.downloaded.connect(self._on_downloaded)
        self._signals.failed.connect(self._on_failed)

        self.setWindowTitle("Update available")
        self.setMinimumWidth(480)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 18)
        layout.setSpacing(10)

        title = QLabel(f"Deep-Live-Cam {release.version} is available")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)
        size = f" ({_mb(release.asset_size)})" if release.asset_size else ""
        sub = QLabel(
            f"You have version {updater.current_version()}. The update downloads{size}, "
            "installs itself and restarts Deep-Live-Cam. Your faces, settings and "
            "models are kept."
        )
        sub.setObjectName("sectionSub")
        sub.setWordWrap(True)
        layout.addWidget(sub)

        if release.notes:
            heading = QLabel("WHAT'S NEW")
            heading.setObjectName("cardTitle")
            layout.addSpacing(4)
            layout.addWidget(heading)
            notes = QTextBrowser()
            notes.setObjectName("releaseNotes")
            notes.setOpenExternalLinks(True)
            notes.setMarkdown(release.notes)
            notes.setMinimumHeight(90)
            notes.setMaximumHeight(240)
            layout.addWidget(notes)

        self._bar = QProgressBar()
        self._bar.setRange(0, 1000)
        self._bar.setTextVisible(False)
        self._bar.setFixedHeight(8)
        self._bar.hide()
        layout.addSpacing(4)
        layout.addWidget(self._bar)
        self._status = QLabel("")
        self._status.setObjectName("hint")
        self._status.setWordWrap(True)
        self._status.hide()
        layout.addWidget(self._status)

        layout.addSpacing(6)
        buttons = QHBoxLayout()
        page = QPushButton("Release page")
        page.setObjectName("ghost")
        page.setCursor(Qt.CursorShape.PointingHandCursor)
        page.clicked.connect(self._open_page)
        buttons.addWidget(page)
        buttons.addStretch(1)
        self._later = QPushButton("Later")
        self._later.clicked.connect(self.reject)
        buttons.addWidget(self._later)
        self._update = QPushButton("Update now")
        self._update.setObjectName("primary")
        self._update.setCursor(Qt.CursorShape.PointingHandCursor)
        self._update.setDefault(True)
        self._update.clicked.connect(self._start)
        buttons.addWidget(self._update)
        layout.addLayout(buttons)

    # ── actions ──────────────────────────────────────────────────────────

    def _open_page(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        QDesktopServices.openUrl(QUrl(self._release.page_url))

    def _start(self) -> None:
        self._busy = True
        self._cancel.clear()
        self._update.setEnabled(False)
        self._update.setText("Downloading…")
        self._later.setText("Cancel")
        self._bar.setValue(0)
        self._bar.show()
        self._set_status("Downloading the update…")
        threading.Thread(target=self._download, name="dlc-update-download", daemon=True).start()

    def _download(self) -> None:
        try:
            path = updater.download_installer(
                self._release,
                on_progress=lambda done, total: self._signals.progress.emit(done, total),
                cancelled=self._cancel.is_set,
            )
        except updater.UpdateCancelled:
            return
        except updater.UpdateError as error:
            self._signals.failed.emit(str(error))
            return
        except Exception as error:  # never let the thread die silently
            self._signals.failed.emit(f"Unexpected error: {error}")
            return
        self._signals.downloaded.emit(path)

    def _on_progress(self, done: int, total: int) -> None:
        if total > 0:
            self._bar.setValue(int(done * 1000 / total))
            self._set_status(f"Downloading the update… {_mb(done)} of {_mb(total)}")
        else:
            self._set_status(f"Downloading the update… {_mb(done)}")

    def _on_downloaded(self, path: str) -> None:
        self._bar.setValue(1000)
        self._later.setEnabled(False)
        self._update.setText("Installing…")
        self._set_status("Installing. Deep-Live-Cam will close and reopen by itself.")
        try:
            command = updater.start_installer(path)
        except OSError as error:
            self._on_failed(f"Could not start the installer: {error}")
            return
        print(f"[DLC.UPDATE] Started installer: {' '.join(command)}", flush=True)
        # Give the installer a moment to start, then quit so it can replace files.
        QTimer.singleShot(800, self._finish)

    def _finish(self) -> None:
        self._busy = False
        self.accept()
        self._quit_app()

    def _on_failed(self, message: str) -> None:
        self._busy = False
        self._bar.hide()
        self._set_status(message, error=True)
        self._update.setEnabled(True)
        self._update.setText("Try again")
        self._later.setEnabled(True)
        self._later.setText("Later")

    def _set_status(self, text: str, error: bool = False) -> None:
        self._status.setText(text)
        self._status.setStyleSheet(f"color: {COLORS['danger_text']};" if error else "")
        self._status.show()

    def reject(self) -> None:
        if self._busy:
            self._cancel.set()
            self._busy = False
        super().reject()


class UpdateController(QObject):
    """Owns the background check and the header pill."""

    def __init__(
        self,
        window: QWidget,
        pill: QPushButton,
        quit_app: Callable[[], None],
        is_busy: Callable[[], bool] = lambda: False,
    ):
        super().__init__(window)
        self._window = window
        self._pill = pill
        self._quit_app = quit_app
        self._is_busy = is_busy
        self._release: Optional[updater.Release] = None
        self._dialog: Optional[UpdateDialog] = None
        self._signals = _Signals()
        self._signals.found.connect(self._on_found)
        pill.hide()
        pill.clicked.connect(self.show_dialog)

    def start(self, delay_ms: int = CHECK_DELAY_MS) -> None:
        if updater.updates_supported():
            QTimer.singleShot(delay_ms, self.check_now)

    def check_now(self) -> None:
        threading.Thread(target=self._check, name="dlc-update-check", daemon=True).start()

    def _check(self) -> None:
        try:
            release = updater.check_for_update()
        except updater.UpdateError as error:
            print(f"[DLC.UPDATE] Update check failed: {error}", flush=True)
            return
        except Exception as error:
            print(f"[DLC.UPDATE] Update check failed: {error!r}", flush=True)
            return
        if release is None:
            print(f"[DLC.UPDATE] Up to date (v{updater.current_version()})", flush=True)
            return
        print(f"[DLC.UPDATE] Update available: v{release.version}", flush=True)
        self._signals.found.emit(release)

    def _on_found(self, release: updater.Release) -> None:
        self._release = release
        self._pill.setText(f"Update to v{release.version}")
        self._pill.setToolTip("A new version of Deep-Live-Cam is ready to install")
        self._pill.show()
        if not self._is_busy():  # don't interrupt a live session
            self.show_dialog()

    def show_dialog(self) -> None:
        if self._release is None:
            return
        if self._dialog is not None and self._dialog.isVisible():
            self._dialog.raise_()
            self._dialog.activateWindow()
            return
        self._dialog = UpdateDialog(self._window, self._release, self._quit_app)
        self._dialog.open()
