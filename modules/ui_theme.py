"""Colors and the Qt stylesheet for the Deep-Live-Cam UI.

Every color lives in COLORS; the stylesheet and the custom-painted widgets in
ui_widgets read from there, so the palette changes in one place.
"""

import os
from string import Template

COLORS = {
    "bg": "#0d0f14",
    "surface": "#13161d",
    "surface2": "#191d26",
    "surface3": "#222733",
    "surface4": "#2c3241",
    "border": "#232834",
    "border2": "#2e3442",
    "border3": "#3c4456",
    "text": "#e9ecf2",
    "dim": "#9ba3b4",
    "faint": "#687084",
    "accent": "#7c6cff",
    "accent_hover": "#8e80ff",
    "accent_press": "#6656f0",
    "accent2": "#4f8cff",
    "accent_soft": "rgba(124, 108, 255, 0.16)",
    "accent_card": "rgba(124, 108, 255, 0.09)",
    "accent_text": "#c4bcff",
    "danger": "#f04452",
    "danger_hover": "#ff5a66",
    "danger_soft": "rgba(240, 68, 82, 0.16)",
    "danger_text": "#ff8a94",
    "warning": "#f5a524",
    "success": "#2fd47a",
    "success_soft": "rgba(47, 212, 122, 0.14)",
}

FONT_FAMILIES = [
    "Segoe UI Variable Text", "Segoe UI", "SF Pro Text", "Helvetica Neue",
    "Inter", "Arial",
]

_ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui_assets")


def _asset(name: str) -> str:
    return os.path.join(_ASSETS, name).replace("\\", "/")


_QSS = Template("""
* { outline: 0; }
QWidget { color: $text; font-size: 13px; }
QMainWindow, QDialog, QWidget#root { background: $bg; }
QDialog, QMessageBox, QInputDialog { background: $surface; }

/* header + status bar */
QFrame#header { background: $surface; border-bottom: 1px solid $border; }
QLabel#logo {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 $accent, stop:1 $accent2);
    border-radius: 10px; color: white; font-weight: 700; font-size: 13px;
}
QLabel#appTitle { font-size: 15px; font-weight: 600; }
QLabel#appVersion { color: $faint; font-size: 11px; }
QLabel#activeCaption { color: $faint; font-size: 11px; }
QLabel#activeName { font-size: 13px; font-weight: 600; }
QLabel#avatar { background: $surface3; border-radius: 18px; color: $dim; }
QLabel#livePill {
    background: $surface3; color: $dim; border-radius: 12px;
    padding: 4px 12px; font-size: 11px; font-weight: 700;
}
QLabel#livePill[live="true"] { background: $danger_soft; color: $danger_text; }
QPushButton#updatePill {
    background: $accent_soft; color: $accent_text; border: 1px solid transparent;
    border-radius: 12px; padding: 4px 12px; font-size: 11px; font-weight: 700;
}
QPushButton#updatePill:hover { background: $accent; color: white; }
QFrame#statusBar { background: $surface; border-top: 1px solid $border; }
QLabel#statusLabel { color: $dim; font-size: 12px; }
QLabel#statusRight { color: $faint; font-size: 12px; }

/* panels and cards */
QFrame#panel { background: $surface; border: 1px solid $border; border-radius: 16px; }
QFrame#card { background: $surface2; border: 1px solid $border; border-radius: 12px; }
QLabel#cardTitle { color: $faint; font-size: 11px; font-weight: 700; }
QLabel#sectionTitle { font-size: 20px; font-weight: 600; }
QLabel#sectionSub { color: $dim; font-size: 12px; }
QLabel#rowTitle { font-size: 13px; }
QLabel#rowDesc { color: $faint; font-size: 11px; }
QLabel#valueLabel { color: $accent_text; font-size: 12px; font-weight: 600; }
QLabel#hint { color: $faint; font-size: 11px; }
QLabel#rowTitle:disabled, QLabel#valueLabel:disabled { color: $faint; }
QLabel#lockedHint { color: $accent_text; font-size: 12px; }
QLabel#emptyState { color: $faint; font-size: 13px; }
QFrame#divider { background: $border; max-height: 1px; min-height: 1px; border: none; }

/* buttons */
QPushButton {
    background: $surface3; color: $text; border: 1px solid $border2;
    border-radius: 8px; padding: 7px 14px; font-weight: 500;
}
QPushButton:hover { background: $surface4; border-color: $border3; }
QPushButton:pressed { background: $surface2; }
QPushButton:disabled { color: $faint; background: $surface2; border-color: $border; }
QPushButton#primary { background: $accent; border: 1px solid $accent; color: white; font-weight: 600; }
QPushButton#primary:hover { background: $accent_hover; border-color: $accent_hover; }
QPushButton#primary:pressed { background: $accent_press; }
QPushButton#primary:disabled { background: $surface3; border-color: $border2; color: $faint; }
QPushButton#liveButton {
    background: $accent; border: 1px solid $accent; color: white;
    font-weight: 700; font-size: 13px; padding: 9px 20px; border-radius: 10px;
}
QPushButton#liveButton:hover { background: $accent_hover; border-color: $accent_hover; }
QPushButton#liveButton[live="true"] { background: $danger; border-color: $danger; }
QPushButton#liveButton[live="true"]:hover { background: $danger_hover; border-color: $danger_hover; }
QPushButton#liveButton:disabled { background: $surface3; border-color: $border2; color: $faint; }
QPushButton#ghost { background: transparent; border: 1px solid transparent; color: $dim; }
QPushButton#ghost:hover { background: $surface3; color: $text; }
QPushButton#cardMenu {
    background: rgba(13, 15, 20, 0.72); border: none; border-radius: 6px;
    padding: 0; color: $text;
}
QPushButton#cardMenu:hover { background: rgba(13, 15, 20, 0.92); }

QFrame#previewCard { background: #000000; border: 1px solid $border2; border-radius: 12px; }
QFrame#previewBar { background: $surface2; border: 1px solid $border; border-radius: 12px; }
QLabel#previewBarText { color: $dim; font-size: 12px; }
QLabel#previewBarDot { color: $danger_text; font-size: 12px; font-weight: 700; }
QPushButton#overlayButton {
    background: rgba(13, 15, 20, 0.62); border: none; border-radius: 8px; padding: 0;
}
QPushButton#overlayButton:hover { background: rgba(13, 15, 20, 0.9); }
QPushButton#smallButton { padding: 5px 12px; font-size: 12px; border-radius: 7px; }

QFrame#segmented { background: $bg; border: 1px solid $border; border-radius: 10px; }
QPushButton#segment {
    background: transparent; border: none; border-radius: 7px;
    color: $dim; padding: 7px 4px; font-weight: 600; font-size: 12px;
}
QPushButton#segment:hover { color: $text; }
QPushButton#segment:checked { background: $surface3; color: $text; }

QPushButton#hotkeyButton {
    background: $bg; border: 1px solid $border2; border-radius: 7px;
    padding: 5px 10px; min-width: 120px; font-weight: 600; font-size: 12px;
}
QPushButton#hotkeyButton:hover { border-color: $border3; }
QPushButton#hotkeyButton[empty="true"] { color: $faint; font-weight: 500; }
QPushButton#hotkeyButton[recording="true"] {
    border: 1px solid $accent; color: $accent_text; background: $accent_soft;
}
QPushButton#hotkeyButton[error="true"] { border: 1px solid $warning; color: $warning; }

/* face library */
QFrame#faceCard { background: $surface2; border: 1px solid $border; border-radius: 14px; }
QFrame#faceCard:hover { background: $surface3; border-color: $border3; }
QFrame#faceCard[active="true"] { background: $accent_card; border: 2px solid $accent; }
QFrame#faceCard[missing="true"] QLabel#faceName { color: $faint; }
QFrame#addCard { background: transparent; border: 2px dashed $border2; border-radius: 14px; }
QFrame#addCard:hover { border-color: $accent; background: $accent_card; }
QLabel#addCardText { color: $dim; font-weight: 600; }
QLabel#faceName { font-size: 13px; font-weight: 600; }
QLabel#hotkeyChip {
    background: $bg; border: 1px solid $border2; border-radius: 6px;
    padding: 2px 7px; color: $dim; font-size: 11px; font-weight: 600;
}
QLabel#hotkeyChip[error="true"] { color: $warning; border-color: $warning; }
QLabel#activeBadge {
    background: $accent; color: white; border-radius: 6px;
    padding: 2px 7px; font-size: 10px; font-weight: 700;
}
QLabel#missingBadge {
    background: rgba(245, 165, 36, 0.16); color: $warning; border-radius: 6px;
    padding: 2px 7px; font-size: 10px; font-weight: 700;
}
QLabel#imageDrop {
    background: $bg; border: 1px dashed $border2; border-radius: 10px; color: $faint;
}

/* inputs */
QComboBox {
    background: $bg; border: 1px solid $border2; border-radius: 8px;
    padding: 6px 10px; min-height: 18px;
}
QComboBox:hover { border-color: $border3; }
QComboBox:focus, QComboBox:on { border-color: $accent; }
QComboBox:disabled { color: $faint; }
QComboBox::drop-down { border: none; width: 26px; subcontrol-origin: padding; subcontrol-position: center right; }
QComboBox::down-arrow { image: url("$chevron"); width: 12px; height: 12px; }
QComboBox QAbstractItemView {
    background: $surface2; border: 1px solid $border2; padding: 4px;
    selection-background-color: $accent_soft; selection-color: $text; outline: 0;
}
QLineEdit {
    background: $bg; border: 1px solid $border2; border-radius: 8px;
    padding: 6px 8px; selection-background-color: $accent;
}
QLineEdit:focus { border-color: $accent; }

QProgressBar { background: $bg; border: 1px solid $border2; border-radius: 4px; }
QProgressBar::chunk { background: $accent; border-radius: 3px; }
QTextBrowser#releaseNotes {
    background: $bg; border: 1px solid $border2; border-radius: 10px;
    padding: 6px 8px; color: $dim;
}

QSlider { min-height: 22px; }
QSlider::groove:horizontal { height: 4px; background: $surface4; border-radius: 2px; }
QSlider::sub-page:horizontal { background: $accent; border-radius: 2px; }
QSlider::handle:horizontal {
    background: white; width: 16px; height: 16px; margin: -6px 0;
    border-radius: 8px; border: 3px solid $accent;
}
QSlider::handle:horizontal:hover { border-color: $accent_hover; }
QSlider::sub-page:horizontal:disabled { background: $faint; }
QSlider::handle:horizontal:disabled { background: $dim; border-color: $faint; }

QScrollArea { border: none; background: transparent; }
QScrollArea > QWidget > QWidget { background: transparent; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: $surface4; border-radius: 3px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: $border3; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }
QScrollBar::handle:horizontal { background: $surface4; border-radius: 3px; min-width: 30px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }

QMenu { background: $surface2; border: 1px solid $border2; padding: 6px; }
QMenu::item { padding: 7px 22px 7px 12px; border-radius: 6px; }
QMenu::item:selected { background: $surface3; }
QMenu::item:disabled { color: $faint; }
QMenu::separator { height: 1px; background: $border; margin: 5px 8px; }

QToolTip {
    background: $surface3; color: $text; border: 1px solid $border2;
    padding: 6px 8px;
}
""")


def build_stylesheet() -> str:
    return _QSS.substitute(COLORS, chevron=_asset("chevron-down.svg"))
