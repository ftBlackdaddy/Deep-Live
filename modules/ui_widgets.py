"""Custom widgets for the Deep-Live-Cam UI: toggle switches, setting rows,
cards, the face-library tiles, the hotkey recorder, and icon helpers.

All drawing uses the palette in ui_theme.COLORS. Icons come from the Windows
icon font (Segoe Fluent Icons / MDL2 Assets), so no image files are needed;
on other systems a plain-text fallback is used.
"""

from __future__ import annotations

import sys
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageOps
from PySide6.QtCore import (
    Property,
    QEasingCurve,
    QPoint,
    QPropertyAnimation,
    QRect,
    QRectF,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QFontMetrics,
    QIcon,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractScrollArea,
    QApplication,
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from modules.face_hotkeys import hotkey_problem, key_name_for_vk
from modules.ui_theme import COLORS

# ─── icons ───────────────────────────────────────────────────────────────

# Segoe Fluent Icons / Segoe MDL2 Assets code points, with a text fallback.
_GLYPHS: Dict[str, Tuple[int, str]] = {
    "add": (0xE710, "+"),
    "webcam": (0xE8B8, "◉"),
    "camera": (0xE722, "◉"),
    "video": (0xE714, "▶"),
    "play": (0xE768, "▶"),
    "stop": (0xE71A, "■"),
    "more": (0xE712, "…"),
    "keyboard": (0xE765, "⌨"),
    "shuffle": (0xE8B1, "↻"),
    "refresh": (0xE72C, "⟳"),
    "delete": (0xE74D, "✕"),
    "rename": (0xE8AC, "✎"),
    "folder": (0xE838, "▤"),
    "person": (0xE77B, "☺"),
    "sparkle": (0xE706, "✦"),
    "settings": (0xE713, "⚙"),
    "photo": (0xE91B, "▣"),
    "warning": (0xE7BA, "!"),
    "left": (0xE76B, "‹"),
    "right": (0xE76C, "›"),
    "view": (0xE890, "◎"),
    "check": (0xE73E, "✓"),
    "up": (0xE70E, "˄"),
    "popout": (0xE8A7, "⧉"),
    "dock": (0xE73F, "⇲"),
}

_ICON_FAMILY: Optional[str] = None
_ICON_FAMILY_CHECKED = False


def _icon_family() -> Optional[str]:
    global _ICON_FAMILY, _ICON_FAMILY_CHECKED
    if not _ICON_FAMILY_CHECKED:
        _ICON_FAMILY_CHECKED = True
        families = set(QFontDatabase.families())
        for name in ("Segoe Fluent Icons", "Segoe MDL2 Assets"):
            if name in families:
                _ICON_FAMILY = name
                break
    return _ICON_FAMILY


def glyph_text(name: str) -> str:
    code, fallback = _GLYPHS.get(name, (0, "?"))
    return chr(code) if _icon_family() and code else fallback


def glyph_font(px: int) -> QFont:
    font = QFont(_icon_family() or "")
    font.setPixelSize(px)
    return font


def glyph_pixmap(name: str, color: str, px: int = 16) -> QPixmap:
    ratio = 2.0
    pixmap = QPixmap(int(px * ratio), int(px * ratio))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    painter.setPen(QColor(color))
    painter.setFont(glyph_font(int(px * 0.85)))
    painter.drawText(QRectF(0, 0, px, px), Qt.AlignmentFlag.AlignCenter, glyph_text(name))
    painter.end()
    return pixmap


def glyph_icon(name: str, color: str = COLORS["text"], px: int = 16,
               checked_color: Optional[str] = None) -> QIcon:
    icon = QIcon()
    icon.addPixmap(glyph_pixmap(name, color, px), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(glyph_pixmap(name, checked_color or color, px), QIcon.Mode.Normal, QIcon.State.On)
    icon.addPixmap(glyph_pixmap(name, COLORS["faint"], px), QIcon.Mode.Disabled, QIcon.State.Off)
    return icon


def repolish(widget: QWidget) -> None:
    """Re-apply the stylesheet after a dynamic property changed."""
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


# ─── images ──────────────────────────────────────────────────────────────

_RATIO = 2  # thumbnails are rendered at 2x so they stay sharp on HiDPI


def pil_to_qpixmap(image: Image.Image) -> QPixmap:
    image = image.convert("RGBA")
    data = image.tobytes("raw", "RGBA")
    qimg = QImage(data, image.width, image.height, QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(qimg.copy())


def load_thumbnail(path: str, size: int) -> Optional[QPixmap]:
    """Square, center-cropped, EXIF-rotated thumbnail at 2x; None on error."""
    try:
        with Image.open(path) as image:
            image.draft("RGB", (size * _RATIO * 2, size * _RATIO * 2))
            image = ImageOps.exif_transpose(image).convert("RGB")
            image = ImageOps.fit(image, (size * _RATIO, size * _RATIO), Image.LANCZOS)
    except Exception:
        return None
    pixmap = pil_to_qpixmap(image)
    pixmap.setDevicePixelRatio(_RATIO)
    return pixmap


def rounded_pixmap(pixmap: QPixmap, radius: float) -> QPixmap:
    ratio = pixmap.devicePixelRatio()
    out = QPixmap(pixmap.size())
    out.setDevicePixelRatio(ratio)
    out.fill(Qt.GlobalColor.transparent)
    painter = QPainter(out)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    path = QPainterPath()
    path.addRoundedRect(QRectF(0, 0, pixmap.width() / ratio, pixmap.height() / ratio), radius, radius)
    painter.setClipPath(path)
    painter.drawPixmap(0, 0, pixmap)
    painter.end()
    return out


def placeholder_tile(size: int, glyph: str, radius: float, accent: bool = True) -> QPixmap:
    """Gradient tile with a centered icon, e.g. the 'Real camera' card."""
    pixmap = QPixmap(size * _RATIO, size * _RATIO)
    pixmap.setDevicePixelRatio(_RATIO)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    gradient = QLinearGradient(0, 0, size, size)
    if accent:
        gradient.setColorAt(0, QColor("#2a2550"))
        gradient.setColorAt(1, QColor("#1a2a4a"))
    else:
        gradient.setColorAt(0, QColor(COLORS["surface3"]))
        gradient.setColorAt(1, QColor(COLORS["surface2"]))
    path = QPainterPath()
    path.addRoundedRect(QRectF(0, 0, size, size), radius, radius)
    painter.fillPath(path, gradient)
    painter.setPen(QColor(COLORS["accent_text"] if accent else COLORS["faint"]))
    painter.setFont(glyph_font(int(size * 0.32)))
    painter.drawText(QRectF(0, 0, size, size), Qt.AlignmentFlag.AlignCenter, glyph_text(glyph))
    painter.end()
    return pixmap


def circle_pixmap(pixmap: QPixmap, size: int) -> QPixmap:
    scaled = pixmap.scaled(
        size * _RATIO, size * _RATIO,
        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
        Qt.TransformationMode.SmoothTransformation,
    )
    scaled.setDevicePixelRatio(_RATIO)
    return rounded_pixmap(scaled, size / 2)


# ─── toggle switch ───────────────────────────────────────────────────────


class ToggleSwitch(QAbstractButton):
    """iOS-style switch with an animated knob."""

    def __init__(self, checked: bool = False, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(40, 22)
        self._offset = 1.0 if checked else 0.0
        self._anim = QPropertyAnimation(self, b"offset", self)
        self._anim.setDuration(140)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.toggled.connect(self._animate)

    def _get_offset(self) -> float:
        return self._offset

    def _set_offset(self, value: float) -> None:
        self._offset = value
        self.update()

    offset = Property(float, _get_offset, _set_offset)

    def _animate(self, checked: bool) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._offset)
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()

    def sizeHint(self) -> QSize:
        return QSize(40, 22)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        off = QColor(COLORS["surface4"])
        on = QColor(COLORS["accent"])
        t = self._offset
        track = QColor(
            int(off.red() + (on.red() - off.red()) * t),
            int(off.green() + (on.green() - off.green()) * t),
            int(off.blue() + (on.blue() - off.blue()) * t),
        )
        if not self.isEnabled():
            track.setAlpha(110)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(track)
        painter.drawRoundedRect(QRectF(0, 0, self.width(), self.height()), 11, 11)
        knob = 16
        x = 3 + (self.width() - knob - 6) * t
        painter.setBrush(QColor("#ffffff") if self.isEnabled() else QColor(COLORS["dim"]))
        painter.drawEllipse(QRectF(x, 3, knob, knob))
        painter.end()


# ─── layout building blocks ──────────────────────────────────────────────


class SettingRow(QWidget):
    """Title (+ optional description) on the left, a control on the right.
    Clicking anywhere on a row whose control is a switch flips the switch."""

    def __init__(self, title: str, desc: str = "", control: Optional[QWidget] = None,
                 tooltip: str = "", stacked: bool = False):
        super().__init__()
        self.control = control
        # stacked: text on top, control full width below (dropdowns in the
        # narrow settings column read better that way).
        layout = QVBoxLayout(self) if stacked else QHBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 8)
        layout.setSpacing(7 if stacked else 14)
        if stacked and control is not None:
            control.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        texts = QVBoxLayout()
        texts.setSpacing(2)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("rowTitle")
        texts.addWidget(self.title_label)
        if desc:
            self.desc_label = QLabel(desc)
            self.desc_label.setObjectName("rowDesc")
            self.desc_label.setWordWrap(True)
            texts.addWidget(self.desc_label)
        layout.addLayout(texts, 0 if stacked else 1)
        if control is not None:
            if stacked:
                layout.addWidget(control)
            else:
                layout.addWidget(control, 0, Qt.AlignmentFlag.AlignVCenter)
        if tooltip:
            self.setToolTip(tooltip)
        if isinstance(control, ToggleSwitch):
            self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mouseReleaseEvent(self, event) -> None:
        if (
            isinstance(self.control, ToggleSwitch)
            and self.control.isEnabled()
            and event.button() == Qt.MouseButton.LeftButton
            and self.rect().contains(event.position().toPoint())
        ):
            self.control.toggle()
        super().mouseReleaseEvent(event)


# ─── wheel-proof inputs ─────────────────────────────────────────────────
# Qt sliders and dropdowns change value under the mouse wheel, so scrolling
# the settings page over one silently changed a setting (the old
# customtkinter UI never did that). These never use the wheel: it scrolls
# the page they sit on instead, and it doesn't give them keyboard focus.
# Drag or click them as usual; after a click the arrow keys still work.


def _scroll_page_instead(widget: QWidget, event) -> None:
    area = widget.parentWidget()
    while area is not None and not isinstance(area, QAbstractScrollArea):
        area = area.parentWidget()
    if area is None:
        event.ignore()  # not on a scrolling page: let the parent have it
        return
    QApplication.sendEvent(area.viewport(), event)
    event.accept()


class NoWheelSlider(QSlider):
    def __init__(self, orientation=Qt.Orientation.Horizontal, parent=None):
        super().__init__(orientation, parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event) -> None:
        _scroll_page_instead(self, event)


class NoWheelComboBox(QComboBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event) -> None:
        _scroll_page_instead(self, event)


class SliderRow(QWidget):
    """Title and live value on one line, slider underneath."""

    valueChanged = Signal(float)

    def __init__(self, title: str, minimum: float, maximum: float, value: float,
                 scale: int, fmt, desc: str = "", tooltip: str = ""):
        super().__init__()
        self._scale = scale
        self._fmt = fmt
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 8)
        layout.setSpacing(4)
        top = QHBoxLayout()
        title_label = QLabel(title)
        title_label.setObjectName("rowTitle")
        self.value_label = QLabel(fmt(value))
        self.value_label.setObjectName("valueLabel")
        top.addWidget(title_label)
        top.addStretch(1)
        top.addWidget(self.value_label)
        layout.addLayout(top)
        if desc:
            desc_label = QLabel(desc)
            desc_label.setObjectName("rowDesc")
            desc_label.setWordWrap(True)
            layout.addWidget(desc_label)
        self.slider = NoWheelSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(int(minimum * scale), int(maximum * scale))
        self.slider.setValue(int(value * scale))
        self.slider.setCursor(Qt.CursorShape.PointingHandCursor)
        self.slider.valueChanged.connect(self._on_change)
        layout.addWidget(self.slider)
        if tooltip:
            self.setToolTip(tooltip)

    def _on_change(self, raw: int) -> None:
        value = raw / self._scale
        self.value_label.setText(self._fmt(value))
        self.valueChanged.emit(value)


class Card(QFrame):
    """Rounded surface with an optional small caps title; rows get dividers."""

    def __init__(self, title: str = "", subtitle: str = ""):
        super().__init__()
        self.setObjectName("card")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(16, 12, 16, 10)
        self._layout.setSpacing(0)
        self._rows = 0
        if title:
            label = QLabel(title.upper())
            label.setObjectName("cardTitle")
            font = label.font()
            font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.9)
            label.setFont(font)
            self._layout.addWidget(label)
            self._layout.addSpacing(2 if subtitle else 4)
        if subtitle:
            sub = QLabel(subtitle)
            sub.setObjectName("rowDesc")
            sub.setWordWrap(True)
            self._layout.addWidget(sub)
            self._layout.addSpacing(4)

    def add_row(self, widget: QWidget) -> QWidget:
        if self._rows:
            line = QFrame()
            line.setObjectName("divider")
            self._layout.addWidget(line)
        self._layout.addWidget(widget)
        self._rows += 1
        return widget

    def add_widget(self, widget: QWidget, spacing_before: int = 0) -> QWidget:
        if spacing_before:
            self._layout.addSpacing(spacing_before)
        self._layout.addWidget(widget)
        return widget

    def add_layout(self, layout: QLayout, spacing_before: int = 0) -> None:
        if spacing_before:
            self._layout.addSpacing(spacing_before)
        self._layout.addLayout(layout)


class FlowLayout(QLayout):
    """Lays children out left-to-right, wrapping to new lines (a grid that
    reflows with the window width)."""

    def __init__(self, parent: Optional[QWidget] = None, spacing: int = 12):
        super().__init__(parent)
        self._items: List = []
        self._spacing = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, width, 0), True)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._do_layout(rect, False)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        m = self.contentsMargins()
        area = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, line_height = area.x(), area.y(), 0
        for item in self._items:
            hint = item.sizeHint()
            next_x = x + hint.width() + self._spacing
            if next_x - self._spacing > area.right() + 1 and line_height > 0:
                x = area.x()
                y += line_height + self._spacing
                next_x = x + hint.width() + self._spacing
                line_height = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x = next_x
            line_height = max(line_height, hint.height())
        return y + line_height - rect.y() + m.bottom()


class SegmentedNav(QFrame):
    """Pill-style tab switcher."""

    currentChanged = Signal(int)

    def __init__(self, items: Sequence[Tuple[str, str]]):
        super().__init__()
        self.setObjectName("segmented")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(3)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        for i, (text, glyph) in enumerate(items):
            button = QPushButton(text)
            button.setObjectName("segment")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setIcon(glyph_icon(glyph, COLORS["dim"], 14, checked_color=COLORS["text"]))
            button.setIconSize(QSize(14, 14))
            self._group.addButton(button, i)
            layout.addWidget(button, 1)
        self._group.idClicked.connect(self.currentChanged.emit)
        self.set_current(0)

    def set_current(self, index: int) -> None:
        button = self._group.button(index)
        if button is not None:
            button.setChecked(True)


# ─── face library tiles ──────────────────────────────────────────────────

CARD_WIDTH = 156
THUMB_SIZE = 134


class FaceCard(QFrame):
    """One face in the library: thumbnail, name, hotkey chip."""

    clicked = Signal(str)
    menuRequested = Signal(str, QPoint)

    def __init__(self, key: str, name: str, thumbnail: Optional[QPixmap], hotkey: str,
                 missing: bool = False, show_menu: bool = True):
        super().__init__()
        self.key = key
        self.setObjectName("faceCard")
        self.setProperty("active", False)
        self.setProperty("missing", missing)
        self.setFixedWidth(CARD_WIDTH)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        self._thumb = QLabel()
        self._thumb.setFixedSize(THUMB_SIZE, THUMB_SIZE)
        if thumbnail is None:
            thumbnail = placeholder_tile(THUMB_SIZE, "warning" if missing else "person", 10, accent=False)
        self._thumb.setPixmap(rounded_pixmap(thumbnail, 10))
        layout.addWidget(self._thumb, 0, Qt.AlignmentFlag.AlignHCenter)

        self._badge = QLabel("ACTIVE", self._thumb)
        self._badge.setObjectName("activeBadge")
        self._badge.move(7, 7)
        self._badge.hide()
        if missing:
            missing_badge = QLabel("FILE MISSING", self._thumb)
            missing_badge.setObjectName("missingBadge")
            missing_badge.adjustSize()
            missing_badge.move(7, THUMB_SIZE - missing_badge.sizeHint().height() - 7)

        if show_menu:
            menu_button = QPushButton(glyph_text("more"), self._thumb)
            menu_button.setObjectName("cardMenu")
            menu_button.setFont(glyph_font(12))
            menu_button.setFixedSize(26, 26)
            menu_button.setCursor(Qt.CursorShape.PointingHandCursor)
            menu_button.setToolTip("Options")
            menu_button.move(THUMB_SIZE - 26 - 6, 6)
            menu_button.clicked.connect(
                lambda: self.menuRequested.emit(
                    self.key, menu_button.mapToGlobal(QPoint(0, menu_button.height() + 2))
                )
            )

        self._name = QLabel()
        self._name.setObjectName("faceName")
        self._full_name = name
        layout.addWidget(self._name)

        chip_row = QHBoxLayout()
        chip_row.setContentsMargins(0, 0, 0, 0)
        self._chip = QLabel()
        self._chip.setObjectName("hotkeyChip")
        chip_row.addWidget(self._chip)
        chip_row.addStretch(1)
        layout.addLayout(chip_row)
        self.set_hotkey(hotkey)
        self._update_name()

    def _update_name(self) -> None:
        self._name.ensurePolished()
        metrics = QFontMetrics(self._name.font())
        self._name.setText(
            metrics.elidedText(self._full_name, Qt.TextElideMode.ElideRight, CARD_WIDTH - 22)
        )
        self._name.setToolTip(self._full_name)

    def set_hotkey(self, hotkey: str, error: str = "") -> None:
        self._chip.setText(hotkey or "No hotkey")
        self._chip.setProperty("error", bool(error))
        self._chip.setToolTip(
            f"Hotkey {hotkey} is {error}. Pick another one in Hotkeys." if error
            else ("Press this anywhere to switch" if hotkey else "Right-click to set a hotkey")
        )
        repolish(self._chip)

    def set_active(self, active: bool) -> None:
        if bool(self.property("active")) == active:
            return
        self.setProperty("active", active)
        self._badge.setVisible(active)
        self._badge.adjustSize()
        repolish(self)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit(self.key)
        super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event) -> None:
        self.menuRequested.emit(self.key, event.globalPos())


class AddFaceCard(QFrame):
    """Dashed tile at the end of the grid that opens the file picker."""

    clicked = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("addCard")
        self.setFixedWidth(CARD_WIDTH)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.addStretch(1)
        icon = QLabel(glyph_text("add"))
        icon.setFont(glyph_font(26))
        icon.setStyleSheet(f"color: {COLORS['accent_text']};")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(icon)
        text = QLabel("Add faces")
        text.setObjectName("addCardText")
        text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(text)
        hint = QLabel("or drop images here")
        hint.setObjectName("hint")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(hint)
        layout.addStretch(1)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


# ─── hotkey recorder ─────────────────────────────────────────────────────

_MODIFIER_KEYS = {
    Qt.Key.Key_Shift, Qt.Key.Key_Control, Qt.Key.Key_Alt, Qt.Key.Key_Meta,
    Qt.Key.Key_AltGr, Qt.Key.Key_CapsLock, Qt.Key.Key_NumLock,
    Qt.Key.Key_Super_L, Qt.Key.Key_Super_R, Qt.Key.Key_unknown,
}
_MODIFIER_KEY_VALUES = {int(k.value) if hasattr(k, "value") else int(k) for k in _MODIFIER_KEYS}

_QT_KEY_NAMES = {
    Qt.Key.Key_Space: "Space", Qt.Key.Key_PageUp: "PgUp", Qt.Key.Key_PageDown: "PgDown",
    Qt.Key.Key_End: "End", Qt.Key.Key_Home: "Home", Qt.Key.Key_Left: "Left",
    Qt.Key.Key_Up: "Up", Qt.Key.Key_Right: "Right", Qt.Key.Key_Down: "Down",
    Qt.Key.Key_Insert: "Ins", Qt.Key.Key_Delete: "Del", Qt.Key.Key_Pause: "Pause",
    Qt.Key.Key_Print: "PrtSc", Qt.Key.Key_ScrollLock: "ScrollLock",
    Qt.Key.Key_Backspace: "Backspace", Qt.Key.Key_Tab: "Tab",
    Qt.Key.Key_Return: "Enter", Qt.Key.Key_Enter: "Enter", Qt.Key.Key_Escape: "Esc",
    Qt.Key.Key_Semicolon: ";", Qt.Key.Key_Equal: "=", Qt.Key.Key_Comma: ",",
    Qt.Key.Key_Minus: "-", Qt.Key.Key_Period: ".", Qt.Key.Key_Slash: "/",
    Qt.Key.Key_QuoteLeft: "`", Qt.Key.Key_BracketLeft: "[",
    Qt.Key.Key_Backslash: "\\", Qt.Key.Key_BracketRight: "]",
    Qt.Key.Key_Apostrophe: "'",
}
_QT_KEY_NAMES = {(int(k.value) if hasattr(k, "value") else int(k)): v for k, v in _QT_KEY_NAMES.items()}


def _key_int(key) -> int:
    return int(key.value) if hasattr(key, "value") else int(key)


def combo_from_event(event) -> str:
    """Key event -> hotkey text like 'Ctrl+Alt+1' ('' if unsupported)."""
    mods = event.modifiers()
    KM = Qt.KeyboardModifier
    parts = [
        name for flag, name in (
            (KM.ControlModifier, "Ctrl"), (KM.AltModifier, "Alt"),
            (KM.ShiftModifier, "Shift"), (KM.MetaModifier, "Win"),
        ) if mods & flag
    ]
    name = None
    if sys.platform == "win32":
        # The virtual-key code ignores Shift and keyboard layout, so Shift+1
        # records as "Shift+1" rather than "!".
        name = key_name_for_vk(event.nativeVirtualKey())
    if not name:
        k = _key_int(event.key())
        if _key_int(Qt.Key.Key_0) <= k <= _key_int(Qt.Key.Key_9) or _key_int(Qt.Key.Key_A) <= k <= _key_int(Qt.Key.Key_Z):
            name = chr(k)
            if name.isdigit() and mods & KM.KeypadModifier:
                name = "Num" + name
        elif _key_int(Qt.Key.Key_F1) <= k <= _key_int(Qt.Key.Key_F24):
            name = f"F{k - _key_int(Qt.Key.Key_F1) + 1}"
        else:
            name = _QT_KEY_NAMES.get(k)
    return "+".join(parts + [name]) if name else ""


class HotkeyButton(QPushButton):
    """Click, then press a key combination to record it.
    Esc cancels; Backspace or Delete clears the hotkey."""

    hotkeyChanged = Signal(str)
    recordingChanged = Signal(bool)

    def __init__(self, hotkey: str = ""):
        super().__init__()
        self.setObjectName("hotkeyButton")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._hotkey = hotkey
        self._error = ""
        self._recording = False
        self.setProperty("recording", False)
        self.setProperty("error", False)
        self.clicked.connect(self.start_recording)
        self._refresh()

    def hotkey(self) -> str:
        return self._hotkey

    def set_hotkey(self, hotkey: str) -> None:
        self._hotkey = hotkey
        self._refresh()

    def set_error(self, error: str) -> None:
        self._error = error
        self._refresh()

    def is_recording(self) -> bool:
        return self._recording

    def _refresh(self, text: Optional[str] = None) -> None:
        if text is None:
            text = "Press keys…" if self._recording else (self._hotkey or "Set hotkey")
        self.setText(text)
        self.setProperty("recording", self._recording)
        self.setProperty("empty", not self._hotkey and not self._recording)
        self.setProperty("error", bool(self._error) and not self._recording)
        if self._recording:
            self.setToolTip("Press the new key combination. Esc cancels, Delete clears.")
        elif self._error:
            self.setToolTip(f"{self._hotkey} is {self._error}. Click to pick another.")
        else:
            self.setToolTip("Click, then press a key combination")
        repolish(self)

    def start_recording(self) -> None:
        if self._recording:
            return
        self._recording = True
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self.grabKeyboard()
        self.recordingChanged.emit(True)
        self._refresh()

    def stop_recording(self) -> None:
        if not self._recording:
            return
        self._recording = False
        self.releaseKeyboard()
        self._refresh()
        self.recordingChanged.emit(False)

    def keyPressEvent(self, event) -> None:
        if not self._recording:
            super().keyPressEvent(event)
            return
        event.accept()
        key = _key_int(event.key())
        if key in _MODIFIER_KEY_VALUES:
            return  # wait for the real key
        no_mods = not (event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier)
        if no_mods and key == _key_int(Qt.Key.Key_Escape):
            self.stop_recording()
            return
        if no_mods and key in (_key_int(Qt.Key.Key_Backspace), _key_int(Qt.Key.Key_Delete)):
            self._hotkey = ""
            self._error = ""
            self.stop_recording()
            self.hotkeyChanged.emit("")
            return
        combo = combo_from_event(event)
        problem = hotkey_problem(combo) if combo else "That key can't be used as a hotkey."
        if problem:
            self._refresh("Add Ctrl or Alt…" if combo else "Try another key…")
            self.setToolTip(problem)
            return
        self._hotkey = combo
        self._error = ""
        self.stop_recording()
        self.hotkeyChanged.emit(combo)

    def keyReleaseEvent(self, event) -> None:
        if self._recording:
            event.accept()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event) -> None:
        self.stop_recording()
        super().focusOutEvent(event)


def make_icon_button(glyph: str, tooltip: str, object_name: str = "") -> QPushButton:
    button = QPushButton()
    if object_name:
        button.setObjectName(object_name)
    button.setIcon(glyph_icon(glyph, COLORS["text"], 16))
    button.setIconSize(QSize(16, 16))
    button.setToolTip(tooltip)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    button.setFixedSize(36, 34)
    return button


def fixed_width(widget: QWidget, width: int) -> QWidget:
    widget.setFixedWidth(width)
    widget.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    return widget
