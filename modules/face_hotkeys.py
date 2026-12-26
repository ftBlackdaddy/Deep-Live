"""Face library and system-wide hotkeys.

The face library is the set of source-face images you switch between while
live. Each face, plus the special "Real camera" entry (no swap at all, your
normal webcam), can be bound to a keyboard shortcut.

On Windows the shortcuts are registered with the Win32 RegisterHotKey API, so
they fire while another app (OBS, Discord, a game) has focus. That needs no
extra package: a small background thread owns the registrations and runs a
message loop. Some games stop RegisterHotKey from working while they have
focus, so that thread also polls the bound keys (see PressTracker).
Elsewhere the UI falls back to in-app Qt shortcuts.

Hotkeys are stored as readable text such as "Ctrl+Alt+1". Modifiers come
first in a fixed order (Ctrl, Alt, Shift, Win), then exactly one key name from
KEY_CODES. No key name contains "+", so splitting on "+" is unambiguous.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import uuid
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBRARY_FILE = os.path.join(ROOT_DIR, "face_library.json")

# Action ids. A face's action id is FACE_PREFIX + its id.
ORIGINAL = "original"  # show the real camera, no swap
NEXT = "next"
PREVIOUS = "previous"
FACE_PREFIX = "face:"

DEFAULT_HOTKEYS = {
    ORIGINAL: "Ctrl+Alt+0",
    NEXT: "Ctrl+Alt+Right",
    PREVIOUS: "Ctrl+Alt+Left",
}


# ─── hotkey text <-> key codes ───────────────────────────────────────────

MODIFIER_ORDER = ("Ctrl", "Alt", "Shift", "Win")
_MODIFIER_ALIASES = {
    "ctrl": "Ctrl", "control": "Ctrl",
    "alt": "Alt",
    "shift": "Shift",
    "win": "Win", "meta": "Win", "super": "Win", "cmd": "Win",
}

# Key name -> Windows virtual-key code.
KEY_CODES: Dict[str, int] = {}
for _c in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    KEY_CODES[_c] = ord(_c)
for _n in range(1, 25):
    KEY_CODES[f"F{_n}"] = 0x6F + _n
for _n in range(10):
    KEY_CODES[f"Num{_n}"] = 0x60 + _n
KEY_CODES.update({
    "Backspace": 0x08, "Tab": 0x09, "Enter": 0x0D, "Pause": 0x13,
    "Esc": 0x1B, "Space": 0x20, "PgUp": 0x21, "PgDown": 0x22,
    "End": 0x23, "Home": 0x24, "Left": 0x25, "Up": 0x26,
    "Right": 0x27, "Down": 0x28, "PrtSc": 0x2C, "Ins": 0x2D,
    "Del": 0x2E, "NumMul": 0x6A, "NumAdd": 0x6B, "NumSub": 0x6D,
    "NumDec": 0x6E, "NumDiv": 0x6F, "ScrollLock": 0x91,
    ";": 0xBA, "=": 0xBB, ",": 0xBC, "-": 0xBD, ".": 0xBE, "/": 0xBF,
    "`": 0xC0, "[": 0xDB, "\\": 0xDC, "]": 0xDD, "'": 0xDE,
})
_KEY_BY_LOWER = {name.lower(): name for name in KEY_CODES}
_NAME_BY_VK = {vk: name for name, vk in KEY_CODES.items()}

# Keys that only make sense with a modifier: alone they would swallow normal
# typing system-wide.
_NEEDS_MODIFIER = set("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ") | {
    "Backspace", "Tab", "Enter", "Esc", "Space", ";", "=", ",", "-", ".",
    "/", "`", "[", "\\", "]", "'", "Left", "Right", "Up", "Down",
    "Home", "End", "PgUp", "PgDown", "Ins", "Del",
}


def key_name_for_vk(vk: int) -> Optional[str]:
    """Windows virtual-key code -> key name (None if unsupported)."""
    return _NAME_BY_VK.get(int(vk or 0))


def parse_hotkey(text: str) -> Optional[Tuple[Tuple[str, ...], str]]:
    """'ctrl+alt+1' -> (('Ctrl', 'Alt'), '1'); None if not a valid hotkey."""
    if not text or not isinstance(text, str):
        return None
    parts = [p.strip() for p in text.split("+")]
    if not parts or not parts[-1]:
        return None
    key = _KEY_BY_LOWER.get(parts[-1].lower())
    if key is None:
        return None
    mods = set()
    for part in parts[:-1]:
        mod = _MODIFIER_ALIASES.get(part.lower())
        if mod is None:
            return None
        mods.add(mod)
    return tuple(m for m in MODIFIER_ORDER if m in mods), key


def normalize_hotkey(text: str) -> str:
    """Canonical text for a hotkey, or '' if it is not valid."""
    parsed = parse_hotkey(text)
    if parsed is None:
        return ""
    mods, key = parsed
    return "+".join((*mods, key))


def hotkey_problem(text: str) -> Optional[str]:
    """Why this hotkey is a bad idea, or None if it is fine."""
    parsed = parse_hotkey(text)
    if parsed is None:
        return "That key can't be used as a hotkey."
    mods, key = parsed
    if not mods and key in _NEEDS_MODIFIER:
        return "Add Ctrl, Alt, Shift or Win, or that key stops typing everywhere."
    if mods == ("Shift",) and key in _NEEDS_MODIFIER:
        return "Shift alone would block typing that character. Add Ctrl or Alt."
    return None


_WIN_MOD_FLAGS = {"Alt": 0x0001, "Ctrl": 0x0002, "Shift": 0x0004, "Win": 0x0008}


def win32_codes(text: str) -> Optional[Tuple[int, int]]:
    """Hotkey text -> (RegisterHotKey modifier flags, virtual-key code)."""
    parsed = parse_hotkey(text)
    if parsed is None:
        return None
    mods, key = parsed
    flags = 0
    for mod in mods:
        flags |= _WIN_MOD_FLAGS[mod]
    return flags, KEY_CODES[key]


# ─── face library ────────────────────────────────────────────────────────


@dataclass
class FaceEntry:
    id: str
    path: str
    name: str
    hotkey: str = ""

    @property
    def action(self) -> str:
        return FACE_PREFIX + self.id

    def exists(self) -> bool:
        return os.path.isfile(self.path)


def _same_path(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


class FaceLibrary:
    """Faces, their hotkeys, and which one is active. Saved as JSON."""

    def __init__(self, file: str = LIBRARY_FILE):
        self.file = file
        self.faces: List[FaceEntry] = []
        # Hotkeys for the non-face actions (ORIGINAL, NEXT, PREVIOUS).
        self.hotkeys: Dict[str, str] = dict(DEFAULT_HOTKEYS)
        # Face id, ORIGINAL, or None (nothing chosen from the library).
        self.active: Optional[str] = None
        self.hotkeys_enabled: bool = True

    # ── persistence ──────────────────────────────────────────────────────

    def load(self) -> None:
        try:
            with open(self.file, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        faces = []
        seen_ids = set()
        saved = data.get("faces")
        for raw in saved if isinstance(saved, list) else []:
            if not isinstance(raw, dict) or not isinstance(raw.get("path"), str):
                continue
            face_id = str(raw.get("id") or uuid.uuid4().hex[:8])
            if face_id in seen_ids:
                face_id = uuid.uuid4().hex[:8]
            seen_ids.add(face_id)
            path = raw["path"]
            name = str(raw.get("name") or _default_name(path))
            faces.append(FaceEntry(face_id, path, name, normalize_hotkey(raw.get("hotkey", ""))))
        self.faces = faces
        hotkeys = data.get("hotkeys")
        if isinstance(hotkeys, dict):
            for action in DEFAULT_HOTKEYS:
                if action in hotkeys:
                    self.hotkeys[action] = normalize_hotkey(hotkeys.get(action) or "")
        active = data.get("active")
        if active == ORIGINAL or self.find(active) is not None:
            self.active = active
        self.hotkeys_enabled = bool(data.get("hotkeys_enabled", True))
        self._drop_duplicate_hotkeys()

    def save(self) -> None:
        data = {
            "faces": [
                {"id": f.id, "name": f.name, "path": f.path, "hotkey": f.hotkey}
                for f in self.faces
            ],
            "hotkeys": dict(self.hotkeys),
            "active": self.active,
            "hotkeys_enabled": self.hotkeys_enabled,
        }
        tmp = self.file + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2)
            os.replace(tmp, self.file)
        except OSError as error:
            print(f"[faces] Could not save face library: {error}")

    # ── faces ────────────────────────────────────────────────────────────

    def find(self, face_id: Optional[str]) -> Optional[FaceEntry]:
        if not face_id:
            return None
        for face in self.faces:
            if face.id == face_id:
                return face
        return None

    def find_by_path(self, path: str) -> Optional[FaceEntry]:
        for face in self.faces:
            if _same_path(face.path, path):
                return face
        return None

    def add(self, path: str) -> Tuple[FaceEntry, bool]:
        """Add an image; returns (entry, was_new). Re-adding returns the old one."""
        existing = self.find_by_path(path)
        if existing is not None:
            return existing, False
        entry = FaceEntry(uuid.uuid4().hex[:8], os.path.abspath(path), _default_name(path))
        entry.hotkey = self._free_default_hotkey()
        self.faces.append(entry)
        return entry, True

    def remove(self, face_id: str) -> Optional[FaceEntry]:
        face = self.find(face_id)
        if face is None:
            return None
        self.faces.remove(face)
        if self.active == face_id:
            self.active = None
        return face

    def move(self, face_id: str, step: int) -> None:
        face = self.find(face_id)
        if face is None:
            return
        i = self.faces.index(face)
        j = max(0, min(len(self.faces) - 1, i + step))
        self.faces.insert(j, self.faces.pop(i))

    def cycle(self, step: int) -> Optional[FaceEntry]:
        """The face `step` places after the active one, skipping missing files."""
        usable = [f for f in self.faces if f.exists()]
        if not usable:
            return None
        current = self.find(self.active)
        if current not in usable:
            return usable[0] if step > 0 else usable[-1]
        i = usable.index(current)
        return usable[(i + step) % len(usable)]

    # ── hotkeys ──────────────────────────────────────────────────────────

    def hotkey_for(self, action: str) -> str:
        if action.startswith(FACE_PREFIX):
            face = self.find(action[len(FACE_PREFIX):])
            return face.hotkey if face else ""
        return self.hotkeys.get(action, "")

    def set_hotkey(self, action: str, hotkey: str) -> Optional[str]:
        """Bind `hotkey` to `action`. If another action had it, that one is
        unbound and its action id returned, so the UI can say so."""
        hotkey = normalize_hotkey(hotkey)
        taken_from = None
        if hotkey:
            for other, combo in self.bindings().items():
                if other != action and combo == hotkey:
                    self._assign(other, "")
                    taken_from = other
        self._assign(action, hotkey)
        return taken_from

    def bindings(self) -> Dict[str, str]:
        """Every bound action -> hotkey."""
        result = {a: k for a, k in self.hotkeys.items() if k}
        for face in self.faces:
            if face.hotkey:
                result[face.action] = face.hotkey
        return result

    def label_for(self, action: str) -> str:
        if action == ORIGINAL:
            return "Real camera"
        if action == NEXT:
            return "Next face"
        if action == PREVIOUS:
            return "Previous face"
        face = self.find(action[len(FACE_PREFIX):]) if action.startswith(FACE_PREFIX) else None
        return face.name if face else action

    def _assign(self, action: str, hotkey: str) -> None:
        if action.startswith(FACE_PREFIX):
            face = self.find(action[len(FACE_PREFIX):])
            if face is not None:
                face.hotkey = hotkey
        elif action in DEFAULT_HOTKEYS:
            self.hotkeys[action] = hotkey

    def _free_default_hotkey(self) -> str:
        used = set(self.bindings().values())
        for n in range(1, 10):
            combo = f"Ctrl+Alt+{n}"
            if combo not in used:
                return combo
        return ""

    def _drop_duplicate_hotkeys(self) -> None:
        seen = set()
        for action in list(DEFAULT_HOTKEYS) + [f.action for f in self.faces]:
            combo = self.hotkey_for(action)
            if not combo:
                continue
            if combo in seen:
                self._assign(action, "")
            seen.add(combo)


def _default_name(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem.replace("_", " ").strip() or "Face"


# ─── Windows global hotkeys ──────────────────────────────────────────────

# RegisterHotKey modifier flag -> the virtual keys that count as it.
_MOD_KEYS = {
    0x0002: (0x11,),        # Ctrl  (VK_CONTROL: either side)
    0x0001: (0x12,),        # Alt   (VK_MENU)
    0x0004: (0x10,),        # Shift (VK_SHIFT)
    0x0008: (0x5B, 0x5C),   # Win   (VK_LWIN, VK_RWIN)
}


def combo_down(flags: int, vk: int, is_down: Callable[[int], bool]) -> bool:
    """True while exactly this combination is held: the key, every modifier
    in ``flags``, and no other modifier (RegisterHotKey's rule too)."""
    if not is_down(vk):
        return False
    for flag, keys in _MOD_KEYS.items():
        if any(is_down(k) for k in keys) != bool(flags & flag):
            return False
    return True


class PressTracker:
    """Turns two ways of noticing a hotkey into one trigger per press.

    WM_HOTKEY is the normal way. Polling the key state is the backup for
    games that stop Windows from delivering WM_HOTKEY while they have focus
    (many do during a match, through raw keyboard input). A press seen by
    polling waits ``GRACE`` seconds for its WM_HOTKEY, so a press that gets
    both still fires once; a press nothing else reports fires from polling.
    A press ends when polling sees the keys released."""

    GRACE = 0.04

    def __init__(self, clock: Callable[[], float] = None) -> None:
        import time

        self._clock = clock or time.monotonic
        self._held: Dict[str, bool] = {}
        self._first_seen: Dict[str, float] = {}

    def on_message(self, action: str) -> bool:
        """WM_HOTKEY arrived. Returns True if the action should fire."""
        self._first_seen.pop(action, None)
        if self._held.get(action):
            return False
        self._held[action] = True
        return True

    def on_poll(self, action: str, down: bool) -> bool:
        """The polled state of the action's keys. True means fire now."""
        if not down:
            self._held.pop(action, None)
            self._first_seen.pop(action, None)
            return False
        if self._held.get(action):
            return False
        now = self._clock()
        first = self._first_seen.setdefault(action, now)
        if now - first < self.GRACE:
            return False
        self._first_seen.pop(action, None)
        self._held[action] = True
        return True

    def forget(self) -> None:
        self._held.clear()
        self._first_seen.clear()


class Win32GlobalHotkeys:
    """System-wide hotkeys through RegisterHotKey, on a private thread.

    RegisterHotKey posts WM_HOTKEY to the thread that registered the key, so
    one daemon thread registers everything and runs a message loop. Other
    threads ask it to re-register by posting a private message and waiting
    for the result. `on_trigger(action)` runs on that thread: keep it cheap
    (the UI just emits a Qt signal from it).

    Some full-screen games keep WM_HOTKEY from arriving while they have
    focus. So the same thread also checks the registered combinations'
    key state every ``_POLL_MS`` (GetAsyncKeyState, as OBS does for its
    hotkeys) and PressTracker makes sure each press fires only once.
    """

    _WM_HOTKEY = 0x0312
    _WM_QUIT = 0x0012
    _WM_REBIND = 0x0400 + 0x2D1  # WM_USER + private offset
    _MOD_NOREPEAT = 0x4000
    _ERROR_HOTKEY_ALREADY_REGISTERED = 1409
    _PM_REMOVE = 0x0001
    _QS_ALLINPUT = 0x04FF
    _INFINITE = 0xFFFFFFFF
    _POLL_MS = 15

    def __init__(self, on_trigger: Callable[[str], None]):
        import ctypes
        from ctypes import wintypes

        self._ctypes = ctypes
        self._wintypes = wintypes
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        u = self._user32
        u.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
        u.RegisterHotKey.restype = wintypes.BOOL
        u.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
        u.UnregisterHotKey.restype = wintypes.BOOL
        u.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
        u.GetMessageW.restype = wintypes.BOOL
        u.PeekMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT]
        u.PeekMessageW.restype = wintypes.BOOL
        u.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        u.PostThreadMessageW.restype = wintypes.BOOL
        u.MsgWaitForMultipleObjects.argtypes = [
            wintypes.DWORD, ctypes.c_void_p, wintypes.BOOL, wintypes.DWORD, wintypes.DWORD,
        ]
        u.MsgWaitForMultipleObjects.restype = wintypes.DWORD
        u.GetAsyncKeyState.argtypes = [ctypes.c_int]
        u.GetAsyncKeyState.restype = ctypes.c_short
        self._kernel32.GetCurrentThreadId.restype = wintypes.DWORD

        self._on_trigger = on_trigger
        self._thread: Optional[threading.Thread] = None
        self._thread_id = 0
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._pending: Dict[str, str] = {}
        self._result: Dict[str, str] = {}
        self._registered: Dict[int, str] = {}
        # action -> (modifier flags, virtual key), for the registered ones.
        self._codes: Dict[str, Tuple[int, int]] = {}
        self._presses = PressTracker()
        self._bindings: Dict[str, str] = {}
        self._suspended = False

    # ── public API (any thread) ──────────────────────────────────────────

    def set_bindings(self, bindings: Dict[str, str]) -> Dict[str, str]:
        """Register exactly these action -> hotkey bindings. Returns
        {action: problem} for the ones Windows refused."""
        self._bindings = dict(bindings)
        return self._apply()

    def suspend(self) -> None:
        """Release every hotkey (while the user records a new one)."""
        self._suspended = True
        self._apply()

    def resume(self) -> Dict[str, str]:
        self._suspended = False
        return self._apply()

    def stop(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._user32.PostThreadMessageW(self._thread_id, self._WM_QUIT, 0, 0)
            self._thread.join(1.0)

    # ── internals ────────────────────────────────────────────────────────

    def _apply(self) -> Dict[str, str]:
        if not self._ensure_thread():
            return {a: "hotkey service unavailable" for a in self._bindings}
        with self._lock:
            self._pending = {} if self._suspended else dict(self._bindings)
            self._done.clear()
            posted = self._user32.PostThreadMessageW(self._thread_id, self._WM_REBIND, 0, 0)
        if posted:
            self._done.wait(2.0)
        return dict(self._result)

    def _ensure_thread(self) -> bool:
        if self._thread is not None and self._thread.is_alive():
            return True
        self._ready.clear()
        self._thread = threading.Thread(target=self._run, name="global-hotkeys", daemon=True)
        self._thread.start()
        return self._ready.wait(2.0)

    def _run(self) -> None:
        ctypes, wintypes, u = self._ctypes, self._wintypes, self._user32
        self._thread_id = self._kernel32.GetCurrentThreadId()
        msg = wintypes.MSG()
        # Touch the message queue so PostThreadMessage works right away.
        u.PeekMessageW(ctypes.byref(msg), None, 0x0400, 0x0400, 0)
        self._ready.set()
        try:
            while True:
                # Sleep until a message arrives, or until the next key poll
                # while any hotkey is registered.
                timeout = self._POLL_MS if self._codes else self._INFINITE
                u.MsgWaitForMultipleObjects(0, None, False, timeout, self._QS_ALLINPUT)
                quit_requested = False
                while u.PeekMessageW(ctypes.byref(msg), None, 0, 0, self._PM_REMOVE):
                    if msg.message == self._WM_QUIT:
                        quit_requested = True
                        break
                    if msg.message == self._WM_HOTKEY:
                        action = self._registered.get(int(msg.wParam))
                        if action and self._presses.on_message(action):
                            self._fire(action)
                    elif msg.message == self._WM_REBIND:
                        self._rebind()
                if quit_requested:
                    break
                if self._codes:
                    self._poll()
        finally:
            self._unregister_all()

    def _fire(self, action: str) -> None:
        try:
            self._on_trigger(action)
        except Exception as error:  # never kill the loop
            print(f"[hotkeys] handler failed: {error}")

    def _key_down(self, vk: int) -> bool:
        return bool(self._user32.GetAsyncKeyState(vk) & 0x8000)

    def _poll(self) -> None:
        """The backup for games that swallow WM_HOTKEY (see PressTracker)."""
        for action, (flags, vk) in list(self._codes.items()):
            if self._presses.on_poll(action, combo_down(flags, vk, self._key_down)):
                self._fire(action)

    def _rebind(self) -> None:
        with self._lock:
            desired = dict(self._pending)
        self._unregister_all()
        errors: Dict[str, str] = {}
        next_id = 1
        for action, combo in desired.items():
            codes = win32_codes(combo)
            if codes is None:
                errors[action] = "unsupported key"
                continue
            flags, vk = codes
            if self._user32.RegisterHotKey(None, next_id, flags | self._MOD_NOREPEAT, vk):
                self._registered[next_id] = action
                self._codes[action] = (flags, vk)
                next_id += 1
            else:
                code = self._ctypes.get_last_error()
                if code == self._ERROR_HOTKEY_ALREADY_REGISTERED:
                    errors[action] = "already used by another app"
                else:
                    errors[action] = f"Windows refused it (error {code})"
        self._result = errors
        self._done.set()

    def _unregister_all(self) -> None:
        for hotkey_id in list(self._registered):
            self._user32.UnregisterHotKey(None, hotkey_id)
        self._registered.clear()
        self._codes.clear()
        self._presses.forget()


def global_hotkeys_supported() -> bool:
    return sys.platform == "win32"
