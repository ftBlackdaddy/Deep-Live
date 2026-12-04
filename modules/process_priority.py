"""Keep live mode fast while a game is using the CPU and graphics card.

Windows favours whatever is in the foreground. A full-screen game gets the GPU
first, so every inference the live loop waits on takes longer. Once our window
is covered, Windows can also treat the process as background work and move its
threads to slower cores (EcoQoS). While live mode runs with "Stay fast while
gaming" on (Live > Performance), this module:

* asks the Windows GPU scheduler to run this process's GPU work, CUDA included,
  at HIGH priority (D3DKMTSetProcessSchedulingPriorityClass), falling back to
  ABOVE_NORMAL. It never asks for REALTIME, which needs admin rights and can
  stall the desktop.
* raises the CPU priority class to ABOVE_NORMAL. Not HIGH, so input, audio and
  the game stay responsive.
* opts the process out of power throttling, so it keeps the fast cores and its
  timer resolution while the window is hidden.

All of it is best effort and affects this process only. disable() undoes it,
and off Windows every call does nothing. No Qt in here: the UI calls enable()
when live starts and disable() when it stops.

Measured on an RTX 5070 Ti with hardware GPU scheduling off and Rainbow Six
Siege uncapped in front: the GPU priority class, HIGH or even REALTIME, did
not change how fast CUDA work ran (about 4x slower than with the game in the
background). It is kept because it may matter with hardware scheduling on.
What did help is doing less GPU work per frame: CUDA graphs
(modules/cuda_graph.py) and, while LoadMonitor below reports live mode as
busy, masks on alternate frames (face_occluder.py).
"""

from __future__ import annotations

import sys
import threading
from typing import Optional

# CPU priority classes (SetPriorityClass). The values are flags, not ordered.
IDLE_PRIORITY_CLASS = 0x40
BELOW_NORMAL_PRIORITY_CLASS = 0x4000
NORMAL_PRIORITY_CLASS = 0x20
ABOVE_NORMAL_PRIORITY_CLASS = 0x8000
HIGH_PRIORITY_CLASS = 0x80
REALTIME_PRIORITY_CLASS = 0x100

_CPU_RANK = {
    IDLE_PRIORITY_CLASS: 0,
    BELOW_NORMAL_PRIORITY_CLASS: 1,
    NORMAL_PRIORITY_CLASS: 2,
    ABOVE_NORMAL_PRIORITY_CLASS: 3,
    HIGH_PRIORITY_CLASS: 4,
    REALTIME_PRIORITY_CLASS: 5,
}

# GPU scheduling priority classes (D3DKMT_SCHEDULINGPRIORITYCLASS), ordered.
GPU_IDLE = 0
GPU_BELOW_NORMAL = 1
GPU_NORMAL = 2
GPU_ABOVE_NORMAL = 3
GPU_HIGH = 4
GPU_REALTIME = 5

_LEVEL_NAMES = ("idle", "below normal", "normal", "above normal", "high", "realtime")

# SetProcessInformation(ProcessPowerThrottling) and its mechanisms.
PROCESS_POWER_THROTTLING = 4
POWER_THROTTLING_VERSION = 1
THROTTLE_EXECUTION_SPEED = 0x1
THROTTLE_IGNORE_TIMER_RESOLUTION = 0x4  # Windows 11 only

STATUS_SUCCESS = 0


def _cpu_name(priority_class: int) -> str:
    rank = _CPU_RANK.get(priority_class)
    return _LEVEL_NAMES[rank] if rank is not None else hex(priority_class)


def _gpu_name(level: int) -> str:
    return _LEVEL_NAMES[level] if 0 <= level < len(_LEVEL_NAMES) else str(level)


class WinApi:
    """The few Win32 calls used here, on private DLL handles.

    Private handles keep the argtypes set here away from code that shares
    ctypes.windll.kernel32 (launcher.pyw, core.py)."""

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        gdi32 = ctypes.WinDLL("gdi32")

        kernel32.GetCurrentProcess.argtypes = []
        # HANDLE restype: the -1 pseudo-handle must stay pointer-sized on x64.
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.GetPriorityClass.argtypes = [wintypes.HANDLE]
        kernel32.GetPriorityClass.restype = wintypes.DWORD
        kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetPriorityClass.restype = wintypes.BOOL

        set_info = getattr(kernel32, "SetProcessInformation", None)
        if set_info is not None:
            set_info.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
            set_info.restype = wintypes.BOOL

        gpu_set = getattr(gdi32, "D3DKMTSetProcessSchedulingPriorityClass", None)
        gpu_get = getattr(gdi32, "D3DKMTGetProcessSchedulingPriorityClass", None)
        if gpu_set is not None and gpu_get is not None:
            gpu_set.argtypes = [wintypes.HANDLE, ctypes.c_int]
            gpu_set.restype = ctypes.c_long  # NTSTATUS
            gpu_get.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_int)]
            gpu_get.restype = ctypes.c_long
        else:
            gpu_set = gpu_get = None

        class _ThrottlingState(ctypes.Structure):
            _fields_ = [
                ("Version", wintypes.ULONG),
                ("ControlMask", wintypes.ULONG),
                ("StateMask", wintypes.ULONG),
            ]

        self._ctypes = ctypes
        self._kernel32 = kernel32
        self._set_info = set_info
        self._gpu_set = gpu_set
        self._gpu_get = gpu_get
        self._throttling_state = _ThrottlingState
        # A pseudo-handle for this process: valid everywhere, never closed.
        self._process = kernel32.GetCurrentProcess()

    def get_cpu_class(self) -> int:
        """The current CPU priority class, or 0 if it can't be read."""
        return int(self._kernel32.GetPriorityClass(self._process))

    def set_cpu_class(self, priority_class: int) -> bool:
        return bool(self._kernel32.SetPriorityClass(self._process, priority_class))

    def set_power_throttling(self, control_mask: int, state_mask: int) -> bool:
        if self._set_info is None:
            return False
        state = self._throttling_state(POWER_THROTTLING_VERSION, control_mask, state_mask)
        return bool(self._set_info(
            self._process, PROCESS_POWER_THROTTLING,
            self._ctypes.byref(state), self._ctypes.sizeof(state),
        ))

    def has_gpu_priority(self) -> bool:
        return self._gpu_set is not None

    def get_gpu_class(self) -> Optional[int]:
        if self._gpu_get is None:
            return None
        level = self._ctypes.c_int(-1)
        if self._gpu_get(self._process, self._ctypes.byref(level)) != STATUS_SUCCESS:
            return None
        return level.value

    def set_gpu_class(self, level: int) -> int:
        """Returns the NTSTATUS (0 on success)."""
        if self._gpu_set is None:
            return -1
        return int(self._gpu_set(self._process, level))

    def hags_enabled(self) -> Optional[bool]:
        """Hardware-accelerated GPU scheduling: True/False, None if unknown."""
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers",
            ) as key:
                value, _type = winreg.QueryValueEx(key, "HwSchMode")
        except OSError:
            return None
        return value == 2


class PriorityBoost:
    """Raises this process's priorities on enable() and restores them on
    disable(). Only what enable() actually changed is restored, and a
    priority that is already higher (set by the user) is never lowered."""

    def __init__(self, api) -> None:
        self._api = api
        self._lock = threading.Lock()
        self._active = False
        self._summary = ""
        self._hint = ""
        self._cpu_restore: Optional[int] = None
        self._gpu_restore: Optional[int] = None
        self._throttling_changed = False

    def is_active(self) -> bool:
        return self._active

    @property
    def hint(self) -> str:
        """Extra advice from the last enable(), or ""."""
        return self._hint

    def enable(self) -> str:
        """Apply the boost. Returns a one-line summary for the log."""
        with self._lock:
            if self._api is None:
                return "Priority boost is only available on Windows"
            if self._active:
                return self._summary
            parts = [self._raise_cpu(), self._stop_throttling(), self._raise_gpu()]
            self._active = True
            self._summary = "Priority boost on: " + ", ".join(parts)
            self._hint = ""
            if self._api.hags_enabled() is False:
                self._hint = (
                    "If a game still slows live mode down, try turning on "
                    "Hardware-accelerated GPU scheduling (Windows Settings > "
                    "System > Display > Graphics) and restarting."
                )
            return self._summary

    def disable(self) -> str:
        """Undo enable(). Does nothing when the boost is not on."""
        with self._lock:
            if not self._active:
                return ""
            api = self._api
            if self._cpu_restore is not None:
                api.set_cpu_class(self._cpu_restore)
            if self._throttling_changed:
                api.set_power_throttling(0, 0)  # let Windows decide again
            if self._gpu_restore is not None:
                api.set_gpu_class(self._gpu_restore)
            self._active = False
            self._summary = ""
            self._hint = ""
            self._cpu_restore = None
            self._gpu_restore = None
            self._throttling_changed = False
            return "Priority boost off"

    # ── pieces of enable() ───────────────────────────────────────────────

    def _raise_cpu(self) -> str:
        api = self._api
        original = api.get_cpu_class()
        rank = _CPU_RANK.get(original)
        if rank is None:
            return "CPU unchanged"
        if rank >= _CPU_RANK[ABOVE_NORMAL_PRIORITY_CLASS]:
            return f"CPU already {_cpu_name(original)}"
        if not api.set_cpu_class(ABOVE_NORMAL_PRIORITY_CLASS):
            return "CPU unchanged"
        self._cpu_restore = original
        return "CPU above normal"

    def _stop_throttling(self) -> str:
        api = self._api
        # Windows 10 rejects IGNORE_TIMER_RESOLUTION; retry without it.
        if api.set_power_throttling(
            THROTTLE_EXECUTION_SPEED | THROTTLE_IGNORE_TIMER_RESOLUTION, 0
        ) or api.set_power_throttling(THROTTLE_EXECUTION_SPEED, 0):
            self._throttling_changed = True
            return "background throttling off"
        return "background throttling unchanged"

    def _raise_gpu(self) -> str:
        api = self._api
        if not api.has_gpu_priority():
            return "GPU priority unavailable"
        current = api.get_gpu_class()
        original = GPU_NORMAL if current is None else current
        if original >= GPU_HIGH:
            return f"GPU already {_gpu_name(original)}"
        touched = False
        last_status = None
        for level in (GPU_HIGH, GPU_ABOVE_NORMAL):
            if level <= original:
                break
            status = api.set_gpu_class(level)
            if status == STATUS_SUCCESS:
                touched = True
                # Only a level that reads back is taken as granted.
                if api.get_gpu_class() == level:
                    self._gpu_restore = original
                    return f"GPU {_gpu_name(level)}"
            last_status = status
        if touched:
            api.set_gpu_class(original)
        if last_status not in (None, STATUS_SUCCESS):
            return f"GPU unchanged (0x{last_status & 0xFFFFFFFF:08X})"
        return "GPU unchanged"


class LoadMonitor:
    """Tells the live worker when frames take longer than the camera allows.

    Feed it each frame's processing time. It averages them and turns busy
    once the average has stayed past the camera's frame interval for
    ``PERSIST_FRAMES`` frames in a row, and back once it has stayed well
    under it as long. Each state is also held for a couple of seconds. So a
    single slow frame (a new source face being read), or the time saved by
    being busy, can't make it flip back and forth."""

    ENTER = 1.05      # busy above 105% of the frame interval
    EXIT = 0.75       # not busy again below 75%
    PERSIST_FRAMES = 15
    HOLD_SECONDS = 2.0
    ALPHA = 0.15      # weight of the newest frame in the average
    # The first frames of a session wait for models to load (seconds each):
    # skip them, and count no frame as more than 2 intervals, so a few huge
    # frames can't hold the average up long enough to look like a game.
    WARMUP_FRAMES = 15
    MAX_SAMPLE = 2.0

    def __init__(self, camera_fps: float, clock=None) -> None:
        import time

        self._clock = clock or time.monotonic
        self._budget = 1.0 / max(1.0, float(camera_fps or 30.0))
        self.reset()

    def reset(self) -> None:
        self.busy = False
        self._average: Optional[float] = None
        self._streak = 0
        self._skipped = 0
        self._changed = self._clock()  # settle (model warm-up) before deciding

    @property
    def average(self) -> Optional[float]:
        return self._average

    def update(self, frame_seconds: float) -> bool:
        """Record one frame; returns whether live mode is busy now."""
        if self._skipped < self.WARMUP_FRAMES:
            self._skipped += 1
            return self.busy
        frame_seconds = min(frame_seconds, self._budget * self.MAX_SAMPLE)
        if self._average is None:
            self._average = frame_seconds
        else:
            self._average += self.ALPHA * (frame_seconds - self._average)
        if self.busy:
            wants_change = self._average < self._budget * self.EXIT
        else:
            wants_change = self._average > self._budget * self.ENTER
        self._streak = self._streak + 1 if wants_change else 0
        now = self._clock()
        if self._streak >= self.PERSIST_FRAMES and now - self._changed >= self.HOLD_SECONDS:
            self.busy = not self.busy
            self._changed = now
            self._streak = 0
        return self.busy


_DEFAULT: Optional[PriorityBoost] = None


def _default() -> PriorityBoost:
    global _DEFAULT
    if _DEFAULT is None:
        api = None
        if sys.platform == "win32":
            try:
                api = WinApi()
            except (OSError, AttributeError):
                api = None
        _DEFAULT = PriorityBoost(api)
    return _DEFAULT


def enable() -> str:
    """Boost this process (idempotent). Returns a summary for the log."""
    return _default().enable()


def disable() -> str:
    """Restore what enable() changed. Returns "" if the boost wasn't on."""
    return _default().disable()


def is_active() -> bool:
    return _default().is_active()


def hint() -> str:
    """Advice from the last enable() (e.g. about GPU scheduling), or ""."""
    return _default().hint
