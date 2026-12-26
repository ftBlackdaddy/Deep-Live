"""The image or video job that is running, so the window can show how far it
is and cancel it. No Qt in here.

One job runs at a time (modules/core.py start(), or finding the faces of a
video for the mapper). Whoever starts it calls ``begin``. The slow parts, each
frame and each ffmpeg run, call ``check`` so Cancel works within a moment, and
``report`` to say how far they are. From the command line nothing listens and
nothing cancels.
"""

from __future__ import annotations

import threading
from typing import Callable, Optional


class Cancelled(Exception):
    """The user cancelled the job."""


_cancel = threading.Event()
_on_progress: Optional[Callable[[int, int], None]] = None


def begin(on_progress: Optional[Callable[[int, int], None]] = None) -> None:
    """Get ready for a new job. ``on_progress(done, total)`` is called on the
    job's thread; total is 0 when it isn't known."""
    global _on_progress
    _cancel.clear()
    _on_progress = on_progress


def end() -> None:
    global _on_progress
    _on_progress = None


def cancel() -> None:
    _cancel.set()


def cancelled() -> bool:
    return _cancel.is_set()


def check() -> None:
    """Raise Cancelled if the user cancelled the job."""
    if _cancel.is_set():
        raise Cancelled()


def report(done: int, total: int) -> None:
    listener = _on_progress
    if listener is not None:
        listener(done, total)
