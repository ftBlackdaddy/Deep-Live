"""In-app updates from GitHub Releases.

The app asks GitHub for the newest release of GITHUB_REPO. When its version
is higher than modules.metadata.version and it carries the Windows installer
(DeepLiveCam-Setup-<version>.exe), the user is offered the update.
Accepting it downloads the installer, checks its size and SHA-256 against
what GitHub reports, starts it in update mode and quits. The installer
(installer/DeepLiveCam.iss) waits for this process and its launcher to exit,
replaces the program files, brings the Python packages up to date and starts
the new version. Faces, settings and models are kept.

Only an installed copy updates itself (the installer leaves unins000.exe in
the program folder); a source checkout is never touched.

Set DLC_UPDATE_URL to check another releases/latest JSON document instead of
GitHub's (used for testing), or DLC_NO_UPDATE_CHECK=1 to turn checks off.
This module has no Qt dependency; modules/ui_update.py is the UI.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import ssl
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import modules.metadata

GITHUB_REPO = "ftBlackdaddy/Deep-Live"
RELEASES_PAGE = f"https://github.com/{GITHUB_REPO}/releases"
LATEST_API = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
INSTALLER_ASSET = re.compile(r"^DeepLiveCam-Setup-[0-9A-Za-z.\-]+\.exe$", re.IGNORECASE)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNK_SIZE = 256 * 1024

ProgressCallback = Callable[[int, int], None]


class UpdateError(Exception):
    """The check or download failed; the message is shown to the user."""


class UpdateCancelled(UpdateError):
    pass


@dataclass(frozen=True)
class Release:
    version: str
    tag: str
    notes: str
    page_url: str
    asset_name: str
    asset_url: str
    asset_size: int
    sha256: Optional[str]


# ─── versions ────────────────────────────────────────────────────────────


def parse_version(text: str) -> Tuple[int, ...]:
    """'v1.2.3' -> (1, 2, 3). Trailing zeros are dropped so 1.2 == 1.2.0.
    Anything after the numeric part ('-beta', '+build') is ignored."""
    match = re.match(r"\s*[vV]?(\d+(?:\.\d+)*)", text or "")
    if not match:
        return ()
    parts = [int(p) for p in match.group(1).split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def is_newer(candidate: str, current: str) -> bool:
    new = parse_version(candidate)
    return bool(new) and new > parse_version(current)


def current_version() -> str:
    return modules.metadata.version


# ─── environment ─────────────────────────────────────────────────────────


def is_installed_copy(root: str = ROOT) -> bool:
    return os.path.isfile(os.path.join(root, "unins000.exe"))


def updates_supported(root: str = ROOT) -> bool:
    if os.environ.get("DLC_NO_UPDATE_CHECK"):
        return False
    return sys.platform == "win32" and is_installed_copy(root)


def latest_url() -> str:
    return os.environ.get("DLC_UPDATE_URL") or LATEST_API


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _user_agent() -> str:
    return f"Deep-Live-Cam/{current_version()} (updater)"


# ─── checking ────────────────────────────────────────────────────────────


def release_from_json(data: dict) -> Optional[Release]:
    """The Release described by a GitHub releases API object, or None when
    it is a draft/prerelease or has no installer attached."""
    if not isinstance(data, dict) or data.get("draft") or data.get("prerelease"):
        return None
    tag = str(data.get("tag_name") or "")
    version = tag[1:] if tag[:1] in ("v", "V") else tag
    if not parse_version(version):
        return None
    for asset in data.get("assets") or []:
        name = str(asset.get("name") or "")
        url = str(asset.get("browser_download_url") or "")
        if not INSTALLER_ASSET.match(name) or not url.startswith(("https://", "http://")):
            continue
        digest = str(asset.get("digest") or "")
        sha256 = digest.split(":", 1)[1].lower() if digest.lower().startswith("sha256:") else None
        return Release(
            version=version,
            tag=tag,
            notes=str(data.get("body") or "").strip(),
            page_url=str(data.get("html_url") or RELEASES_PAGE),
            asset_name=name,
            asset_url=url,
            asset_size=int(asset.get("size") or 0),
            sha256=sha256,
        )
    return None


def fetch_latest(timeout: float = 10.0) -> Optional[Release]:
    """The newest published release, or None if there is none yet."""
    request = urllib.request.Request(
        latest_url(),
        headers={
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": _user_agent(),
        },
    )
    try:
        with urllib.request.urlopen(request, context=_ssl_context(), timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code == 404:  # the repository has no releases yet
            return None
        raise UpdateError(f"GitHub answered HTTP {error.code}") from error
    except (urllib.error.URLError, OSError, ValueError) as error:
        reason = getattr(error, "reason", None) or error
        raise UpdateError(f"Could not reach GitHub: {reason}") from error
    return release_from_json(data)


def check_for_update(current: Optional[str] = None, timeout: float = 10.0) -> Optional[Release]:
    """The newest release if it is newer than `current` (default: this
    version), else None. Raises UpdateError when GitHub can't be reached."""
    release = fetch_latest(timeout)
    if release is not None and is_newer(release.version, current or current_version()):
        return release
    return None


# ─── downloading ─────────────────────────────────────────────────────────


def download_dir() -> str:
    return os.path.join(tempfile.gettempdir(), "Deep-Live-Cam-update")


def _file_matches(path: str, release: Release) -> bool:
    if not os.path.isfile(path):
        return False
    if release.asset_size and os.path.getsize(path) != release.asset_size:
        return False
    if release.sha256:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
                digest.update(chunk)
        return digest.hexdigest() == release.sha256
    return True


def download_installer(
    release: Release,
    on_progress: Optional[ProgressCallback] = None,
    cancelled: Optional[Callable[[], bool]] = None,
    dest_dir: Optional[str] = None,
) -> str:
    """Download the release's installer and return its path. The size and
    SHA-256 must match what GitHub published, or UpdateError is raised."""
    if not INSTALLER_ASSET.match(release.asset_name):
        raise UpdateError(f"Unexpected installer name: {release.asset_name}")
    folder = dest_dir or download_dir()
    os.makedirs(folder, exist_ok=True)
    target = os.path.join(folder, release.asset_name)
    if _file_matches(target, release):  # downloaded earlier and still intact
        if on_progress:
            on_progress(release.asset_size, release.asset_size)
        return target

    partial = target + ".part"
    request = urllib.request.Request(
        release.asset_url,
        headers={"User-Agent": _user_agent(), "Accept": "application/octet-stream"},
    )
    digest = hashlib.sha256()
    done = 0
    try:
        with urllib.request.urlopen(request, context=_ssl_context(), timeout=30) as response, \
                open(partial, "wb") as handle:
            total = release.asset_size or int(response.headers.get("Content-Length") or 0)
            while True:
                if cancelled is not None and cancelled():
                    raise UpdateCancelled("Update cancelled")
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                handle.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if on_progress:
                    on_progress(done, total)
    except UpdateError:
        _remove(partial)
        raise
    except (urllib.error.URLError, OSError) as error:
        _remove(partial)
        reason = getattr(error, "reason", None) or error
        raise UpdateError(f"Download failed: {reason}") from error

    if release.asset_size and done != release.asset_size:
        _remove(partial)
        raise UpdateError(
            f"Download incomplete ({done} of {release.asset_size} bytes). Please try again."
        )
    if release.sha256 and digest.hexdigest() != release.sha256:
        _remove(partial)
        raise UpdateError("The downloaded installer failed its checksum. Please try again.")
    os.replace(partial, target)
    return target


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


# ─── installing ──────────────────────────────────────────────────────────


def _processes_to_wait_for(root: str = ROOT) -> List[int]:
    """This process plus its parents that run from the program folder: the
    launcher and the venv's python.exe/pythonw.exe redirectors. The installer
    waits for all of them to exit before it replaces any files."""
    pids = [os.getpid()]
    try:
        import psutil

        prefix = os.path.normcase(os.path.abspath(root)) + os.sep
        parent = psutil.Process().parent()
        while parent is not None:
            try:
                exe = os.path.normcase(parent.exe())
            except psutil.Error:
                break
            if not exe.startswith(prefix):
                break
            pids.append(parent.pid)
            parent = parent.parent()
    except Exception:
        pass
    return pids


def installer_command(installer: str, wait_pids: List[int], root: str = ROOT) -> List[str]:
    return [
        installer,
        "/SP-",          # no "This will install..." prompt
        "/SILENT",       # progress window only
        "/NORESTART",
        "/UPDATE",       # our flag: relaunch the app when done
        "/WAITPID=" + ",".join(str(pid) for pid in wait_pids),
        "/DIR=" + os.path.abspath(root),
        "/LOG=" + os.path.join(os.path.dirname(installer), "update-install.log"),
    ]


def _clean_environment() -> Dict[str, str]:
    """Our environment minus what belongs to this Python process, so the
    installer and the Python it runs don't inherit the venv's settings."""
    env = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if upper.startswith(("__PYVENV", "PYTHON", "VIRTUAL_ENV", "DLC_", "QT_")):
            continue
        env[key] = value
    return env


def start_installer(installer: str) -> List[str]:
    """Start the installer detached from this process; the caller must quit
    right after so the installer can replace the program files."""
    command = installer_command(installer, _processes_to_wait_for())
    flags = 0
    if sys.platform == "win32":
        flags = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    subprocess.Popen(
        command,
        cwd=os.path.dirname(installer),
        env=_clean_environment(),
        close_fds=True,
        creationflags=flags,
    )
    return command
