"""Prepares the Python environment of an installed Deep-Live-Cam.

The installer (installer/DeepLiveCam.iss) runs this after it has copied the
program files, with the Python it bundles:

    runtime\\python\\python.exe -I -u installer\\setup_runtime.py --app <dir>

Steps, each skipped when already done, so re-running it (every update does)
only downloads what changed:

  1. venv      <app>\\venv, created from the bundled Python
  2. packages  installer/requirements-windows.txt, pinned by constraints.txt;
               wheels only, plus the prebuilt ones in installer/wheels
  3. ffmpeg    ffmpeg.exe + ffprobe.exe in <app>, unless already on PATH
  4. models    face swap, face detection and occlusion mask models

Progress is written to stdout as lines the installer shows:
    @@STEP <text>     @@DETAIL <text>     @@PCT <0-1000>     @@ERROR <text>
All other lines are log output. The full log goes to <app>\\logs\\install.log.
Exit code 0 means the app is ready to run.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from typing import Callable, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))

# Overall progress bar (0-1000) split between the steps.
RANGE_VENV = (0, 20)
RANGE_PACKAGES = (20, 760)
RANGE_FFMPEG = (760, 840)
RANGE_MODELS = (840, 1000)

# Total size of the pinned wheels (constraints.txt); only used to scale the
# progress bar, so it doesn't need to be exact.
EXPECTED_PACKAGE_BYTES = 2_330_000_000
# Free space the packages need on the install drive (download + unpacked).
REQUIRED_FREE_BYTES = 7 * 1024**3
# Modules that must import for the environment to count as installed.
SMOKE_TEST = "import PySide6.QtWidgets, onnxruntime, cv2, insightface, numpy"

FFMPEG_SOURCES = [
    # (zip URL, URL of its SHA-256, name of the zip inside a checksum list or None)
    (
        "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip",
        "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip.sha256",
        None,
    ),
    (
        "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
        "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/checksums.sha256",
        "ffmpeg-master-latest-win64-gpl.zip",
    ),
]

USER_AGENT = "Deep-Live-Cam-installer"
_LOG = None
_emit_lock = threading.Lock()


class SetupFailed(Exception):
    pass


# ─── output ──────────────────────────────────────────────────────────────


def _ascii(text: str) -> str:
    return text.encode("ascii", "replace").decode("ascii")


def log(text: str) -> None:
    with _emit_lock:
        line = _ascii(text.rstrip())
        print(line, flush=True)
        if _LOG is not None:
            _LOG.write(time.strftime("%H:%M:%S ") + line + "\n")
            _LOG.flush()


class Progress:
    """Throttled @@ lines for the installer's progress page."""

    def __init__(self) -> None:
        self._last_pct = -1
        self._last_detail = None
        self._last_time = 0.0

    def step(self, text: str) -> None:
        log("@@STEP " + text)
        self.detail("")

    def detail(self, text: str, force: bool = True) -> None:
        if text == self._last_detail:
            return
        now = time.monotonic()
        if not force and now - self._last_time < 0.25:
            return
        self._last_detail = text
        self._last_time = now
        log("@@DETAIL " + text)

    def pct(self, value: float) -> None:
        value = int(max(0, min(1000, value)))
        if value != self._last_pct:
            self._last_pct = value
            log(f"@@PCT {value}")

    def within(self, span: Tuple[int, int], fraction: float) -> None:
        start, end = span
        self.pct(start + (end - start) * max(0.0, min(1.0, fraction)))


def _mb(size: float) -> str:
    if size >= 1024**3:
        return f"{size / 1024**3:.2f} GB"
    return f"{size / 1024**2:.0f} MB"


# ─── helpers ─────────────────────────────────────────────────────────────


def _python_in(venv: str) -> str:
    return os.path.join(venv, "Scripts", "python.exe")


def _run(args: List[str], **kwargs) -> subprocess.CompletedProcess:
    kwargs.setdefault("creationflags", 0x08000000 if sys.platform == "win32" else 0)  # no window
    return subprocess.run(args, capture_output=True, text=True, **kwargs)


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, target: str, on_bytes: Optional[Callable[[int, int], None]] = None) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response, open(target, "wb") as handle:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = response.read(512 * 1024)
            if not chunk:
                break
            handle.write(chunk)
            done += len(chunk)
            if on_bytes:
                on_bytes(done, total)


def _read_url(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8", "replace")


# ─── 1. virtual environment ──────────────────────────────────────────────


def _venv_ok(venv: str) -> bool:
    python = _python_in(venv)
    if not os.path.isfile(python) or not os.path.isfile(os.path.join(venv, "pyvenv.cfg")):
        return False
    result = _run([python, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"])
    expected = "%d.%d" % sys.version_info[:2]
    return result.returncode == 0 and result.stdout.strip() == expected


def ensure_venv(app: str, progress: Progress) -> str:
    venv = os.path.join(app, "venv")
    progress.step("Preparing Python")
    if _venv_ok(venv):
        log(f"venv ok: {venv}")
    else:
        if os.path.exists(venv):
            log("venv is missing pieces or uses another Python; recreating it")
            shutil.rmtree(venv, ignore_errors=True)
        log(f"creating venv with {sys.executable}")
        result = _run([sys.executable, "-m", "venv", venv])
        if result.returncode != 0 or not _venv_ok(venv):
            log(result.stdout + result.stderr)
            raise SetupFailed("Could not create the Python environment.")
    progress.within(RANGE_VENV, 1.0)
    return venv


# ─── 2. packages ─────────────────────────────────────────────────────────


_DOWNLOADING = re.compile(r"^\s*Downloading (\S+)(?: \(([\d.]+) ([kMG]?B)\))?")
_PROGRESS = re.compile(r"^Progress (\d+) of (\d+)")
_UNITS = {"B": 1, "kB": 1000, "MB": 1000**2, "GB": 1000**3}


def package_name(filename: str) -> str:
    """'nvidia_cudnn_cu12-9.10.2.21-py3-none-win_amd64.whl' -> 'nvidia_cudnn_cu12'"""
    base = filename.rsplit("/", 1)[-1]
    return re.split(r"-\d", base, maxsplit=1)[0]


class PipOutput:
    """Follows `pip install --progress-bar raw` output and works out how many
    bytes have been downloaded so far."""

    def __init__(self) -> None:
        self.completed = 0
        self.current = 0
        self.current_size = 0
        self.current_name = ""
        self.files = 0
        self.installing = False

    @property
    def downloaded(self) -> int:
        return self.completed + self.current

    def feed(self, line: str) -> None:
        match = _DOWNLOADING.match(line)
        if match and not match.group(1).endswith(".metadata"):
            self._finish_current()
            self.current_name = package_name(match.group(1))
            if match.group(2):
                self.current_size = int(float(match.group(2)) * _UNITS.get(match.group(3), 1))
            self.files += 1
            return
        match = _PROGRESS.match(line)
        if match:
            self.current = int(match.group(1))
            if int(match.group(2)):
                self.current_size = int(match.group(2))
            return
        if line.startswith("Installing collected packages"):
            self._finish_current()
            self.installing = True

    def _finish_current(self) -> None:
        self.completed += max(self.current, self.current_size)
        self.current = 0
        self.current_size = 0
        self.current_name = ""


def _packages_fingerprint() -> str:
    digest = hashlib.sha256()
    digest.update(("%d.%d" % sys.version_info[:2]).encode())
    for name in ("requirements-windows.txt", "constraints.txt"):
        with open(os.path.join(HERE, name), "rb") as handle:
            digest.update(handle.read())
    with open(os.path.join(HERE, "..", "requirements.txt"), "rb") as handle:
        digest.update(handle.read())
    wheels = os.path.join(HERE, "wheels")
    if os.path.isdir(wheels):
        for name in sorted(os.listdir(wheels)):
            digest.update(name.encode())
    return digest.hexdigest()


def ensure_packages(app: str, venv: str, progress: Progress, force: bool = False) -> None:
    progress.step("Installing AI libraries")
    python = _python_in(venv)
    marker = os.path.join(venv, ".dlc-packages")
    fingerprint = _packages_fingerprint()
    if not force and os.path.isfile(marker):
        with open(marker, encoding="utf-8") as handle:
            same = handle.read().strip() == fingerprint
        if same:
            progress.detail("Checking installed libraries")
            if _run([python, "-c", SMOKE_TEST]).returncode == 0:
                log("packages are up to date")
                progress.within(RANGE_PACKAGES, 1.0)
                return
            log("packages marker present but the smoke test failed; reinstalling")

    free = shutil.disk_usage(app).free
    if free < REQUIRED_FREE_BYTES:
        raise SetupFailed(
            f"Not enough disk space: {_mb(free)} free on {os.path.splitdrive(app)[0] or app}, "
            f"about {_mb(REQUIRED_FREE_BYTES)} needed."
        )

    # pip unpacks into TEMP; keep that on the install drive, not C:.
    tmp = os.path.join(app, "runtime", "tmp")
    os.makedirs(tmp, exist_ok=True)
    env = dict(os.environ, TEMP=tmp, TMP=tmp, PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONUTF8="1")
    command = [
        python, "-m", "pip", "install",
        "--no-input", "--no-cache-dir", "--progress-bar", "raw",
        "--only-binary", ":all:",
        "--find-links", os.path.join(HERE, "wheels"),
        "-r", os.path.join(HERE, "requirements-windows.txt"),
        "-c", os.path.join(HERE, "constraints.txt"),
    ]
    log("running: " + " ".join(command))
    state = PipOutput()
    tail: List[str] = []
    started = time.monotonic()
    install_started = [0.0]
    stop = threading.Event()

    def heartbeat() -> None:
        # pip prints nothing while it unpacks ~5 GB; keep the page alive.
        while not stop.wait(1.0):
            if state.installing:
                if not install_started[0]:
                    install_started[0] = time.monotonic()
                elapsed = int(time.monotonic() - install_started[0])
                progress.detail(f"Unpacking libraries, this takes a few minutes ({elapsed // 60}:{elapsed % 60:02d})")
                creep = 1 - 0.5 ** (elapsed / 90)  # 0 -> 1, half way after 90 s
                progress.within(RANGE_PACKAGES, 0.92 + 0.07 * creep)

    beat = threading.Thread(target=heartbeat, daemon=True)
    beat.start()
    try:
        proc = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            creationflags=0x08000000 if sys.platform == "win32" else 0,
        )
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.rstrip()
            if not line:
                continue
            state.feed(line)
            if not _PROGRESS.match(line):
                log("pip: " + line)
                tail.append(line)
                del tail[:-40]
            if not state.installing:
                fraction = min(state.downloaded / EXPECTED_PACKAGE_BYTES, 1.0)
                progress.within(RANGE_PACKAGES, 0.92 * fraction)
                if state.current_name:
                    progress.detail(
                        f"Downloading {state.current_name} - {_mb(state.downloaded)} of about "
                        f"{_mb(EXPECTED_PACKAGE_BYTES)}",
                        force=False,
                    )
        code = proc.wait()
    finally:
        stop.set()
        shutil.rmtree(tmp, ignore_errors=True)
    log(f"pip finished with exit code {code} after {int(time.monotonic() - started)} s")
    if code != 0:
        errors = [line for line in tail if line.startswith("ERROR") or "error" in line.lower()]
        raise SetupFailed(
            "Installing the AI libraries failed"
            + (f": {errors[-1]}" if errors else ".")
            + " Check your internet connection and try again."
        )
    progress.detail("Checking installed libraries")
    check = _run([python, "-c", SMOKE_TEST])
    if check.returncode != 0:
        log(check.stdout + check.stderr)
        raise SetupFailed("The AI libraries were installed but don't load. See logs\\install.log.")
    with open(marker, "w", encoding="utf-8") as handle:
        handle.write(fingerprint)
    progress.within(RANGE_PACKAGES, 1.0)


# ─── 3. ffmpeg ───────────────────────────────────────────────────────────


def _expected_sha256(checksum_url: str, zip_name: Optional[str]) -> str:
    text = _read_url(checksum_url)
    for line in text.splitlines():
        parts = line.split()
        if not parts or not re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            continue
        if zip_name is None or (len(parts) > 1 and parts[-1].lstrip("*") == zip_name):
            return parts[0].lower()
    raise SetupFailed("Could not read the ffmpeg checksum.")


def ensure_ffmpeg(app: str, progress: Progress) -> None:
    progress.step("Getting ffmpeg")
    wanted = ("ffmpeg.exe", "ffprobe.exe")
    if all(os.path.isfile(os.path.join(app, name)) for name in wanted):
        log("ffmpeg already in the program folder")
        progress.within(RANGE_FFMPEG, 1.0)
        return
    if all(shutil.which(name) for name in wanted):
        log(f"using ffmpeg from PATH: {shutil.which('ffmpeg.exe')}")
        progress.within(RANGE_FFMPEG, 1.0)
        return

    work = tempfile.mkdtemp(prefix="ffmpeg-", dir=os.path.join(app, "runtime"))
    try:
        last_error = "no source tried"
        for url, checksum_url, zip_name in FFMPEG_SOURCES:
            archive = os.path.join(work, "ffmpeg.zip")
            try:
                log(f"downloading {url}")
                expected = _expected_sha256(checksum_url, zip_name)

                def on_bytes(done: int, total: int) -> None:
                    if total:
                        progress.within(RANGE_FFMPEG, 0.9 * done / total)
                    progress.detail(f"Downloading ffmpeg - {_mb(done)}" + (f" of {_mb(total)}" if total else ""), force=False)

                _download(url, archive, on_bytes)
                if _sha256_file(archive) != expected:
                    raise SetupFailed("ffmpeg download failed its checksum")
                progress.detail("Unpacking ffmpeg")
                with zipfile.ZipFile(archive) as bundle:
                    members = {os.path.basename(n).lower(): n for n in bundle.namelist() if "/bin/" in n}
                    for name in wanted:
                        member = members.get(name)
                        if member is None:
                            raise SetupFailed(f"{name} is missing from the ffmpeg download")
                        partial = os.path.join(app, name + ".part")
                        with bundle.open(member) as source, open(partial, "wb") as target:
                            shutil.copyfileobj(source, target, 1024 * 1024)
                        os.replace(partial, os.path.join(app, name))
                log("ffmpeg installed")
                progress.within(RANGE_FFMPEG, 1.0)
                return
            except (SetupFailed, urllib.error.URLError, OSError, zipfile.BadZipFile) as error:
                last_error = str(getattr(error, "reason", None) or error)
                log(f"ffmpeg source failed: {last_error}")
        raise SetupFailed(f"Could not download ffmpeg ({last_error}).")
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ─── 4. models ───────────────────────────────────────────────────────────


def run_models_in_venv(app: str, venv: str, progress: Progress) -> None:
    """Models are fetched by the app's own downloader, which needs the
    packages from step 2, so this part runs under the venv's Python."""
    progress.step("Downloading AI models")
    command = [_python_in(venv), "-I", "-u", os.path.abspath(__file__), "--app", app, "--models-only"]
    proc = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace", bufsize=1, cwd=app,
        creationflags=0x08000000 if sys.platform == "win32" else 0,
    )
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.rstrip()
        if line:
            with _emit_lock:
                print(line, flush=True)  # already formatted by the child
                if _LOG is not None and not line.startswith(("@@PCT", "@@DETAIL")):
                    _LOG.write(time.strftime("%H:%M:%S ") + line + "\n")
                    _LOG.flush()
    if proc.wait() != 0:
        raise SetupFailed(
            "Downloading the AI models failed. Check your internet connection and try again; "
            "if you cancel, Deep-Live-Cam downloads them on its first start."
        )


def download_models(app: str, progress: Progress) -> None:
    """--models-only: runs under the venv's Python (see run_models_in_venv)."""
    sys.path.insert(0, app)
    from modules import model_downloader as md

    jobs: List[Tuple[str, Optional[str]]] = []
    if not (md.is_present("inswapper_128.onnx") or md.is_present("inswapper_128_fp16.onnx")):
        jobs.append(("inswapper_128_fp16.onnx", None))
    for name in ("xseg_1.onnx", "bisenet_resnet_18.onnx"):
        if not md.is_present(name):
            jobs.append((name, None))
    pack_dir = md.insightface_pack_dir("buffalo_l")
    for member in md.insightface_pack_members("buffalo_l"):
        if not md.is_present(member, pack_dir):
            jobs.append((member, pack_dir))

    total = sum(md.expected_size(name) or 0 for name, _ in jobs) or 1
    done_before = 0
    if not jobs:
        log("all models present")
    for name, dest in jobs:
        label = os.path.basename(name)

        def on_bytes(done: int, size: Optional[int], label: str = label, base: int = done_before) -> None:
            progress.within(RANGE_MODELS, (base + done) / total)
            progress.detail(f"Downloading {label} - {_mb(base + done)} of {_mb(total)}", force=False)

        log(f"downloading model {name}")
        if md.ensure_model(name, quiet=True, dest_dir=dest, progress=on_bytes) is None:
            log(f"@@ERROR Could not download {label}")
            raise SetupFailed(f"Could not download {label}")
        done_before += md.expected_size(name) or 0
    progress.within(RANGE_MODELS, 1.0)


# ─── main ────────────────────────────────────────────────────────────────


def main(argv: Optional[List[str]] = None) -> int:
    global _LOG
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--app", required=True, help="the installed program folder")
    parser.add_argument("--repair", action="store_true", help="reinstall packages even if up to date")
    parser.add_argument("--skip-models", action="store_true")
    parser.add_argument("--models-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    app = os.path.abspath(args.app)
    progress = Progress()

    if args.models_only:
        try:
            download_models(app, progress)
            return 0
        except Exception as error:
            print(_ascii(f"@@ERROR {error}"), flush=True)
            return 1

    os.makedirs(os.path.join(app, "logs"), exist_ok=True)
    _LOG = open(os.path.join(app, "logs", "install.log"), "a", encoding="utf-8")
    _LOG.write(f"\n=== setup_runtime {time.strftime('%Y-%m-%d %H:%M:%S')} python {sys.version.split()[0]} ===\n")
    try:
        venv = ensure_venv(app, progress)
        ensure_packages(app, venv, progress, force=args.repair)
        ensure_ffmpeg(app, progress)
        if not args.skip_models:
            run_models_in_venv(app, venv, progress)
        progress.pct(1000)
        progress.step("Done")
        log("setup finished")
        return 0
    except SetupFailed as error:
        log(f"@@ERROR {error}")
        return 1
    except Exception as error:  # unexpected: keep the traceback in the log
        import traceback

        log(traceback.format_exc())
        log(f"@@ERROR Unexpected error: {error}")
        return 1
    finally:
        _LOG.close()
        _LOG = None


if __name__ == "__main__":
    sys.exit(main())
