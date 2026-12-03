import http.client
import os
import ssl
import threading
import time
import urllib.error
import urllib.request
from typing import Callable, Dict, List, Optional

import certifi
from tqdm import tqdm

from modules.paths import MODELS_DIR

HF_REPO_ID = "hacksider/deep-live-cam"
HF_RESOLVE_BASE = f"https://huggingface.co/{HF_REPO_ID}/resolve/main/"

# Models that are not in the Hugging Face repo above, with their own URL.
_FACEFUSION_ASSETS = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.1.0/"
MODEL_URLS: Dict[str, str] = {
    "xseg_1.onnx": _FACEFUSION_ASSETS + "xseg_1.onnx",
    "bisenet_resnet_18.onnx": _FACEFUSION_ASSETS + "bisenet_resnet_18.onnx",
}

MODEL_SIZES: Dict[str, int] = {
    "inswapper_128.onnx": 554253681,
    "inswapper_128_fp16.onnx": 277680638,
    "gfpgan-1024.onnx": 365875079,
    "GPEN-BFR-256.onnx": 75715262,
    "GPEN-BFR-512.onnx": 284244491,
    "xseg_1.onnx": 70324286,
    "bisenet_resnet_18.onnx": 53205356,
    "buffalo_l/buffalo_l/1k3d68.onnx": 143607619,
    "buffalo_l/buffalo_l/2d106det.onnx": 5030888,
    "buffalo_l/buffalo_l/det_10g.onnx": 16923827,
    "buffalo_l/buffalo_l/genderage.onnx": 1322532,
    "buffalo_l/buffalo_l/w600k_r50.onnx": 174383860,
}

# progress(bytes_done, bytes_total_or_None) for the file being downloaded.
ProgressCallback = Callable[[int, Optional[int]], None]

_LOCKS: Dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()

CHUNK_SIZE = 1024 * 256

# Each retry resumes the partial file, so a flaky connection still finishes.
DOWNLOAD_ATTEMPTS = 6
RETRY_WAITS = (2, 5, 10, 20, 30)  # seconds before attempts 2, 3, ...


def _ssl_context() -> ssl.SSLContext:
    """TLS context for model downloads.

    Always verifies certificates against the certifi CA bundle, on every
    platform. Previously macOS used an unverified context, which let a
    network-position attacker substitute model files in transit (#1890).
    """
    return ssl.create_default_context(cafile=certifi.where())


def _lock_for(key: str) -> threading.Lock:
    with _LOCKS_GUARD:
        if key not in _LOCKS:
            _LOCKS[key] = threading.Lock()
        return _LOCKS[key]


def resolve_url(name: str) -> str:
    name = name.replace(os.sep, "/")
    return MODEL_URLS.get(name) or HF_RESOLVE_BASE + name


def local_path(name: str, dest_dir: Optional[str] = None) -> str:
    if dest_dir is not None:
        return os.path.join(dest_dir, os.path.basename(name))
    return os.path.join(MODELS_DIR, *name.replace("/", os.sep).split(os.sep))


def expected_size(name: str) -> Optional[int]:
    return MODEL_SIZES.get(name.replace(os.sep, "/"))


def is_present(name: str, dest_dir: Optional[str] = None) -> bool:
    path = local_path(name, dest_dir)
    return os.path.isfile(path) and os.path.getsize(path) > 0


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _finalise(name: str, partial: str, target: str) -> bool:
    try:
        os.replace(partial, target)
    except OSError as error:
        print(f"[DLC.MODELS] Could not finalise {name}: {error}")
        return False
    return True


def _download(
    name: str,
    url: str,
    target: str,
    size: Optional[int],
    progress: Optional[ProgressCallback] = None,
) -> bool:
    """One download attempt. A cut-off download stays in ``<target>.part`` and
    the next attempt resumes it, so ``ensure_model`` can simply retry."""
    os.makedirs(os.path.dirname(target) or MODELS_DIR, exist_ok=True)
    partial = target + ".part"
    resume_from = os.path.getsize(partial) if os.path.isfile(partial) else 0
    if size is not None and resume_from > size:
        _remove(partial)
        resume_from = 0
    if size is not None and resume_from == size:
        return _finalise(name, partial, target)

    headers = {"User-Agent": "Deep-Live-Cam"}
    if resume_from:
        headers["Range"] = f"bytes={resume_from}-"

    try:
        request = urllib.request.Request(url, headers=headers)
        response = urllib.request.urlopen(request, context=_ssl_context(), timeout=60)
    except urllib.error.HTTPError as error:
        if resume_from and error.code in (416, 501):
            _remove(partial)
            return _download(name, url, target, size, progress)
        print(f"[DLC.MODELS] Failed to download {name}: HTTP {error.code}")
        return False
    except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
        print(f"[DLC.MODELS] Failed to download {name}: {error}")
        return False

    with response:
        if resume_from and getattr(response, "status", 200) != 206:
            resume_from = 0
        remaining = int(response.headers.get("Content-Length", 0) or 0)
        total = size or (resume_from + remaining) or None
        mode = "ab" if resume_from else "wb"
        try:
            with open(partial, mode) as handle:
                with tqdm(
                    total=total,
                    initial=resume_from,
                    desc=f"Downloading {os.path.basename(name)}",
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    disable=progress is not None,  # the caller shows progress
                ) as bar:
                    done = resume_from
                    while True:
                        buffer = response.read(CHUNK_SIZE)
                        if not buffer:
                            break
                        handle.write(buffer)
                        bar.update(len(buffer))
                        done += len(buffer)
                        if progress is not None:
                            progress(done, total)
        except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
            print(f"[DLC.MODELS] Download of {name} interrupted: {error}")
            return False

    # A dropped connection ends the read loop without an error (http.client
    # just returns b""), so a short file means "interrupted": keep it to resume.
    downloaded = os.path.getsize(partial)
    if size is not None and downloaded < size:
        print(f"[DLC.MODELS] Download of {name} stopped at {downloaded} of {size} bytes.")
        return False
    if size is not None and downloaded > size:
        print(f"[DLC.MODELS] {name} is {downloaded} bytes, expected {size}. Discarding.")
        _remove(partial)
        return False
    return _finalise(name, partial, target)


def ensure_model(
    name: str,
    quiet: bool = False,
    dest_dir: Optional[str] = None,
    progress: Optional[ProgressCallback] = None,
) -> Optional[str]:
    name = name.replace(os.sep, "/")
    target = local_path(name, dest_dir)

    with _lock_for(target):
        if is_present(name, dest_dir):
            return target
        if not quiet:
            print(f"[DLC.MODELS] {name} not found in models folder, downloading...")
        for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
            if _download(name, resolve_url(name), target, expected_size(name), progress):
                return target
            if attempt < DOWNLOAD_ATTEMPTS:
                wait = RETRY_WAITS[min(attempt, len(RETRY_WAITS)) - 1]
                print(f"[DLC.MODELS] Retrying {name} in {wait}s (attempt {attempt + 1} of {DOWNLOAD_ATTEMPTS})")
                time.sleep(wait)
    return None


def ensure_any(names: List[str]) -> Optional[str]:
    for name in names:
        if is_present(name):
            return local_path(name)
    for name in names:
        path = ensure_model(name)
        if path is not None:
            return path
    return None


def insightface_pack_dir(name: str = "buffalo_l") -> str:
    return os.path.join(os.path.expanduser("~"), ".insightface", "models", name)


def insightface_pack_members(name: str = "buffalo_l") -> List[str]:
    return [n for n in MODEL_SIZES if n.startswith(f"{name}/")]


def ensure_insightface_pack(
    name: str = "buffalo_l", progress: Optional[ProgressCallback] = None
) -> bool:
    members = insightface_pack_members(name)
    if not members:
        return False

    dest_dir = insightface_pack_dir(name)
    if all(is_present(member, dest_dir) for member in members):
        return True

    print(f"[DLC.MODELS] insightface pack '{name}' is missing, downloading...")
    ok = True
    for member in members:
        if ensure_model(member, quiet=True, dest_dir=dest_dir, progress=progress) is None:
            ok = False
    if not ok:
        print(f"[DLC.MODELS] Could not pre-fill '{name}'; insightface will retry.")
    return ok
