"""Check the face swap on real webcam footage before a release.

Runs every frame of each recording in test-footage/ through the app's real
live worker (_ProcessingWorker, with the saved live settings and the masks),
one frame at a time, once per face image in test-footage/. Each pair runs
twice, in separate processes: as live mode runs it (CUDA graphs) and on plain
ONNX Runtime sessions. Three kinds of bad frame are reported:

- model NaN: the swap model returned NaN (inswapper_128_fp16.onnx before the
  repair in modules/processors/frame/inswapper_fp16.py). Live mode now shows
  the no-swap fallback for such a frame, but the model is still broken;
- black face: a black face was pasted (what that NaN looked like before);
- differs: the live run doesn't match the plain run, e.g. parts of the real
  face showing through (the 1.0.3 CUDA graph flicker). They should match to
  within a few levels on every frame.

"Fallback shown" counts frames where the no-swap fallback was on screen (no
face found, or a failed swap); it is information, not a failure.

Exit code 1 if any bad frame was found. The footage is private and
gitignored (see test-footage/README.txt).

Usage, from the repo root (about 6 minutes for two recordings and one face):
  venv\\Scripts\\python tools\\check_footage.py [--footage DIR] [--faces IMG ...]
"""
import argparse
import glob
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VIDEO_EXT = (".mp4", ".mkv", ".mov", ".avi")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp")
BLACK_PIXELS = 2000   # newly black pixels in a 1080p frame that make a black face
SCALE = 4             # outputs are compared at 1/4 size
DIFF_LEVEL = 8        # a pixel differs if off by more than this (0-255) ...
DIFF_PIXELS = 150     # ... and a frame differs if this many pixels do


def _inputs(folder, faces):
    files = sorted(glob.glob(os.path.join(folder, "*")))
    # "<name>.<anything>-output.mp4" files are earlier outputs kept for reference
    videos = [f for f in files if f.lower().endswith(VIDEO_EXT) and "-output." not in os.path.basename(f)]
    faces = faces or [f for f in files if f.lower().endswith(IMAGE_EXT)]
    return videos, faces


def _child(mode, video, face, out_path):
    """One run through the live worker; saves the outputs at 1/SCALE size and
    a JSON report next to them."""
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if sys.platform == "win32":
        nvidia = os.path.join(sys.prefix, "Lib", "site-packages", "nvidia")
        if os.path.isdir(nvidia):
            for pkg in os.listdir(nvidia):
                bin_dir = os.path.join(nvidia, pkg, "bin")
                if os.path.isdir(bin_dir):
                    os.environ["PATH"] = bin_dir + os.pathsep + os.environ["PATH"]
                    os.add_dll_directory(bin_dir)
    import cv2
    import numpy as np
    import modules.globals as G

    G.execution_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    G.frame_processors = ["face_swapper"]
    if mode == "plain":
        from modules import cuda_graph
        cuda_graph.create = lambda *a, **k: None

    from PySide6.QtWidgets import QApplication

    app = QApplication([])
    from modules import ui
    from modules.processors.frame import face_occluder

    ui.load_switch_states()
    G.virtual_camera = False      # never send test frames to OBS
    G.live_passthrough = False
    G.map_faces = False
    G.priority_boost = False      # lockstep: no "game is busy" mode
    G.source_path = face
    face_occluder.prewarm()

    from modules.processors.frame import face_swapper

    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // SCALE, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) // SCALE
    outputs = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8, shape=(n, h, w, 3))
    capture_q, processed_q, stop = queue.Queue(maxsize=2), queue.Queue(maxsize=2), threading.Event()
    worker = ui._ProcessingWorker(capture_q, processed_q, stop, 30.0)
    worker.start()
    black, nan, held = [], [], []
    previous = None
    bad_swaps = face_swapper.bad_swaps
    done = 0
    started = time.perf_counter()
    try:
        for i in range(n):
            ok, frame = cap.read()
            if not ok:
                break
            capture_q.put(frame)
            while True:
                try:
                    out = processed_q.get(timeout=0.05)
                    break
                except queue.Empty:
                    if worker.isFinished():
                        raise RuntimeError(f"live mode ended at frame {i}")
                    app.processEvents()
            # Lockstep: a swap the model returned NaN for belongs to this frame.
            if face_swapper.bad_swaps != bad_swaps:
                nan.append(i)
                bad_swaps = face_swapper.bad_swaps
            if out.max() == 0 or (previous is not None and np.array_equal(out, previous)):
                # The no-swap fallback: a black frame before the first swap,
                # or the last swapped frame held. It doesn't line up with
                # this camera frame, so the black-face test doesn't apply.
                held.append(i)
            elif int(((out.max(axis=2) < 20) & (frame.max(axis=2) > 40)).sum()) > BLACK_PIXELS:
                black.append(i)
            previous = out
            outputs[i] = cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)
            done += 1
    finally:
        stop.set()
        worker.wait(5000)
    outputs.flush()
    report = {"frames": done, "fps": done / (time.perf_counter() - started),
              "black": black, "nan": nan, "held": held}
    with open(out_path + ".json", "w", encoding="utf-8") as f:
        json.dump(report, f)


def _run(mode, video, face, out_path):
    result = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--child", mode, video, face, out_path],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if result.returncode != 0 or not os.path.isfile(out_path + ".json"):
        tail = "\n".join((result.stdout + result.stderr).strip().splitlines()[-15:])
        raise RuntimeError(f"{mode} run failed:\n{tail}")
    with open(out_path + ".json", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--footage", default=os.path.join(ROOT, "test-footage"))
    parser.add_argument("--faces", nargs="*", help="face images (default: the images in the footage folder)")
    parser.add_argument("--child", nargs=4, metavar=("MODE", "VIDEO", "FACE", "OUT"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        _child(*args.child)
        return 0

    import numpy as np

    videos, faces = _inputs(args.footage, args.faces)
    if not videos or not faces:
        print(f"No recordings or face images in {args.footage}")
        return 2
    temp = tempfile.mkdtemp(prefix="dlc-footage-")
    failed = False
    try:
        for video in videos:
            for face in faces:
                live_path, plain_path = os.path.join(temp, "live.npy"), os.path.join(temp, "plain.npy")
                live = _run("live", video, face, live_path)
                plain = _run("plain", video, face, plain_path)
                a, b = np.load(live_path, mmap_mode="r"), np.load(plain_path, mmap_mode="r")
                differs = []
                for i in range(min(live["frames"], plain["frames"])):
                    diff = np.abs(a[i].astype(np.int16) - b[i].astype(np.int16)).max(axis=2)
                    if int((diff > DIFF_LEVEL).sum()) > DIFF_PIXELS:
                        differs.append(i)
                del a, b
                black = sorted(set(live["black"]) | set(plain["black"]))
                nan = sorted(set(live["nan"]) | set(plain["nan"]))
                bad = bool(black or nan or differs)
                failed |= bad
                print(f"{'FAIL' if bad else 'OK':4s} {os.path.basename(video)} + {os.path.basename(face)}: "
                      f"{live['frames']} frames, black face {len(black)} {black[:8]}, "
                      f"model NaN {len(nan)} {nan[:8]}, "
                      f"live differs from plain {len(differs)} {differs[:8]}; "
                      f"fallback shown {len(live['held'])} ({live['fps']:.1f} fps lockstep)", flush=True)
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
