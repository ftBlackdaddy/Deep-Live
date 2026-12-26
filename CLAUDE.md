# Deep-Live-Cam: notes for AI assistants

Real-time face swap for Windows: PySide6 UI, ONNX Runtime (CUDA), insightface.
Version 1.0.0 line, forked from hacksider/Deep-Live-Cam and published at
github.com/ftBlackdaddy/Deep-Live with a Windows installer and in-app updates.

## Read less

- Skip: `venv/ models/ media/ logs/ backup_before_redesign/ installer/build/ dist/
  installer/wheels/ locales/ test-footage/` (translations, private videos) and
  `installer/constraints.txt` (generated).
- `modules/ui.py` (3.4k lines) and `face_swapper.py` (1.9k) are big: use the
  indexes below and Read with offset/limit. Line numbers drift; confirm with
  `grep -n "# ──" modules/ui.py` or `grep -n "^def " <file>`.

## Start-up and live flow

`launcher.pyw` (pythonw, loading card, `logs/latest.log`, crash dialog) → `run.py`
(ffmpeg on PATH) → `modules/core.py` `run()` (args, pre_check, processors) →
`modules/ui.py` `init()` → `MainWindow`.
Live: `WebcamPreviewWindow` → `_CaptureWorker` (camera) → `_ProcessingWorker`
(`_live_picture` → `_swap_frame`) → `_VideoView` + `virtual_camera`. An error costs
one frame, never the session, and never shows the real face.
Going live boosts the process (`process_priority.enable()`: GPU/CPU priority,
no power throttling) when Live > Performance > "Stay fast while gaming" is on;
the switch and stopping live call `disable()`. Measured: the GPU priority class
(even REALTIME) does nothing for CUDA with HAGS off; an uncapped game in front
leaves us ~25% of the GPU. What helps is less GPU work: CUDA graphs, and masks
on alternate frames while `live_gpu_busy`. Hotkeys poll key state as a backup
for games that block RegisterHotKey (`PressTracker`).

## File jobs

`MainWindow._run_job` → `_Task` (own thread) → `core.start()` → `processors/frame/core.py`:
video goes frame by frame in memory (`process_video_in_memory`), or through extracted
PNGs for Map faces and as the fallback. `modules/file_job.py` carries progress and
Cancel: every loop and ffmpeg run calls `check()`, which raises `Cancelled`. A job and
live mode never run at the same time, and what a job reads is locked meanwhile
(`_file_settings`).

## File map

| File | What it is |
| --- | --- |
| `launcher.pyw` | Windowless start: loading card, log capture, crash dialog, single-instance mutex `Local\DeepLiveCamLauncher` |
| `run.py` | Entry point; puts bundled ffmpeg on PATH, calls `core.run()` |
| `modules/core.py` | CLI args, pre-checks, processor loading, image/video jobs, `destroy()` |
| `modules/file_job.py` | The running file job: progress, cancel (no Qt) |
| `modules/globals.py` | Every runtime setting (one variable each); UI and processors read these |
| `modules/metadata.py` | Name and version. The release script sets the version |
| `modules/ui.py` | Main window, live preview, mapper dialogs (index below) |
| `modules/ui_theme.py` | `COLORS` and the Qt stylesheet |
| `modules/ui_widgets.py` | Toggle switches, setting rows, cards, face tiles, hotkey recorder, icons |
| `modules/ui_update.py` | Update pill and dialog (Qt) |
| `modules/updater.py` | Update check, verified download, starts installer (no Qt) |
| `modules/face_hotkeys.py` | Face library (`face_library.json`) and global hotkeys |
| `modules/face_analyser.py` | insightface detection: `get_one_face`, `get_many_faces`, face mapping; `follow_face` tracks a face between detections for "Smooth motion" |
| `modules/model_downloader.py` | Model URLs/sizes (`MODEL_URLS`, `MODEL_SIZES`), `ensure_model`, buffalo_l pack |
| `modules/no_swap_fallback.py` | What live output shows when no face is swapped |
| `modules/virtual_camera.py` | OBS Virtual Camera output (BGR→NV12, color ranges) |
| `modules/video_capture.py` | Camera capture (DirectShow/MSMF on Windows) |
| `modules/process_priority.py` | Live-mode boost so games don't slow it down: GPU scheduling priority (D3DKMT), CPU above normal, power throttling off; restores on disable. `LoadMonitor` sets `live_gpu_busy` when frames lag the camera (no Qt) |
| `modules/cuda_graph.py` | Swap, detector, XSeg and BiSeNet replay as ONNX Runtime CUDA graphs (less time lost to a game holding the GPU). `GPU_LOCK`: recordings run alone, or they and other CUDA work fail. ORT keeps graphs per thread, so each `GraphSession` records and replays on its own thread; replaying from other threads re-recorded mid-stream and flickered the real face through (1.0.3) |
| `modules/utilities.py` | ffmpeg (extract frames, encode, restore audio), temp folders, file type checks |
| `modules/gpu_processing.py` | CUDA-accelerated OpenCV helpers with CPU fallback |
| `modules/onnx_optimize.py` | CoreML graph passes (Apple Silicon only) |
| `modules/platform_info.py` | Platform/accelerator flags, start-up banner |
| `modules/predicter.py` | NSFW check (opennsfw2) |
| `modules/capturer.py`, `cluster_analysis.py` | Video frame grab; face clustering for mapping |
| `modules/gettext.py`, `locales/` | UI translations |
| `modules/paths.py`, `typing.py`, `__init__.py` | Path constants, type aliases, unicode-safe `cv2.imread` |
| `modules/processors/frame/core.py` | Loads frame processors, runs them over frames (threads) |
| `modules/processors/frame/face_swapper.py` | inswapper swap, paste-back, masks (index below) |
| `modules/processors/frame/face_occluder.py` | Occlusion masks (xseg_1 + bisenet): hands, mics, real mouth |
| `modules/processors/frame/inswapper_fp16.py` | Repairs `inswapper_128_fp16.onnx` once into `inswapper_128_fp16_rt.onnx`: 4 of its instance-norm means ran in fp16 and overflowed on CUDA → NaN → black face (some source images always, others on smiles). Same speed, matches fp32. A NaN swap is never pasted: `face_swapper.bad_swaps` makes the live worker show the no-swap fallback |
| `modules/processors/frame/face_enhancer*.py`, `_onnx_enhancer.py` | GFPGAN / GPEN-256 / GPEN-512 enhancers (ONNX) |
| `installer/DeepLiveCam.iss` | Inno Setup script: files, shortcuts, update mode, uninstall. Never change `AppId` |
| `installer/setup_runtime.py` | Runs at install: venv, pip (progress protocol `@@STEP/@@DETAIL/@@PCT/@@ERROR`), ffmpeg, models. ASCII output only |
| `installer/build.ps1` | Downloads pinned Python, compiles the installer |
| `installer/requirements-windows.txt` | `requirements.txt` + onnxruntime-gpu |
| `installer/make_artwork.py`, `installer/assets/` | Wizard images |
| `tools/release.ps1` | Publishes a release (see RELEASING.md) |
| `tools/benchmark_pipeline.py` | Webcam pipeline timing, no UI |
| `tools/check_footage.py`, `test-footage/` | The owner's recordings (private, gitignored) through the real live worker, live vs plain sessions: fails on black faces, model NaN, or live differing from plain. Run before releasing pipeline changes |
| `tests/` | unittest suites, one file per area |

## modules/ui.py index (approximate lines)

- 138 constants · 285 `_SAVED_SWITCHES`, `save_switch_states`/`load_switch_states` · 359 status bridge ·
  440 `_Task` (work off the UI thread) · 478 `_TargetPicture`
- 651 `MainWindow`: 713 `_build_header` (update pill, live pill) · 814 faces panel ·
  911 `_build_settings_panel` → 1010 `_build_live_page`, 1140 `_build_enhance_page`,
  1254 `_build_file_page`, 1320 `_build_hotkeys_page` · 1411 active face · 1480 face
  library actions · 1578 hotkeys · 1666 live state · 1690 docked live preview ·
  1763 settings handlers (`_on_*`) · 1982 file jobs · 2079 going live · 2136 `closeEvent`
- 2208 `PreviewWindow` (image/video scrub) · 2322 `_CaptureWorker` · 2352 `_EnhancerLoader`
  · 2411 `_ProcessingWorker` · 2715 `_VideoView` · 2793 `WebcamPreviewWindow`
- 3103 `MapperDialog` · 3182 `LiveMapperDialog` · 3341 `init()` · 3390 `_apply_theme`

## face_swapper.py index (approximate lines)

205 `pre_check` · 260 `get_face_swapper` · 433 `_swap_aligned_face` (runs the model) ·
521 forehead mask · 559 `_fast_paste_back` · 661 `swap_face` · 702 `_paste_swapped_face` ·
791 `AsyncLiveSwapper` ("Smooth motion") · 904 `get_faces_optimized` ·
940 `apply_post_processing` · 1029 `process_frame` · 1069 `process_frame_v2` (mapped
faces) · 1203 `process_frames` · 1320 `process_image` · 1390 `process_video` ·
1412 `create_lower_mouth_mask` · 1603 `apply_mouth_area` · 1705 `create_face_mask` ·
1801 `apply_color_transfer`

`bad_swaps` counts every swap that failed; the live worker compares it before and
after a frame to decide whether the fallback has to be shown. Count new kinds of
failure with `_note_failed_swap`.

## Where common edits go

- **New setting:** variable in `globals.py` → row in the matching `_build_*_page`
  (`self._switch(...)`) → an on/off setting: add it to `_SAVED_SWITCHES`; others:
  save/load in `save_switch_states`/`load_switch_states`, and check what was read →
  read it in the processor. If file jobs read it, its card or page belongs in
  `_file_settings`.
- **Look and feel:** colors and QSS in `ui_theme.py`; widgets in `ui_widgets.py`.
- **Swap quality, blending, mouth mask:** `face_swapper.py`. Occlusion: `face_occluder.py`.
- **New model:** add URL and size in `model_downloader.py`. To ship it with the
  installer, also add it to `download_models()` in `installer/setup_runtime.py`.
- **Dependencies:** `requirements.txt`; the next release re-pins `installer/constraints.txt`.
  Source-only packages need a wheel in `installer/wheels/`.
- **Installer files/shortcuts/uninstall:** `DeepLiveCam.iss`. Install-time steps: `setup_runtime.py`.

## Commands (PowerShell, repo root)

```powershell
venv\Scripts\python run.py                      # dev app with console output
$env:QT_QPA_PLATFORM='offscreen'; venv\Scripts\python -m unittest discover -s tests
venv\Scripts\python -m compileall -q run.py launcher.pyw modules installer tools
venv\Scripts\python tools\check_footage.py      # swap on real footage (~10 min), every line OK
.\installer\build.ps1 -Version 1.0.0 -BuildDir D:\DeepLiveCam-build -OutDir D:\DeepLiveCam-build\dist
```

- Tests pass when the last line is `OK`. `test_launcher` can crash Python at exit
  after passing; ignore the exit code. `tests/` has no `__init__.py`: use `-s tests` only.
- Run the test files side by side, a few at a time (`-p test_window.py`), and nothing
  else on the GPU beside `check_footage.py`: each run takes about 6 GB.
- Scripts that build `MainWindow` or call `save_switch_states` must first point
  `ui.SETTINGS_FILE` at a temporary file. Otherwise they overwrite the owner's settings.
- GPU scripts outside the app: `import run` first (it registers the NVIDIA DLLs).
- Lint: ruff, rules in `pyproject.toml` (CI: `.github/workflows/ruff.yml`).
- Release: `/release 1.0.1` in Claude Code, or `tools\release.ps1` (RELEASING.md).

## Rules

- UI stays Qt/PySide6. No Electron or web views: the owner wants low memory use.
- Chin/jaw stays stock: no `jaw_room`, no chin warp.
- Don't edit `version` in `metadata.py` by hand; `tools/release.ps1` sets it to match tag `v<version>`.
- Build output goes to `D:\DeepLiveCam-build`; C: has little free space.
- Never commit `face_library.json`, `switch_states.json`, logs, models or `*.bat` (all gitignored).
