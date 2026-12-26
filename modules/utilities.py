import glob
import json
import mimetypes
import os
import shutil
import subprocess
import tempfile
import urllib
from pathlib import Path
from typing import Any, List, Optional
from tqdm import tqdm

import modules.globals
from modules import file_job
from modules.model_downloader import _ssl_context

TEMP_FILE = "temp.mp4"
TEMP_DIRECTORY = "temp"
DEFAULT_FPS = 30.0

# H.264 and H.265 (4:2:0) need an even width and height: drop the odd row or
# column, or encoding a 641x361 clip fails outright.
EVEN_SIZE_FILTER = "crop=trunc(iw/2)*2:trunc(ih/2)*2"


def log_tail(log, limit: int = 1500) -> str:
    """The end of an ffmpeg log file. A damaged video can fill megabytes."""
    size = log.seek(0, os.SEEK_END)
    log.seek(max(0, size - limit))
    return log.read().decode(errors="ignore").strip()


def run_ffmpeg(args: List[str]) -> bool:
    """Run ffmpeg to the end. Raises file_job.Cancelled if the user cancels."""
    commands = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-hwaccel", "auto",  # Auto-detect hardware acceleration
        "-threads", str(modules.globals.execution_threads or 0),  # 0 = auto-detect optimal thread count
        "-loglevel", modules.globals.log_level,
    ]
    commands.extend(args)
    with tempfile.TemporaryFile() as log:
        try:
            process = subprocess.Popen(
                commands, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        except OSError as error:
            print(f"ffmpeg execution failed: {error}")
            return False
        try:
            while True:
                try:
                    code = process.wait(timeout=0.2)
                    break
                except subprocess.TimeoutExpired:
                    file_job.check()
        except BaseException:
            process.kill()
            process.wait()
            raise
        if code == 0:
            return True
        output = log_tail(log)
        if output:
            print(output)
    return False


def resample_filter(fps: float) -> str:
    """Exactly ``fps`` frames per second of video time, by repeating or
    dropping frames, so the result plays at the original speed whatever the
    source's rate. It starts at time 0, so sound stays in sync when a file's
    video starts later than its sound."""
    return f"fps=fps={fps}:start_time=0"


def _parse_rate(text: str) -> Optional[float]:
    try:
        numerator, denominator = map(int, text.split("/"))
        return numerator / denominator or None
    except (ValueError, ZeroDivisionError):
        return None


def detect_fps(target_path: str) -> float:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=r_frame_rate,avg_frame_rate",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        target_path,
    ]
    try:
        lines = subprocess.check_output(command, encoding="utf-8").split()
    except (subprocess.CalledProcessError, OSError, UnicodeDecodeError):
        return DEFAULT_FPS
    nominal, average = ([_parse_rate(line) for line in lines[:2]] + [None, None])[:2]
    # The nominal rate is the finest one that fits every time stamp. For
    # variable-rate files (some screen recordings) that can be 1000 fps.
    if nominal and average and nominal > 120 and nominal > average * 1.5:
        nominal = average
    return nominal or average or DEFAULT_FPS


def output_fps(target_path: str) -> float:
    """Frame rate of the finished video: the source's own, or at most 30 with
    "Keep original FPS" off (less to process)."""
    fps = detect_fps(target_path)
    return fps if modules.globals.keep_fps else min(fps, DEFAULT_FPS)


def _frame_files(target_path: str) -> str:
    """ffmpeg's name for a video's 0001.png, 0002.png, ... A % in the folder's
    own name would count as part of the number: ffmpeg then wrote one frame
    and stopped."""
    return os.path.join(get_temp_directory_path(target_path).replace("%", "%%"), "%04d.png")


def extract_frames(target_path: str, fps: float) -> bool:
    """Write the video's frames as 0001.png, 0002.png, ... at ``fps``. Encode
    them at the same rate, or the video plays too fast or too slow. Returns
    False if some may be missing, for example because the disk is full."""
    # Frames kept from an earlier run would end up behind this run's.
    for old in get_temp_frame_paths(target_path):
        os.remove(old)

    # The fps filter makes the rate constant, so ffmpeg neither repeats nor
    # drops frames of its own accord and needs no -vsync (removed in ffmpeg 9).
    return run_ffmpeg(
        [
            "-i", target_path,
            "-vf", f"{resample_filter(fps)},format=rgb24",
            "-y",
            _frame_files(target_path),
        ]
    )


def create_video(target_path: str, fps: float = 30.0) -> bool:
    """Create video with hardware-accelerated encoding and optimized settings."""
    temp_output_path = get_temp_output_path(target_path)

    # Determine optimal encoder based on available hardware
    encoder = modules.globals.video_encoder
    encoder_options = []
    
    # GPU-accelerated encoding options
    if 'CUDAExecutionProvider' in modules.globals.execution_providers:
        # NVIDIA GPU encoding
        if encoder == 'libx264':
            encoder = 'h264_nvenc'
            encoder_options = [
                "-preset", "p7",  # Highest quality preset for NVENC
                "-tune", "hq",  # High quality tuning
                "-rc", "vbr",  # Variable bitrate
                "-cq", str(modules.globals.video_quality),  # Quality level
                "-b:v", "0",  # Let CQ control bitrate
                "-multipass", "fullres",  # Two-pass encoding for better quality
            ]
        elif encoder == 'libx265':
            encoder = 'hevc_nvenc'
            encoder_options = [
                "-preset", "p7",
                "-tune", "hq",
                "-rc", "vbr",
                "-cq", str(modules.globals.video_quality),
                "-b:v", "0",
            ]
    elif 'DmlExecutionProvider' in modules.globals.execution_providers:
        # AMD/Intel GPU encoding (DirectML on Windows)
        if encoder == 'libx264':
            # Try AMD AMF encoder
            encoder = 'h264_amf'
            encoder_options = [
                "-quality", "quality",  # Quality mode
                "-rc", "vbr_latency",
                "-qp_i", str(modules.globals.video_quality),
                "-qp_p", str(modules.globals.video_quality),
            ]
        elif encoder == 'libx265':
            encoder = 'hevc_amf'
            encoder_options = [
                "-quality", "quality",
                "-rc", "vbr_latency",
                "-qp_i", str(modules.globals.video_quality),
                "-qp_p", str(modules.globals.video_quality),
            ]
    else:
        # CPU encoding with optimized settings
        if encoder == 'libx264':
            encoder_options = [
                "-preset", "medium",  # Balance speed/quality
                "-crf", str(modules.globals.video_quality),
                "-tune", "film",  # Optimize for film content
            ]
        elif encoder == 'libx265':
            encoder_options = [
                "-preset", "medium",
                "-crf", str(modules.globals.video_quality),
                "-x265-params", "log-level=error",
            ]
        elif encoder == 'libvpx-vp9':
            encoder_options = [
                "-crf", str(modules.globals.video_quality),
                "-b:v", "0",  # Constant quality mode
                "-cpu-used", "2",  # Speed vs quality (0-5, lower=slower/better)
            ]
    
    # Build ffmpeg command
    ffmpeg_args = [
        "-r", str(fps),
        "-i", _frame_files(target_path),
        "-c:v", encoder,
    ]
    
    # Add encoder-specific options
    ffmpeg_args.extend(encoder_options)
    
    # Add common options
    ffmpeg_args.extend([
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",  # Enable fast start for web playback
        "-vf", f"{EVEN_SIZE_FILTER},colorspace=bt709:iall=bt601-6-625:fast=1",
        "-y",
        temp_output_path,
    ])
    
    # Try with hardware encoder first, fallback to software if it fails
    success = run_ffmpeg(ffmpeg_args)
    
    if not success and encoder in ['h264_nvenc', 'hevc_nvenc', 'h264_amf', 'hevc_amf']:
        # Fallback to software encoding
        print(f"Hardware encoding with {encoder} failed, falling back to software encoding...")
        fallback_encoder = 'libx264' if 'h264' in encoder else 'libx265'
        ffmpeg_args_fallback = [
            "-r", str(fps),
            "-i", _frame_files(target_path),
            "-c:v", fallback_encoder,
            "-preset", "medium",
            "-crf", str(modules.globals.video_quality),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-vf", f"{EVEN_SIZE_FILTER},colorspace=bt709:iall=bt601-6-625:fast=1",
            "-y",
            temp_output_path,
        ]
        success = run_ffmpeg(ffmpeg_args_fallback)
    return success and os.path.isfile(temp_output_path)


def restore_audio(target_path: str, output_path: str) -> bool:
    """Write the finished video with the source's sound (if it has any).
    Returns False if only the picture could be saved."""
    temp_output_path = get_temp_output_path(target_path)
    done = run_ffmpeg(
        [
            "-i",
            temp_output_path,
            "-i",
            target_path,
            "-c:v",
            "copy",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",  # "?": a video without sound is fine
            "-y",
            output_path,
        ]
    )
    if not done:
        move_temp(target_path, output_path)
    return done


def get_temp_frame_paths(target_path: str) -> List[str]:
    temp_directory_path = get_temp_directory_path(target_path)
    paths = glob.glob((os.path.join(glob.escape(temp_directory_path), "*.png")))
    # Video order: past 9999 frames the names get longer.
    return sorted(paths, key=lambda path: (len(path), path))


def get_temp_directory_path(target_path: str) -> str:
    target_name, _ = os.path.splitext(os.path.basename(target_path))
    target_directory_path = os.path.dirname(target_path)
    return os.path.join(target_directory_path, TEMP_DIRECTORY, target_name)


def get_temp_output_path(target_path: str) -> str:
    temp_directory_path = get_temp_directory_path(target_path)
    return os.path.join(temp_directory_path, TEMP_FILE)


def normalize_output_path(source_path: str, target_path: str, output_path: str) -> Any:
    if source_path and target_path:
        source_name, _ = os.path.splitext(os.path.basename(source_path))
        target_name, target_extension = os.path.splitext(os.path.basename(target_path))
        if os.path.isdir(output_path):
            if is_video(target_path) and (
                target_extension.lower() not in modules.globals.VIDEO_OUTPUT_EXTENSIONS
            ):
                target_extension = ".mp4"
            return os.path.join(
                output_path, source_name + "-" + target_name + target_extension
            )
    return output_path


def create_temp(target_path: str) -> None:
    temp_directory_path = get_temp_directory_path(target_path)
    Path(temp_directory_path).mkdir(parents=True, exist_ok=True)


def move_temp(target_path: str, output_path: str) -> None:
    temp_output_path = get_temp_output_path(target_path)
    if os.path.isfile(temp_output_path):
        if os.path.isfile(output_path):
            os.remove(output_path)
        shutil.move(temp_output_path, output_path)


def clean_temp(target_path: str) -> None:
    temp_directory_path = get_temp_directory_path(target_path)
    parent_directory_path = os.path.dirname(temp_directory_path)
    if not modules.globals.keep_frames and os.path.isdir(temp_directory_path):
        shutil.rmtree(temp_directory_path)
    if os.path.exists(parent_directory_path) and not os.listdir(parent_directory_path):
        os.rmdir(parent_directory_path)


def has_image_extension(image_path: str) -> bool:
    # splitext so only the real extension counts (e.g. "photo.png.bak" is not
    # an image); the set is centralized in globals to stay in sync with dialogs.
    return os.path.splitext(image_path)[1].lower() in modules.globals.IMAGE_EXTENSIONS


def is_image(image_path: str) -> bool:
    if image_path and os.path.isfile(image_path):
        # Extension check first — Windows mimetypes doesn't always register webp
        if has_image_extension(image_path):
            return True
        mimetype, _ = mimetypes.guess_type(image_path)
        return bool(mimetype and mimetype.startswith("image/"))
    return False


def is_video(video_path: str) -> bool:
    if video_path and os.path.isfile(video_path):
        # Extension first: whether Windows knows .mkv depends on what is installed.
        if os.path.splitext(video_path)[1].lower() in modules.globals.VIDEO_EXTENSIONS:
            return True
        mimetype, _ = mimetypes.guess_type(video_path)
        return bool(mimetype and mimetype.startswith("video/"))
    return False


def conditional_download(download_directory_path: str, urls: List[str]) -> None:
    if not os.path.exists(download_directory_path):
        os.makedirs(download_directory_path)
    for url in urls:
        download_file_path = os.path.join(
            download_directory_path, os.path.basename(url)
        )
        if not os.path.exists(download_file_path):
            request = urllib.request.Request(url)

            # Verified TLS on every platform; never disable verification here —
            # model files are executed by the ONNX runtime (#1890).
            response = urllib.request.urlopen(request, context=_ssl_context())
            total = int(response.headers.get("Content-Length", 0))
            with tqdm(
                total=total,
                desc="Downloading",
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
            ) as progress:
                # Under a temporary name until complete: a cut-off download
                # must not look like a finished model next time.
                partial_path = download_file_path + ".part"
                with open(partial_path, "wb") as f:
                    while True:
                        buffer = response.read(8192)
                        if not buffer:
                            break
                        f.write(buffer)
                        progress.update(len(buffer))
                downloaded = os.path.getsize(partial_path)
                if total and downloaded != total:
                    os.remove(partial_path)
                    raise OSError(f"download stopped at {downloaded} of {total} bytes")
                os.replace(partial_path, download_file_path)


def resolve_relative_path(path: str) -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), path))


def get_video_dimensions(target_path: str) -> tuple:
    """Width and height of the frames ffmpeg decodes. Phones store upright
    videos sideways plus a rotation, which ffmpeg applies while decoding, so
    their sides are swapped here too."""
    command = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height:stream_side_data=rotation",
        "-of", "json",
        target_path,
    ]
    stream = json.loads(subprocess.check_output(command))["streams"][0]
    width, height = int(stream["width"]), int(stream["height"])
    for side_data in stream.get("side_data_list", []):
        if round(float(side_data.get("rotation", 0))) % 180 == 90:
            return height, width
    return width, height


def estimate_frame_count(target_path: str, fps: float = None) -> int:
    """Estimate total frame count from video duration and fps."""
    if fps is None:
        fps = detect_fps(target_path)
    command = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "csv=p=0",
        target_path,
    ]
    try:
        output = subprocess.check_output(command).decode().strip()
        duration = float(output)
        return int(duration * fps)
    except Exception:
        return 0
