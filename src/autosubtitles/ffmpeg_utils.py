"""FFmpeg / ffprobe helpers: locating the binaries, probing a video, listing
encoders and translating a constant-quality value to encoder-specific flags.

This module never imports Tkinter or ``faster-whisper``; it depends only on the
standard library so that importing it (and running the unit tests) is cheap and
dependency-free.

The pieces here are extracted from the two sibling projects:

* ``which_ffmpeg`` / ``which_ffprobe`` / ``ffmpeg_install_hint`` /
  ``_fps_from_ratio`` / ``probe_video_info`` / ``cuda_available`` come from
  *gensubtitles* (the rich ``probe_video_info`` that returns a dict).
* ``_VENC_CANDIDATES`` / ``available_video_encoders`` / ``video_quality_args``
  come from *addsubtitles*.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys


# On Windows, suppress the console window spawned by child processes. Kept
# identical to the two original projects so no black window flashes.
_NO_WINDOW_FLAGS = 0
if sys.platform.startswith("win"):
    _NO_WINDOW_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class FFmpegNotFound(RuntimeError):
    """Raised when ffmpeg or ffprobe cannot be located on the PATH."""


class Cancelled(Exception):
    """Raised to unwind a running job when the caller requests cancellation.

    A single shared exception (rather than one per module) lets the pipeline
    catch cancellation from either the transcription or the burning phase.
    """


# --------------------------------------------------------------------------- #
# Locating the binaries
# --------------------------------------------------------------------------- #

def which_ffmpeg() -> str | None:
    """Return the path to the ffmpeg binary, or ``None`` if not on the PATH."""
    return shutil.which("ffmpeg")


def which_ffprobe() -> str | None:
    """Return the path to the ffprobe binary, or ``None`` if not on the PATH."""
    return shutil.which("ffprobe")


def ffmpeg_install_hint() -> str:
    """Platform-specific instructions to install FFmpeg."""
    if sys.platform.startswith("win"):
        return ("Windows:\n    winget install Gyan.FFmpeg\n"
                "  (or download it from https://ffmpeg.org/download.html and add "
                "its bin folder to the PATH)")
    if sys.platform == "darwin":
        return "macOS:\n    brew install ffmpeg"
    return "Linux:\n    sudo apt install ffmpeg   (or your distribution's package manager)"


# --------------------------------------------------------------------------- #
# Probing a video
# --------------------------------------------------------------------------- #

def _fps_from_ratio(ratio: str) -> float | None:
    """Parse an ffprobe frame-rate string such as ``30000/1001`` into a float."""
    try:
        if "/" in ratio:
            num, den = ratio.split("/", 1)
            den_f = float(den)
            return float(num) / den_f if den_f else None
        return float(ratio)
    except (ValueError, ZeroDivisionError):
        return None


def probe_video_info(path: str) -> dict:
    """Return basic info about a video via ffprobe.

    Keys: ``duration`` (seconds, float or None), ``width``, ``height`` (int or
    None), ``fps`` (float or None) and ``has_audio`` (bool).
    Raises ``FFmpegNotFound`` if ffprobe is unavailable, ``RuntimeError`` if the
    probe fails.
    """
    ffprobe = which_ffprobe()
    if not ffprobe:
        raise FFmpegNotFound("ffprobe not found on PATH.")

    cmd = [
        ffprobe, "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", path,
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True,
        encoding="utf-8", errors="replace", creationflags=_NO_WINDOW_FLAGS,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "ffprobe failed.")

    data = json.loads(proc.stdout or "{}")
    info: dict = {
        "duration": None, "width": None, "height": None,
        "fps": None, "has_audio": False,
    }

    try:
        info["duration"] = float(data.get("format", {}).get("duration"))
    except (TypeError, ValueError):
        info["duration"] = None

    for stream in data.get("streams", []):
        codec_type = stream.get("codec_type")
        if codec_type == "audio":
            info["has_audio"] = True
        elif codec_type == "video" and info["width"] is None:
            info["width"] = stream.get("width")
            info["height"] = stream.get("height")
            info["fps"] = _fps_from_ratio(stream.get("avg_frame_rate", "0/0")) \
                or _fps_from_ratio(stream.get("r_frame_rate", "0/0"))
            if info["duration"] is None:
                try:
                    info["duration"] = float(stream.get("duration"))
                except (TypeError, ValueError):
                    pass
    return info


def cuda_available() -> bool:
    """Best-effort check for a usable CUDA device (via CTranslate2)."""
    try:
        import ctranslate2  # noqa: PLC0415 — optional, only when checking
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Encoders and quality
# --------------------------------------------------------------------------- #

# Video encoders we offer, in order of preference (software + GPU).
_VENC_CANDIDATES = [
    "libx264", "libx265",
    "h264_nvenc", "hevc_nvenc",   # NVIDIA
    "h264_qsv", "hevc_qsv",       # Intel Quick Sync
    "h264_amf", "hevc_amf",       # AMD
    "h264_videotoolbox", "hevc_videotoolbox",  # macOS
]


def available_video_encoders() -> list[str]:
    """Return the relevant video encoders actually available in the local
    FFmpeg installation (including GPU ones if the machine supports them).

    Falls back to ``["libx264"]`` when FFmpeg is missing or cannot be queried.
    """
    ffmpeg = which_ffmpeg()
    if ffmpeg is None:
        return ["libx264"]
    try:
        out = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True, text=True, creationflags=_NO_WINDOW_FLAGS,
        ).stdout
    except Exception:
        return ["libx264"]
    found = [
        c for c in _VENC_CANDIDATES
        if re.search(rf"^\s*V\S*\s+{re.escape(c)}\b", out, re.MULTILINE)
    ]
    return found or ["libx264"]


def video_quality_args(vcodec: str, crf: int) -> list[str]:
    """Translate a 'constant quality' value to the flag the encoder family
    expects. GPU encoders do not use ``-crf``.
    """
    v = vcodec.lower()
    if "nvenc" in v:
        return ["-cq", str(crf)]
    if "qsv" in v:
        return ["-global_quality", str(crf)]
    if "amf" in v:
        return ["-rc", "cqp", "-qp_i", str(crf), "-qp_p", str(crf)]
    if "videotoolbox" in v:
        return ["-q:v", str(crf)]
    # libx264 / libx265 / libvpx / software in general
    return ["-crf", str(crf)]
