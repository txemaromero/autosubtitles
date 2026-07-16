"""autosubtitles — one-step video → subtitled video.

Transcribes a video's audio to an .srt (faster-whisper) and then adds those
subtitles back to the video with FFmpeg, either burnt into the image or as a
soft (selectable) track. It unifies two sibling projects, *gensubtitles*
(video → .srt) and *addsubtitles* (.srt → video), reusing their proven logic.

Typical use::

    from autosubtitles import run_pipeline
    run_pipeline("charla.mp4")   # -> charla.subtitled.mp4 + charla.subtitled.srt

Importing this package does NOT require ``faster-whisper``: the dependency is
imported lazily inside the transcription functions.
"""

from __future__ import annotations

from .ffmpeg_utils import (
    Cancelled,
    FFmpegNotFound,
    available_video_encoders,
    cuda_available,
    ffmpeg_install_hint,
    probe_video_info,
    video_quality_args,
    which_ffmpeg,
    which_ffprobe,
)
from .srt_utils import (
    Segment,
    SrtFormatting,
    apply_offset,
    build_srt,
    detect_srt_encoding,
    ms_to_srt_time,
    seconds_to_srt_time,
    shift_srt_file,
    split_long_segments,
    srt_time_to_ms,
    srt_time_to_seconds,
    wrap_text,
)
from .transcribe import (
    DEVICES,
    LANGUAGES,
    WHISPER_MODELS,
    TranscribeOptions,
    transcribe_video,
)
from .burn import (
    BurnOptions,
    SubtitleStyle,
    ass_color_from_hex,
    build_ffmpeg_cmd,
    build_force_style,
    run_burn,
)
from .pipeline import (
    PipelineOptions,
    PipelineResult,
    default_output_path,
    default_srt_path,
    run_batch,
    run_pipeline,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    # pipeline
    "run_pipeline",
    "run_batch",
    "PipelineOptions",
    "PipelineResult",
    "default_output_path",
    "default_srt_path",
    # options
    "TranscribeOptions",
    "SrtFormatting",
    "SubtitleStyle",
    "BurnOptions",
    # phase 1
    "transcribe_video",
    "Segment",
    "WHISPER_MODELS",
    "LANGUAGES",
    "DEVICES",
    # phase 2
    "build_ffmpeg_cmd",
    "run_burn",
    "build_force_style",
    "ass_color_from_hex",
    # srt helpers
    "build_srt",
    "apply_offset",
    "wrap_text",
    "split_long_segments",
    "seconds_to_srt_time",
    "srt_time_to_seconds",
    "srt_time_to_ms",
    "ms_to_srt_time",
    "shift_srt_file",
    "detect_srt_encoding",
    # ffmpeg helpers
    "probe_video_info",
    "available_video_encoders",
    "video_quality_args",
    "cuda_available",
    "which_ffmpeg",
    "which_ffprobe",
    "ffmpeg_install_hint",
    # errors
    "FFmpegNotFound",
    "Cancelled",
]
