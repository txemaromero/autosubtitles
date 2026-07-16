"""Phase 1: extract a video's audio and transcribe it into ``Segment`` objects.

This is the *gensubtitles* ``Worker._extract_audio`` and ``Worker._transcribe``
logic, decoupled from Tkinter and the message queue. Instead of a queue it takes
plain callbacks (``log``/``progress``), an optional ``threading.Event`` to
cancel, and an optional ``proc_holder`` list into which the live FFmpeg process
is deposited so a GUI can kill it.

``faster-whisper`` is imported lazily inside :func:`run_whisper`, so importing
this module never requires the dependency and keeps the unit tests clean. When
the installed ``faster-whisper`` exposes ``BatchedInferencePipeline`` it is used
(with a runtime fallback to the plain ``WhisperModel``), which is far faster than
any cross-phase overlap.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Callable

from .ffmpeg_utils import (
    Cancelled,
    FFmpegNotFound,
    _NO_WINDOW_FLAGS,
    cuda_available,
    which_ffmpeg,
)
from .srt_utils import Segment

LogFn = Callable[[str], None]
ProgressFn = Callable[[float], None]


# --------------------------------------------------------------------------- #
# Constants (from gensubtitles)
# --------------------------------------------------------------------------- #

# Whisper models, ordered from fastest/least accurate to slowest/most accurate.
WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v3"]
DEFAULT_MODEL = "small"

# "auto" performs language detection; the rest force a language.
LANGUAGES = [
    "auto", "es", "en", "fr", "de", "it", "pt", "nl", "ca",
    "gl", "eu", "ru", "pl", "tr", "ar", "zh", "ja", "ko",
]
DEFAULT_LANGUAGE = "auto"

DEVICES = ["auto", "cpu", "cuda"]
DEFAULT_DEVICE = "auto"

DEFAULT_BEAM_SIZE = 5

# Batch size used when BatchedInferencePipeline is available.
_BATCH_SIZE = 8


@dataclass
class TranscribeOptions:
    """Options for the transcription phase."""
    model: str = DEFAULT_MODEL
    language: str = DEFAULT_LANGUAGE
    device: str = DEFAULT_DEVICE
    vad: bool = True
    beam_size: int = DEFAULT_BEAM_SIZE


def _noop(_: object) -> None:
    """Default no-op callback."""


def resolve_device(device: str, log: LogFn = _noop) -> str:
    """Resolve the ``auto`` device to ``cuda`` or ``cpu`` given the hardware."""
    if device == "auto":
        resolved = "cuda" if cuda_available() else "cpu"
        log(f"Device 'auto' resolved to '{resolved}'.")
        return resolved
    if device == "cuda" and not cuda_available():
        log("CUDA not available; falling back to CPU.")
        return "cpu"
    return device


# --------------------------------------------------------------------------- #
# Audio extraction (from Worker._extract_audio)
# --------------------------------------------------------------------------- #

def extract_audio(
    video_path: str,
    *,
    log: LogFn = _noop,
    cancel=None,
    proc_holder: list | None = None,
) -> str:
    """Extract a mono 16 kHz WAV to a temp file and return its path.

    The caller is responsible for deleting the returned file (see
    :func:`transcribe_video`, which does this in a ``finally`` block).
    """
    ffmpeg = which_ffmpeg()
    if ffmpeg is None:
        raise FFmpegNotFound("ffmpeg not found on PATH.")

    fd, tmp_wav = tempfile.mkstemp(prefix="autosubtitles_", suffix=".wav")
    os.close(fd)

    cmd = [
        ffmpeg, "-y", "-i", video_path,
        "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", tmp_wav,
    ]
    log("Extracting audio (mono, 16 kHz) with FFmpeg...")
    proc = subprocess.Popen(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
        creationflags=_NO_WINDOW_FLAGS,
    )
    if proc_holder is not None:
        proc_holder.clear()
        proc_holder.append(proc)
    try:
        _, stderr = proc.communicate()
    finally:
        if proc_holder is not None:
            proc_holder.clear()

    if cancel is not None and cancel.is_set():
        raise Cancelled()
    if proc.returncode != 0:
        raise RuntimeError(
            "FFmpeg could not extract the audio.\n" + (stderr or "").strip()
        )
    return tmp_wav


# --------------------------------------------------------------------------- #
# Transcription (from Worker._transcribe)
# --------------------------------------------------------------------------- #

def _load_model(model_name: str, device: str, log: LogFn):
    """Import faster-whisper lazily and load a ``WhisperModel``.

    Returns ``(model, batched_pipeline_or_None)``: when
    ``BatchedInferencePipeline`` exists it is built around the model, otherwise
    the second element is ``None`` and the plain model is used.
    """
    try:
        from faster_whisper import WhisperModel  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed.\n"
            "Install the dependency with:\n    pip install -r requirements.txt"
        ) from exc

    try:
        from faster_whisper import BatchedInferencePipeline  # noqa: PLC0415
    except ImportError:
        BatchedInferencePipeline = None  # type: ignore[assignment]

    compute_type = "float16" if device == "cuda" else "int8"
    log(f"Loading model '{model_name}' on {device} (compute_type={compute_type}).")
    log(
        "The first time a model is used, faster-whisper downloads it from the "
        "internet; this can take a while. Later runs reuse the cache."
    )
    try:
        model = WhisperModel(model_name, device=device, compute_type=compute_type)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load the model '{model_name}'.\n"
            f"If this is the first run, check your internet connection.\n{exc}"
        ) from exc

    batched = None
    if BatchedInferencePipeline is not None:
        try:
            batched = BatchedInferencePipeline(model=model)
            log("Using BatchedInferencePipeline for faster transcription.")
        except Exception:
            batched = None  # fall back to the plain model
    return model, batched


def run_whisper(
    wav_path: str,
    options: TranscribeOptions,
    total_duration: float | None,
    *,
    log: LogFn = _noop,
    progress: ProgressFn = _noop,
    cancel=None,
) -> list[Segment]:
    """Transcribe ``wav_path`` and return the collected non-empty segments.

    ``total_duration`` (seconds) drives the progress fraction; if ``None`` the
    duration reported by faster-whisper is used instead.
    """
    device = resolve_device(options.device, log)
    model, batched = _load_model(options.model, device, log)

    lang_arg = None if options.language == "auto" else options.language

    if cancel is not None and cancel.is_set():
        raise Cancelled()
    log("Transcribing... (this is the slow part)")

    if batched is not None:
        try:
            segments_iter, info = batched.transcribe(
                wav_path, language=lang_arg, vad_filter=options.vad,
                beam_size=options.beam_size, batch_size=_BATCH_SIZE,
            )
        except Exception:
            # Some faster-whisper builds expose the class but reject these args;
            # fall back to the plain model rather than fail.
            segments_iter, info = model.transcribe(
                wav_path, language=lang_arg, vad_filter=options.vad,
                beam_size=options.beam_size,
            )
    else:
        segments_iter, info = model.transcribe(
            wav_path, language=lang_arg, vad_filter=options.vad,
            beam_size=options.beam_size,
        )

    duration = total_duration or getattr(info, "duration", None) or 0.0
    detected = getattr(info, "language", None)
    if lang_arg is None and detected:
        prob = getattr(info, "language_probability", 0.0) or 0.0
        log(f"Detected language: {detected} ({prob:.0%} confidence).")

    collected: list[Segment] = []
    for seg in segments_iter:
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        text = (seg.text or "").strip()
        if text:
            collected.append(Segment(seg.start, seg.end, text))
        if duration > 0:
            progress(max(0.0, min(1.0, seg.end / duration)))
    progress(1.0)
    log(f"Transcription finished: {len(collected)} raw segments.")
    return collected


def transcribe_video(
    video_path: str,
    options: TranscribeOptions,
    *,
    total_duration: float | None = None,
    log: LogFn = _noop,
    progress: ProgressFn = _noop,
    cancel=None,
    proc_holder: list | None = None,
) -> list[Segment]:
    """Full phase 1: extract audio, transcribe, return segments.

    The temporary WAV is always removed, including on error and cancellation.
    """
    wav_path: str | None = None
    try:
        wav_path = extract_audio(
            video_path, log=log, cancel=cancel, proc_holder=proc_holder,
        )
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        return run_whisper(
            wav_path, options, total_duration,
            log=log, progress=progress, cancel=cancel,
        )
    finally:
        if wav_path and os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except OSError:
                pass
