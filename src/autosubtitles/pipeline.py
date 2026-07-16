"""Orchestrator: run the two phases in series (transcribe -> burn/soft).

The two phases run strictly one after the other for one video (see the README
for why). The only place with parallelism is :func:`run_batch`, which overlaps
the transcription of video *N+1* with the burning of video *N* through a bounded
``queue.Queue(maxsize=1)``.

``transcribe_video`` and ``run_burn`` are looked up on their modules at call
time (``transcribe.transcribe_video`` / ``burn.run_burn``) so tests can monkey-
patch them.
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Sequence

from . import burn, transcribe
from .burn import BurnOptions
from .ffmpeg_utils import (
    FFmpegNotFound,
    ffmpeg_install_hint,
    probe_video_info,
    which_ffmpeg,
    which_ffprobe,
)
from .srt_utils import SrtFormatting, build_srt
from .transcribe import TranscribeOptions

LogFn = Callable[[str], None]
ProgressFn = Callable[[float], None]

# The transcription phase dominates the wall-clock time, so it takes the bulk of
# the combined progress bar; the burn/mux phase takes the small remainder.
_PHASE1_WEIGHT = 0.85
_PHASE2_WEIGHT = 0.15


@dataclass
class PipelineOptions:
    """All options for a full run, grouped by phase."""
    transcribe: TranscribeOptions = field(default_factory=TranscribeOptions)
    formatting: SrtFormatting = field(default_factory=SrtFormatting)
    burn: BurnOptions = field(default_factory=BurnOptions)
    keep_srt: bool = True


@dataclass
class PipelineResult:
    """What a run produced."""
    output_video: Path | None
    srt_path: Path | None
    num_cues: int


def _noop(_: object) -> None:
    """Default no-op callback."""


def _phase_progress(user_progress: ProgressFn, base: float, span: float) -> ProgressFn:
    """Return a progress callback that maps a phase's 0..1 into ``base..base+span``."""
    def cb(fraction: float) -> None:
        frac = max(0.0, min(1.0, fraction))
        user_progress(base + frac * span)
    return cb


# The intermediate .srt is written into this subfolder (not beside the video) so
# media players do not auto-load it as an external subtitle. VLC and mpv scan the
# video's own directory and the "subs"/"subtitles" subfolders by default, which
# would show subtitles on the untouched input and double subtitles on a burned
# output; "srt" is scanned by neither.
SRT_SUBDIR = "srt"


def default_srt_path(video: str | Path) -> Path:
    """The intermediate .srt path: ``srt/<stem>.subtitled.srt``.

    It lives in an ``srt/`` subfolder next to the video rather than beside it, so
    players don't auto-detect it (that would paint subtitles on the untouched
    input and double them on a burned output). Pass an explicit path to override.
    """
    video = Path(video)
    return video.parent / SRT_SUBDIR / f"{video.stem}.subtitled.srt"


def default_output_path(video: str | Path) -> Path:
    """The default output video: ``<stem>.subtitled<suffix>`` next to the input."""
    video = Path(video)
    return video.with_name(f"{video.stem}.subtitled{video.suffix}")


def _require_ffmpeg() -> None:
    if which_ffmpeg() is None or which_ffprobe() is None:
        raise FFmpegNotFound(
            "FFmpeg (ffmpeg and ffprobe) is required.\n\n" + ffmpeg_install_hint()
        )


def _transcribe_to_srt(
    video: Path,
    srt_path: Path,
    options: PipelineOptions,
    *,
    log: LogFn,
    progress: ProgressFn,
    cancel,
    proc_holder,
    total_duration: float | None,
) -> int:
    """Run phase 1 and write the .srt. Returns the number of cues."""
    segments = transcribe.transcribe_video(
        str(video), options.transcribe, total_duration=total_duration,
        log=log, progress=progress, cancel=cancel, proc_holder=proc_holder,
    )
    srt = build_srt(
        segments,
        max_chars=options.formatting.max_chars,
        max_duration=options.formatting.max_duration,
        offset=options.formatting.offset,
    )
    if not srt.strip():
        raise RuntimeError(
            "No speech was transcribed. Check the audio, the chosen language or "
            "try a larger model."
        )
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path.write_text(srt, encoding="utf-8")
    num_cues = srt.count(" --> ")
    log(f"Subtitles written to: {srt_path}  ({num_cues} cues)")
    return num_cues


def run_pipeline(
    video: str | Path,
    output: str | Path | None = None,
    *,
    options: PipelineOptions | None = None,
    srt_path: str | Path | None = None,
    srt_only: bool = False,
    log: LogFn = _noop,
    progress: ProgressFn = _noop,
    cancel=None,
    proc_holder: list | None = None,
) -> PipelineResult:
    """Transcribe ``video`` and add the subtitles, returning a ``PipelineResult``.

    ``run_pipeline("charla.mp4")`` writes ``charla.subtitled.srt`` and
    ``charla.subtitled.mp4``. With ``srt_only=True`` it stops after phase 1
    (equivalent to *gensubtitles*).

    The combined ``progress`` fraction is monotonic and ends at 1.0: phase 1
    fills 0..0.85 and phase 2 fills 0.85..1.0.
    """
    options = options or PipelineOptions()
    video = Path(video)

    if not video.is_file():
        raise FileNotFoundError(f"Input video not found: {video}")
    _require_ffmpeg()

    info = probe_video_info(str(video))
    if not info.get("has_audio"):
        raise RuntimeError(
            "The selected video has no audio track, so there is nothing to "
            "transcribe."
        )

    srt_path = Path(srt_path) if srt_path else default_srt_path(video)

    # Phase 1 -------------------------------------------------------------- #
    span1 = 1.0 if srt_only else _PHASE1_WEIGHT
    num_cues = _transcribe_to_srt(
        video, srt_path, options,
        log=log, progress=_phase_progress(progress, 0.0, span1),
        cancel=cancel, proc_holder=proc_holder, total_duration=info.get("duration"),
    )

    if srt_only:
        progress(1.0)
        return PipelineResult(output_video=None, srt_path=srt_path, num_cues=num_cues)

    # Phase 2 -------------------------------------------------------------- #
    output = Path(output) if output else default_output_path(video)
    if output.resolve() == video.resolve():
        raise ValueError("The output path must differ from the input video.")

    # Trap: the formatting offset was already baked into the .srt by build_srt,
    # so the burn phase must not shift it again.
    burn_opts = replace(options.burn, offset=0.0)
    burn.run_burn(
        str(video), srt_path, output, burn_opts,
        log=log, progress=_phase_progress(progress, _PHASE1_WEIGHT, _PHASE2_WEIGHT),
        cancel=cancel, proc_holder=proc_holder,
    )
    progress(1.0)

    result_srt: Path | None = srt_path
    if not options.keep_srt:
        try:
            srt_path.unlink()
        except OSError:
            pass
        result_srt = None

    return PipelineResult(output_video=output, srt_path=result_srt, num_cues=num_cues)


def run_batch(
    videos: Sequence[str | Path],
    *,
    options: PipelineOptions | None = None,
    log: LogFn = _noop,
    cancel=None,
    proc_holder: list | None = None,
) -> list[PipelineResult]:
    """Process several videos, overlapping phases *across files*.

    A producer thread transcribes each video to its .srt and hands it, through a
    bounded ``queue.Queue(maxsize=1)``, to the consumer (this thread) which burns
    it. So video *N+1* is transcribed while video *N* is being burnt — a lossless
    overlap that never mixes unreviewed text into a burn.

    Failures are logged and recorded as a ``PipelineResult`` with no output; the
    batch continues.
    """
    options = options or PipelineOptions()
    q: "queue.Queue[tuple]" = queue.Queue(maxsize=1)
    results: list[PipelineResult] = []

    def producer() -> None:
        for v in videos:
            if cancel is not None and cancel.is_set():
                break
            v = Path(v)
            try:
                info = probe_video_info(str(v))
                if not info.get("has_audio"):
                    raise RuntimeError("The video has no audio track.")
                srt_path = default_srt_path(v)
                # The producer uses its own extraction process; the shared
                # proc_holder is reserved for the burn (the long-running one).
                num_cues = _transcribe_to_srt(
                    v, srt_path, options,
                    log=lambda m, _v=v: log(f"[{_v.name}] {m}"),
                    progress=_noop, cancel=cancel, proc_holder=None,
                    total_duration=info.get("duration"),
                )
                q.put(("item", v, srt_path, num_cues))
            except Exception as exc:  # noqa: BLE001 — record and keep going
                q.put(("error", v, exc, 0))
        q.put(("stop", None, None, 0))

    thread = threading.Thread(target=producer, daemon=True)
    thread.start()

    while True:
        kind, v, payload, num_cues = q.get()
        if kind == "stop":
            break
        if kind == "error":
            log(f"[{Path(v).name}] ERROR: {payload}")
            results.append(PipelineResult(None, None, 0))
            continue

        srt_path: Path = payload
        output = default_output_path(v)
        try:
            burn_opts = replace(options.burn, offset=0.0)
            if output.resolve() == Path(v).resolve():
                raise ValueError("The output path must differ from the input video.")
            burn.run_burn(
                str(v), srt_path, output, burn_opts,
                log=lambda m, _v=v: log(f"[{_v.name}] {m}"),
                progress=_noop, cancel=cancel, proc_holder=proc_holder,
            )
            result_srt: Path | None = srt_path
            if not options.keep_srt:
                try:
                    srt_path.unlink()
                except OSError:
                    pass
                result_srt = None
            log(f"[{Path(v).name}] Done -> {output}")
            results.append(PipelineResult(output, result_srt, num_cues))
        except Exception as exc:  # noqa: BLE001
            log(f"[{Path(v).name}] ERROR: {exc}")
            results.append(PipelineResult(None, srt_path, num_cues))

    thread.join(timeout=1.0)
    return results
