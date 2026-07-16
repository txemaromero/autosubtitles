"""Phase 2: add an .srt to a video, either burnt into the image or as a soft
(selectable) subtitle track.

This is the *addsubtitles* ``_build_ffmpeg_cmd`` (both ``soft`` and ``burn``
branches) and ``_run_subprocess`` logic, decoupled from Tkinter and the message
queue. The command builder :func:`build_ffmpeg_cmd` is pure — it returns the
argv (and the temp dir that must outlive FFmpeg) without running anything, so it
can be unit-tested with no FFmpeg installed.

The ASS style helpers (``ass_color_from_hex``, ``build_force_style``,
``escape_for_subtitles_filter``) come straight from *addsubtitles* and are used
only when burning.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .ffmpeg_utils import (
    Cancelled,
    _NO_WINDOW_FLAGS,
    video_quality_args,
    which_ffmpeg,
)
from .srt_utils import (
    detect_srt_encoding,
    ffmpeg_charenc,
    shift_srt_file,
)

LogFn = Callable[[str], None]
ProgressFn = Callable[[float], None]


# Read FFmpeg progress from its output (from addsubtitles).
import re

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_PROGRESS_TIME_RE = re.compile(r"\btime=\s*(\d+):(\d+):(\d+(?:\.\d+)?)")


def _hms_to_seconds(h: str, m: str, s: str) -> float:
    return int(h) * 3600 + int(m) * 60 + float(s)


def _noop(_: object) -> None:
    """Default no-op callback."""


# --------------------------------------------------------------------------- #
# Options
# --------------------------------------------------------------------------- #

@dataclass
class SubtitleStyle:
    """ASS style for the burnt-in subtitles (ignored in soft mode).

    Defaults mirror the *addsubtitles* GUI (``_STYLE_DEFAULTS``): 21 px white
    text, black outline of 2 with a shadow of 1, bottom-centre alignment
    (``align=2``) and a 15 px vertical margin.
    """
    font: str | None = None
    fontsize: int | None = 21
    color: str | None = "#FFFFFF"
    outline_color: str | None = "#000000"
    outline: float | None = 2.0
    shadow: float | None = 1.0
    align: int | None = 2
    margin_v: int | None = 15
    margin_l: int | None = None
    margin_r: int | None = None


@dataclass
class BurnOptions:
    """Options for the burn/soft phase.

    ``offset`` shifts the .srt before it is added. When called from the pipeline
    this is forced to ``0.0`` because :func:`autosubtitles.srt_utils.build_srt`
    already applied the formatting offset while writing the .srt (avoids a
    double shift).
    """
    mode: str = "burn"                 # "burn" | "soft"
    style: SubtitleStyle = field(default_factory=SubtitleStyle)
    offset: float = 0.0
    encoding: str = "auto"             # "auto" -> detect_srt_encoding
    vcodec: str = "libx264"
    preset: str = "medium"
    crf: int = 18
    acodec: str = "copy"
    abitrate: str = "192k"
    soft_language: str = "eng"
    overwrite: bool = True


# --------------------------------------------------------------------------- #
# ASS style helpers (from addsubtitles)
# --------------------------------------------------------------------------- #

def ass_color_from_hex(rgb: str) -> str:
    """Convert ``'#RRGGBB'`` to an ASS colour ``'&H00BBGGRR'`` (ASS is BGR)."""
    s = rgb.strip()
    if s.startswith("#"):
        s = s[1:]
    if len(s) != 6:
        raise ValueError("Invalid colour. Use '#RRGGBB' (e.g. #FFFFFF).")
    r = int(s[0:2], 16)
    g = int(s[2:4], 16)
    b = int(s[4:6], 16)
    return f"&H00{b:02X}{g:02X}{r:02X}"


def build_force_style(
    font, fontsize, color, outline_color, outline, shadow, align, margin_v,
    margin_l, margin_r,
) -> str:
    """Return an ASS ``force_style`` string for the ``subtitles`` filter.

    Only the non-empty fields are included; ``BorderStyle=1`` (classic
    outline/shadow) is always present.
    """
    parts = []
    if font:
        parts.append(f"Fontname={font}")
    if fontsize is not None:
        parts.append(f"Fontsize={fontsize}")
    if color:
        parts.append(f"PrimaryColour={ass_color_from_hex(color)}")
    if outline_color:
        parts.append(f"OutlineColour={ass_color_from_hex(outline_color)}")

    parts.append("BorderStyle=1")  # classic outline/shadow

    if outline is not None:
        parts.append(f"Outline={outline}")
    if shadow is not None:
        parts.append(f"Shadow={shadow}")
    if align is not None:
        parts.append(f"Alignment={align}")

    if margin_v is not None:
        parts.append(f"MarginV={margin_v}")
    if margin_l is not None:
        parts.append(f"MarginL={margin_l}")
    if margin_r is not None:
        parts.append(f"MarginR={margin_r}")

    return ",".join(parts)


def escape_for_subtitles_filter(p: str | Path) -> str:
    """Escape a path for use inside ``subtitles=filename='...'``."""
    s = str(Path(p).resolve()).replace("\\", "/")
    s = s.replace("'", r"\'")
    s = s.replace(":", r"\:")  # useful on Windows C:\...
    return s


def _subtitles_filter(srt_for_filter: Path, enc: str, style: SubtitleStyle) -> str:
    """Build FFmpeg's ``subtitles`` filter with the configured style."""
    force_style = build_force_style(
        style.font or None,
        style.fontsize,
        style.color or None,
        style.outline_color or None,
        style.outline,
        style.shadow,
        style.align,
        style.margin_v,
        style.margin_l,
        style.margin_r,
    )
    escaped_srt = escape_for_subtitles_filter(srt_for_filter)
    filt = f"subtitles=filename='{escaped_srt}':charenc={ffmpeg_charenc(enc)}"
    if force_style:
        filt += f":force_style='{force_style}'"
    return filt


# --------------------------------------------------------------------------- #
# Command builder (pure)  — from _build_ffmpeg_cmd
# --------------------------------------------------------------------------- #

def build_ffmpeg_cmd(
    video: str | Path,
    srt: str | Path,
    out: str | Path,
    options: BurnOptions,
) -> tuple[list[str], tempfile.TemporaryDirectory | None]:
    """Build the FFmpeg argv to add ``srt`` to ``video``, producing ``out``.

    Returns ``(cmd, temp_dir)``. ``temp_dir`` is a ``TemporaryDirectory`` (or
    ``None``) that holds the shifted .srt when ``options.offset`` is non-zero;
    the caller MUST keep it alive until FFmpeg finishes, otherwise it would be
    garbage-collected mid-encode. Nothing is executed here, so this can be
    tested without FFmpeg installed (the binary defaults to ``"ffmpeg"`` when it
    is not on the PATH).

    The subtitle codec for soft mode follows the container: ``mov_text`` for
    ``.mp4``, ``srt`` for ``.mkv`` and the rest.
    """
    video = Path(video)
    srt = Path(srt)
    out = Path(out)
    ffmpeg = which_ffmpeg() or "ffmpeg"

    overwrite_flag = "-y" if options.overwrite else "-n"
    mode = (options.mode or "burn").strip()

    if mode == "soft":
        suffix = out.suffix.lower()
        scodec = "mov_text" if suffix == ".mp4" else "srt"
        lang = options.soft_language or "eng"

        cmd = [ffmpeg, overwrite_flag, "-i", str(video)]
        if options.offset:
            cmd += ["-itsoffset", str(options.offset)]
        cmd += ["-i", str(srt)]
        cmd += ["-map", "0:v:0", "-map", "0:a?", "-map", "1:0"]
        cmd += ["-c:v", "copy", "-c:a", "copy", "-c:s", scodec]
        cmd += ["-metadata:s:s:0", f"language={lang}"]
        cmd += [str(out)]
        return cmd, None

    # burn
    enc = (options.encoding or "auto").strip()
    if enc == "auto":
        enc = detect_srt_encoding(srt)

    srt_for_filter = srt
    temp_dir_obj: tempfile.TemporaryDirectory | None = None
    if options.offset:
        temp_dir_obj = tempfile.TemporaryDirectory(prefix="srt_shift_")
        shifted = Path(temp_dir_obj.name) / "shifted.srt"
        shift_srt_file(srt, options.offset, shifted, encoding=enc)
        srt_for_filter = shifted

    filt = _subtitles_filter(srt_for_filter, enc, options.style)

    vcodec = options.vcodec or "libx264"
    preset = options.preset or "medium"
    crf = options.crf if options.crf is not None else 18
    acodec = options.acodec or "copy"
    abitrate = options.abitrate or "192k"

    cmd = [ffmpeg, overwrite_flag, "-i", str(video)]
    cmd += ["-vf", filt]
    cmd += ["-map", "0:v:0", "-map", "0:a?"]
    cmd += ["-c:v", vcodec]
    if preset:
        cmd += ["-preset", preset]
    cmd += video_quality_args(vcodec, crf)
    cmd += ["-c:a", acodec]
    if acodec != "copy":
        cmd += ["-b:a", abitrate]
    cmd += [str(out)]
    return cmd, temp_dir_obj


# --------------------------------------------------------------------------- #
# Running FFmpeg with progress  — from _run_subprocess
# --------------------------------------------------------------------------- #

def _kill_proc(proc: subprocess.Popen) -> None:
    """Stop FFmpeg reliably, including child processes on Windows."""
    if proc is None or proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                creationflags=_NO_WINDOW_FLAGS, capture_output=True,
            )
            return
        except Exception:
            pass
    for stop in (proc.terminate, proc.kill):
        try:
            stop()
        except Exception:
            pass


def _run_subprocess(
    cmd: list[str],
    *,
    log: LogFn = _noop,
    progress: ProgressFn = _noop,
    cancel=None,
    proc_holder: list | None = None,
) -> None:
    """Run ``cmd``, streaming its output to ``log`` and parsing progress.

    Progress is reported as a fraction 0..1. Raises ``Cancelled`` if the cancel
    event fires, or ``RuntimeError`` on a non-zero exit code.
    """
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        universal_newlines=True,
        bufsize=1,
        creationflags=_NO_WINDOW_FLAGS,
    )
    if proc_holder is not None:
        proc_holder.clear()
        proc_holder.append(proc)

    total_secs: float | None = None
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            log(line.rstrip("\n"))
            if cancel is not None and cancel.is_set():
                _kill_proc(proc)
                break

            if total_secs is None:
                md = _DURATION_RE.search(line)
                if md:
                    total_secs = _hms_to_seconds(*md.groups())

            if total_secs:
                mt = _PROGRESS_TIME_RE.search(line)
                if mt:
                    cur = _hms_to_seconds(*mt.groups())
                    progress(max(0.0, min(1.0, cur / total_secs)))
        ret = proc.wait()
    finally:
        if proc_holder is not None:
            proc_holder.clear()

    if cancel is not None and cancel.is_set():
        raise Cancelled()
    if ret != 0:
        raise RuntimeError(f"FFmpeg failed with code {ret}.")
    progress(1.0)


def run_burn(
    video: str | Path,
    srt: str | Path,
    out: str | Path,
    options: BurnOptions,
    *,
    log: LogFn = _noop,
    progress: ProgressFn = _noop,
    cancel=None,
    proc_holder: list | None = None,
) -> str:
    """Build the FFmpeg command and run it, adding ``srt`` to ``video``.

    Returns the output path as a string. The shift temp dir (if any) is kept
    alive for the whole run and cleaned up afterwards.
    """
    cmd, temp_dir = build_ffmpeg_cmd(video, srt, out, options)
    try:
        log("Running:\n  " + " ".join(cmd))
        _run_subprocess(
            cmd, log=log, progress=progress, cancel=cancel, proc_holder=proc_holder,
        )
    finally:
        if temp_dir is not None:
            try:
                temp_dir.cleanup()
            except Exception:
                pass
    return str(out)
