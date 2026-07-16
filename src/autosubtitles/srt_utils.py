"""Pure SubRip (.srt) helpers — no FFmpeg, no GUI, no threads.

Everything here operates on strings/segments and is covered by the unit tests.
The functions are lifted almost verbatim from the two sibling projects:

* From *gensubtitles*: ``Segment``, ``seconds_to_srt_time``,
  ``srt_time_to_seconds``, ``wrap_text``, ``format_srt_block``, ``_split_words``,
  ``split_long_segments``, ``enforce_min_duration``, ``apply_offset`` and
  ``build_srt`` (the constructor used after transcription).
* From *addsubtitles*: ``detect_srt_encoding``, ``ffmpeg_charenc``,
  ``srt_time_to_ms``, ``ms_to_srt_time``, ``shift_srt_file``,
  ``first_cue_center_ms`` and ``_TIME_LINE_RE`` (used to shift an existing .srt
  before burning it in).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path


# --------------------------------------------------------------------------- #
# Defaults / tuning constants (from gensubtitles)
# --------------------------------------------------------------------------- #

DEFAULT_MAX_CHARS = 42
DEFAULT_MAX_DURATION = 6.0
DEFAULT_OFFSET = 0.0

MIN_DURATION = 1.0   # minimum seconds on screen per cue
READING_CPS = 17.0   # reading speed in characters per second
MIN_GAP = 0.04       # minimum gap between cues (~1 frame at 25 fps)


@dataclass
class Segment:
    """A transcribed span of speech: start/end in seconds and its text."""
    start: float
    end: float
    text: str


@dataclass
class SrtFormatting:
    """How to turn raw segments into an .srt document.

    ``offset`` is applied once, here, by :func:`build_srt`. Do not also pass it
    to the burn phase or the subtitles would be shifted twice.
    """
    max_chars: int = DEFAULT_MAX_CHARS
    max_duration: float = DEFAULT_MAX_DURATION
    offset: float = DEFAULT_OFFSET


# --------------------------------------------------------------------------- #
# Time conversion
# --------------------------------------------------------------------------- #

def seconds_to_srt_time(seconds: float) -> str:
    """Convert a number of seconds to an SRT timestamp ``HH:MM:SS,mmm``."""
    if seconds < 0:
        seconds = 0.0
    total_ms = int(round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def srt_time_to_seconds(timestamp: str) -> float:
    """Convert an SRT timestamp ``HH:MM:SS,mmm`` back to seconds (float).

    A dot is accepted as the millisecond separator too (``HH:MM:SS.mmm``).
    """
    text = timestamp.strip().replace(".", ",")
    match = re.match(r"^(\d+):([0-5]?\d):([0-5]?\d),(\d{1,3})$", text)
    if not match:
        raise ValueError(f"Invalid SRT timestamp: {timestamp!r}")
    hours, minutes, secs, ms = match.groups()
    milliseconds = int(ms.ljust(3, "0"))
    return int(hours) * 3600 + int(minutes) * 60 + int(secs) + milliseconds / 1000.0


def srt_time_to_ms(t: str) -> int:
    """Convert an SRT timestamp ``HH:MM:SS,mmm`` to whole milliseconds."""
    hh, mm, rest = t.split(":")
    ss, mmm = rest.split(",")
    return (int(hh) * 3600 + int(mm) * 60 + int(ss)) * 1000 + int(mmm)


def ms_to_srt_time(ms: int) -> str:
    """Convert whole milliseconds to an SRT timestamp ``HH:MM:SS,mmm``."""
    if ms < 0:
        ms = 0
    h = ms // 3600000
    ms %= 3600000
    m = ms // 60000
    ms %= 60000
    s = ms // 1000
    ms %= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# --------------------------------------------------------------------------- #
# Text wrapping and segment shaping (from gensubtitles)
# --------------------------------------------------------------------------- #

def wrap_text(text: str, max_chars: int) -> list[str]:
    """Wrap ``text`` into lines of at most ``max_chars`` characters.

    Words are never split: a single word longer than ``max_chars`` is kept on
    its own line even if it exceeds the limit. ``max_chars <= 0`` disables
    wrapping and returns the collapsed text as a single line.
    """
    words = text.split()
    if not words:
        return []
    if max_chars is None or max_chars <= 0:
        return [" ".join(words)]

    lines: list[str] = []
    current = ""
    for word in words:
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= max_chars:
            current += " " + word
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def format_srt_block(index: int, start: float, end: float, text: str) -> str:
    """Format a single SRT cue block (without the trailing blank line)."""
    return (
        f"{index}\n"
        f"{seconds_to_srt_time(start)} --> {seconds_to_srt_time(end)}\n"
        f"{text}"
    )


def _split_words(words: list[str], parts: int) -> list[list[str]]:
    """Split ``words`` into ``parts`` groups as evenly as possible."""
    base, extra = divmod(len(words), parts)
    chunks: list[list[str]] = []
    index = 0
    for part in range(parts):
        size = base + (1 if part < extra else 0)
        chunks.append(words[index:index + size])
        index += size
    return chunks


def split_long_segments(segments: list[Segment], max_duration: float) -> list[Segment]:
    """Split any segment longer than ``max_duration`` seconds into pieces.

    Time is divided evenly and the words are distributed proportionally across
    the pieces. ``max_duration <= 0`` leaves the segments untouched.
    """
    if not max_duration or max_duration <= 0:
        return list(segments)

    result: list[Segment] = []
    for seg in segments:
        duration = seg.end - seg.start
        words = seg.text.split()
        if duration <= max_duration or len(words) < 2:
            result.append(seg)
            continue

        parts = min(math.ceil(duration / max_duration), len(words))
        chunks = _split_words(words, parts)
        step = duration / parts
        for i, chunk in enumerate(chunks):
            piece_start = seg.start + i * step
            piece_end = seg.end if i == parts - 1 else seg.start + (i + 1) * step
            result.append(Segment(piece_start, piece_end, " ".join(chunk)))
    return result


def enforce_min_duration(segments: list[Segment]) -> list[Segment]:
    """Stretch each cue to a readable duration without invading the next one.

    The target duration is the greater of ``MIN_DURATION`` and
    ``len(text) / READING_CPS``. A cue is never shortened: only its end is
    extended into the free gap, at most up to ``MIN_GAP`` before the next cue.
    """
    result = [Segment(s.start, s.end, s.text) for s in segments]
    for i, seg in enumerate(result):
        text_len = len(seg.text.replace("\n", " ").strip())
        wanted = max(MIN_DURATION, text_len / READING_CPS)
        desired_end = max(seg.end, seg.start + wanted)
        if i + 1 < len(result):
            limit = result[i + 1].start - MIN_GAP
            desired_end = min(desired_end, max(seg.end, limit))
        result[i] = Segment(seg.start, desired_end, seg.text)
    return result


def apply_offset(segments: list[Segment], offset: float) -> list[Segment]:
    """Shift every segment by ``offset`` seconds, clamping times at zero."""
    if not offset:
        return [Segment(s.start, s.end, s.text) for s in segments]

    shifted: list[Segment] = []
    for seg in segments:
        start = max(0.0, seg.start + offset)
        end = max(start, seg.end + offset)
        shifted.append(Segment(start, end, seg.text))
    return shifted


def build_srt(
    segments: list[Segment],
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_duration: float | None = DEFAULT_MAX_DURATION,
    offset: float = 0.0,
) -> str:
    """Build a full SRT document from a list of segments.

    The offset is applied first, then over-long segments are split, then
    too-short cues are stretched to a readable duration, then each segment's
    text is wrapped to ``max_chars``. Empty segments are skipped and the cues
    are renumbered from 1. An empty input yields an empty string.
    """
    segs = apply_offset(segments, offset)
    if max_duration:
        segs = split_long_segments(segs, max_duration)
    segs = enforce_min_duration(segs)

    blocks: list[str] = []
    index = 1
    for seg in segs:
        text = seg.text.strip()
        if not text:
            continue
        lines = wrap_text(text, max_chars) if max_chars and max_chars > 0 else [text]
        blocks.append(format_srt_block(index, seg.start, seg.end, "\n".join(lines)))
        index += 1

    if not blocks:
        return ""
    return "\n\n".join(blocks) + "\n"


# --------------------------------------------------------------------------- #
# Reading / shifting an existing .srt (from addsubtitles)
# --------------------------------------------------------------------------- #

_TIME_LINE_RE = re.compile(
    r"^\s*(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3}).*$"
)


def detect_srt_encoding(path: str | Path) -> str:
    """Detect a .srt file's encoding with no external dependencies.

    Returns a Python codec: ``utf-8-sig``, ``utf-16``, ``utf-8`` or ``cp1252``.
    """
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError:
        return "utf-8"

    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"

    try:
        raw.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        # Typical fallback for Windows-originated subtitles.
        return "cp1252"


def ffmpeg_charenc(enc: str) -> str:
    """Translate the Python codec to the name FFmpeg's ``charenc`` expects."""
    return {"utf-8-sig": "UTF-8", "utf-16": "UTF-16"}.get(enc, enc)


def shift_srt_file(
    in_srt: str | Path,
    offset_seconds: float,
    out_srt: str | Path,
    encoding: str = "utf-8",
) -> None:
    """Shift the SRT timings and renumber blocks, writing to ``out_srt``.

    Blocks that fall entirely before t=0 are discarded; a block that only starts
    before 0 has its start clamped to 0.
    """
    in_srt = Path(in_srt)
    out_srt = Path(out_srt)
    raw = in_srt.read_text(encoding=encoding, errors="replace")
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    blocks = [b for b in re.split(r"\n\s*\n", raw) if b.strip()]

    offset_ms = int(round(offset_seconds * 1000))
    out_blocks: list[str] = []
    new_idx = 1

    for block in blocks:
        lines = block.split("\n")
        if not lines:
            continue

        # Find the timing line.
        time_i = None
        for i, ln in enumerate(lines[:6]):
            if _TIME_LINE_RE.match(ln):
                time_i = i
                break
        if time_i is None:
            continue

        m = _TIME_LINE_RE.match(lines[time_i])
        assert m is not None
        start_ms = srt_time_to_ms(m.group(1)) + offset_ms
        end_ms = srt_time_to_ms(m.group(2)) + offset_ms

        if end_ms <= 0:
            continue

        start_ms = max(0, start_ms)
        end_ms = max(0, end_ms)
        if end_ms <= start_ms:
            continue

        lines[time_i] = f"{ms_to_srt_time(start_ms)} --> {ms_to_srt_time(end_ms)}"

        # Ensure the correct index.
        if lines[0].strip().isdigit():
            lines[0] = str(new_idx)
        else:
            lines.insert(0, str(new_idx))

        out_blocks.append("\n".join(lines).strip())
        new_idx += 1

    out_srt.write_text("\n\n".join(out_blocks) + "\n", encoding=encoding, errors="replace")


def first_cue_center_ms(srt_path: str | Path, encoding: str = "utf-8") -> int | None:
    """Return the midpoint (ms) of the first subtitle in the .srt.

    Useful to place a preview frame on a moment that actually shows text.
    ``None`` if no timing line is found.
    """
    srt_path = Path(srt_path)
    try:
        raw = srt_path.read_text(encoding=encoding, errors="replace")
    except OSError:
        return None
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    for ln in raw.split("\n"):
        m = _TIME_LINE_RE.match(ln)
        if m:
            return (srt_time_to_ms(m.group(1)) + srt_time_to_ms(m.group(2))) // 2
    return None
