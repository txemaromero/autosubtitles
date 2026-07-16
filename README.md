# autosubtitles

One step from a **video with audio and no subtitles** to a **subtitled video**:

```
 video (audio, no subs)                                    subtitled video
        │                                                         ▲
        │  ┌─────────────── autosubtitles ───────────────┐        │
        └─▶│  Phase 1: transcribe          Phase 2: add   │───────┘
           │  FFmpeg extracts audio        FFmpeg burns   │
           │  faster-whisper → .srt   ───▶ or embeds .srt │
           │            (reviewable .srt in between)      │
           └──────────────────────────────────────────────┘
```

It unifies two sibling projects and reuses their proven code instead of
duplicating it:

- **[gensubtitles](https://github.com/txemaromero/gensubtitles)** — generates a
  `.srt` from a video's audio (FFmpeg + faster-whisper).
- **[addsubtitles](https://github.com/txemaromero/addsubtitles)** — adds a `.srt`
  to a video with FFmpeg, either *burnt in* (re-encoded) or as a *soft* track.

`autosubtitles` runs both phases in series, keeping the intermediate `.srt` so
you can review it.

## Requirements

- **Python 3.10+**
- **FFmpeg and ffprobe** on the `PATH`
- **faster-whisper** (`pip install -r requirements.txt`) — only needed to
  transcribe; importing the package and running the tests does not require it.
- **tkinter** for the GUI (bundled with Python on Windows/macOS; on Linux you
  may need `sudo apt install python3-tk`).

### Installing FFmpeg

| Platform | Command |
|----------|---------|
| Windows  | `winget install Gyan.FFmpeg` |
| macOS    | `brew install ffmpeg` |
| Linux    | `sudo apt install ffmpeg` (or your distro's package manager) |

Then either just install the dependency to run in place:

```bash
pip install -r requirements.txt
python autosubtitles_cli.py charla.mp4
```

…or install the package itself (`src/` layout), which also adds the
`autosubtitles` / `autosubtitles-gui` console commands:

```bash
pip install -e .        # editable install; drop -e for a regular one
autosubtitles charla.mp4
autosubtitles-gui
```

Both the launchers (`autosubtitles_cli.py` / `autosubtitles_gui.py`) and the
tests add `src/` to the path themselves, so they work without installing; only a
bare `import autosubtitles` from outside the project needs the install above.

## Usage

### Python API

```python
from autosubtitles import run_pipeline

# charla.mp4  ->  charla.subtitled.mp4 + charla.subtitled.srt
run_pipeline("charla.mp4")
```

With options:

```python
from autosubtitles import (
    run_pipeline, PipelineOptions, TranscribeOptions, SrtFormatting,
    BurnOptions, SubtitleStyle,
)

opts = PipelineOptions(
    transcribe=TranscribeOptions(model="medium", language="es"),
    formatting=SrtFormatting(max_chars=42, max_duration=6.0),
    burn=BurnOptions(mode="soft", soft_language="spa"),
    keep_srt=True,
)
result = run_pipeline("charla.mp4", "charla.subs.mp4", options=opts)
print(result.output_video, result.srt_path, result.num_cues)
```

### CLI

```bash
# Burn subtitles into the image (re-encode)
python autosubtitles_cli.py charla.mp4

# Soft, selectable track (no re-encode), Spanish tag
python autosubtitles_cli.py charla.mp4 --mode soft --soft-language spa

# Only transcribe (like gensubtitles)
python autosubtitles_cli.py charla.mp4 --srt-only

# Several files, overlapping transcription and burning across files
python autosubtitles_cli.py a.mp4 b.mp4 c.mp4 --batch
```

Argument groups: **transcription** (`--model`, `--language`, `--device`,
`--no-vad`, `--beam-size`), **formatting** (`--max-chars`, `--max-duration`,
`--offset`), **adding** (`--mode burn|soft`, `--vcodec`, `--preset`, `--crf`,
`--acodec`, `--abitrate`, `--soft-language`, `--overwrite`), **style** (`--font`,
`--fontsize`, `--color`, `--outline-color`, `--outline`, `--shadow`, `--align`,
`--margin-v`) and **output** (`--srt`, `--srt-only`, `--no-keep-srt`,
`--no-progress`, `--batch`).

Exit codes: `0` ok · `1` error · `2` invalid input · `3` FFmpeg missing ·
`130` Ctrl-C.

### GUI

```bash
python autosubtitles_gui.py
```

![The autosubtitles GUI mid-run: Files section with ffprobe info, the three
numbered blocks (Transcription, Formatting, Add to video), burn style controls,
a combined progress bar at 62% and a live log.](docs/screenshot.png)

A single window with a Files section (ffprobe info: resolution, duration, fps,
whether it has audio) and three numbered blocks — **1 · Transcription**,
**2 · Formatting**, **3 · Add to video** (burn/soft radios enabling their
options) — plus Process / Cancel / Open-folder buttons, a real combined progress
bar and a log panel. The bar weights transcription at ~0.85 and adding at ~0.15.
Settings are remembered in `settings.json` (`%APPDATA%\autosubtitles_gui` on
Windows, `~/autosubtitles_gui` elsewhere).

## Input and output files

Given an input `charla.mp4`, a default run produces:

| File | Kind | Description |
|------|------|-------------|
| `charla.mp4` | **input** | Source video. Must have an **audio track** (checked with ffprobe before starting; a clear error is raised otherwise). Any container FFmpeg can read works: `.mp4`, `.mkv`, `.mov`, `.avi`, `.webm`, `.m4v`, `.flv`, `.wmv`. Never modified. |
| `srt/charla.subtitled.srt` | **intermediate** | The transcribed subtitles (SubRip, UTF-8), written into an `srt/` subfolder (see the note below). **Kept by default** so you can review/fix the text before—or instead of—burning. Remove it with `--no-keep-srt`; change its path with `--srt`. |
| `charla.subtitled.mp4` | **output** | The subtitled video from phase 2. Same container as the input by default. **Never equal to the input** (validated). |

Naming and paths:

- **Defaults:** output = `<stem>.subtitled<ext>` beside the input; srt =
  `srt/<stem>.subtitled.srt` in an `srt/` subfolder.
- **Override:** CLI `-o/--output PATH` (single file) and `--srt PATH`; API
  `run_pipeline(video, output, srt_path=...)`.
- **`--srt-only`:** stops after phase 1 and writes only the `.srt` (no output
  video) — equivalent to *gensubtitles*.

> **Why the `srt/` subfolder?** Media players (VLC, mpv, …) auto-load any `.srt`
> sitting next to a video whose name it shares — and they scan the `subs/` and
> `subtitles/` subfolders too. If the intermediate `charla.subtitled.srt` sat
> beside the videos, the player would paint it onto the *untouched input*
> (`charla.mp4` — same prefix) and stack it on top of the *already-burned output*
> (`charla.subtitled.mp4` — same name), showing **double subtitles**. The `srt/`
> folder is scanned by neither player, so this can't happen. The file on disk is
> always correct: the input keeps no subtitles and the burned output has exactly
> one copy.

How the subtitles end up in the output video depends on the mode:

| Mode | What the output contains | Subtitle codec |
|------|--------------------------|----------------|
| `burn` (default) | Subtitles painted into the pixels; video re-encoded | — (drawn by libass) |
| `soft` | A selectable subtitle track muxed in; video/audio copied | `mov_text` for `.mp4`, `srt` for `.mkv` and other containers |

See [Burn vs. soft](#burn-vs-soft) for the full trade-off.

Example — the end-to-end run used to validate the tool:

```text
Rocketship.X-M.1950 - Trim.mp4                   input  (720p, 5m10s, has audio)
 ├─ srt/Rocketship.X-M.1950 - Trim.subtitled.srt   intermediate (54 cues, UTF-8)
 └─ Rocketship.X-M.1950 - Trim.subtitled.mp4       output (h264 + aac, subtitles burnt in)
```

> Generated media (`*.mp4`, `*.mkv`, `*.srt`, `*.wav`, …) is listed in
> `.gitignore`, so test videos and outputs are never committed.

## Source files

| Path | Purpose |
|------|---------|
| `src/autosubtitles/__init__.py` | Public API re-exports |
| `src/autosubtitles/ffmpeg_utils.py` | Locate ffmpeg/ffprobe, probe a video, encoders, quality flags |
| `src/autosubtitles/srt_utils.py` | Pure SRT helpers: build, read, shift, wrap, split |
| `src/autosubtitles/transcribe.py` | Phase 1: audio extraction + faster-whisper → `Segment[]` |
| `src/autosubtitles/burn.py` | Phase 2: `build_ffmpeg_cmd` + run (burn / soft) |
| `src/autosubtitles/pipeline.py` | Orchestrator for the two phases + `--batch` |
| `src/autosubtitles/cli.py` | Command-line interface (`main`) |
| `src/autosubtitles/gui.py` | Tkinter GUI (`main`) |
| `autosubtitles_cli.py` | Thin launcher → `autosubtitles.cli:main` |
| `autosubtitles_gui.py` | Thin launcher → `autosubtitles.gui:main` |
| `pyproject.toml` | Packaging + console entry points |
| `tests/test_autosubtitles.py` | Unit tests (no FFmpeg / whisper / window) |

## Why the two phases run in series

Transcription and re-encoding of a **single** video are **not** overlapped, on
purpose:

1. **Real data dependency.** FFmpeg's `subtitles` filter (libass) opens and
   parses the *entire* `.srt` at filter init, before the first frame is
   rendered. You cannot stream the `.srt` as it is transcribed.
2. **Almost nothing to gain.** Measured on 60 s at 720p: the soft mux takes
   0.20 s and audio extraction 0.19 s, against *minutes* of transcription. In
   soft mode phase 2 is ~0.3 % of the total time — overlapping it optimises
   noise.
3. **In burn mode they fight for the same hardware.** With whisper and x264 both
   on the CPU, overlapping just splits cores (gain ≈ 0). It would only pay off
   with disjoint hardware (whisper on CUDA + x264 on CPU, or whisper on CPU +
   NVENC), and even then the ceiling is `min(T1, T2)`.
4. **The intermediate `.srt` is a feature, not waste.** ASR makes mistakes;
   being able to review and fix the `.srt` before an expensive, irreversible
   re-encode is exactly why the two original projects are separate. An
   overlapped pipeline would burn unreviewed text.

Where parallelism **is** used:

- **`--batch` (across files):** while video *N* is being burnt, video *N+1* is
  already being transcribed — a lossless overlap through a bounded
  `queue.Queue(maxsize=1)`.
- **Inside phase 1:** `BatchedInferencePipeline` is used when the installed
  faster-whisper supports it (with a runtime fallback to `WhisperModel`), which
  helps far more than any cross-phase overlap.

## Burn vs. soft

| | **Burn in** | **Soft (embed track)** |
|---|---|---|
| Subtitles are | painted into the pixels | a selectable track |
| Re-encodes video | yes (slow, quality loss) | no (fast, `-c copy`) |
| Can be turned off | no | yes, in the player |
| Styling | full ASS style control | up to the player |
| Works everywhere | yes (any player/site) | needs player/container support |
| Subtitle codec | — | `mov_text` for `.mp4`, `srt` for `.mkv`/others |

Use **burn** for hard-coded captions that display anywhere; use **soft** for a
fast, reversible track the viewer can toggle.

## Development

The unit tests need neither FFmpeg nor faster-whisper and never open a window:

```bash
python -m unittest discover -s tests -v
```

They cover the pure SRT/time helpers, `ass_color_from_hex` (ASS is BGR, so
`#FF0000` → `&H000000FF`), `build_force_style`, `detect_srt_encoding`,
`shift_srt_file`, `video_quality_args`, the pure `build_ffmpeg_cmd` in both
modes, and the full pipeline chaining (with `transcribe_video`/`run_burn`
stubbed) — verifying the combined progress is monotonic and ends at 1.0.
