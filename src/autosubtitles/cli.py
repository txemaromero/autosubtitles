"""Command-line interface for autosubtitles.

    python autosubtitles_cli.py VIDEO [-o OUTPUT] [options]
    autosubtitles VIDEO [-o OUTPUT] [options]      # after `pip install`

Transcribes the video's audio to an .srt and adds it back to the video (burnt
in or as a soft track). ``--srt-only`` stops after phase 1 (like *gensubtitles*).

Exit codes: 0 ok, 1 error, 2 invalid input, 3 FFmpeg missing, 130 Ctrl-C.
Errors are printed as a clean message to stderr, without a traceback.
"""

from __future__ import annotations

import argparse
import sys

from . import (
    BurnOptions,
    Cancelled,
    FFmpegNotFound,
    PipelineOptions,
    SrtFormatting,
    SubtitleStyle,
    TranscribeOptions,
    run_batch,
    run_pipeline,
)
from .transcribe import (
    DEFAULT_BEAM_SIZE,
    DEFAULT_DEVICE,
    DEFAULT_LANGUAGE,
    DEFAULT_MODEL,
    DEVICES,
    LANGUAGES,
    WHISPER_MODELS,
)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_INVALID = 2
EXIT_NO_FFMPEG = 3
EXIT_INTERRUPTED = 130


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="autosubtitles",
        description="Transcribe a video and add the subtitles in one step.",
    )
    parser.add_argument("videos", nargs="+", metavar="VIDEO",
                        help="input video file(s)")
    parser.add_argument("-o", "--output", metavar="OUTPUT",
                        help="output video path (single file only)")

    tr = parser.add_argument_group("transcription")
    tr.add_argument("--model", choices=WHISPER_MODELS, default=DEFAULT_MODEL,
                    help=f"whisper model (default: {DEFAULT_MODEL})")
    tr.add_argument("--language", default=DEFAULT_LANGUAGE, metavar="LANG",
                    help=f"language code or 'auto' (default: {DEFAULT_LANGUAGE}); "
                         f"known: {', '.join(LANGUAGES)}")
    tr.add_argument("--device", choices=DEVICES, default=DEFAULT_DEVICE,
                    help=f"compute device (default: {DEFAULT_DEVICE})")
    tr.add_argument("--beam-size", type=int, default=DEFAULT_BEAM_SIZE,
                    help=f"beam size (default: {DEFAULT_BEAM_SIZE})")
    tr.add_argument("--no-vad", dest="vad", action="store_false",
                    help="disable the VAD filter (do not skip silences)")

    fmt = parser.add_argument_group("formatting")
    fmt.add_argument("--max-chars", type=int, default=42,
                     help="max characters per subtitle line (default: 42)")
    fmt.add_argument("--max-duration", type=float, default=6.0,
                     help="max seconds a cue stays on screen (default: 6.0)")
    fmt.add_argument("--offset", type=float, default=0.0,
                     help="shift all subtitles by N seconds (default: 0.0)")

    add = parser.add_argument_group("adding")
    add.add_argument("--mode", choices=["burn", "soft"], default="burn",
                     help="burn subtitles into the image or embed a soft track "
                          "(default: burn)")
    add.add_argument("--vcodec", default="libx264",
                     help="video encoder for burn mode (default: libx264)")
    add.add_argument("--preset", default="medium",
                     help="encoder preset for burn mode (default: medium)")
    add.add_argument("--crf", type=int, default=18,
                     help="constant quality (CRF/CQ) for burn mode (default: 18)")
    add.add_argument("--acodec", default="copy",
                     help="audio codec (default: copy)")
    add.add_argument("--abitrate", default="192k",
                     help="audio bitrate when re-encoding audio (default: 192k)")
    add.add_argument("--soft-language", default="eng", metavar="LANG",
                     help="soft-track language tag (default: eng)")
    add.add_argument("--overwrite", action="store_true",
                     help="overwrite the output if it exists")

    style = parser.add_argument_group("style (burn mode)")
    style.add_argument("--font", default=None, help="font name")
    style.add_argument("--fontsize", type=int, default=21, help="font size (default: 21)")
    style.add_argument("--color", default="#FFFFFF", help="text colour #RRGGBB")
    style.add_argument("--outline-color", default="#000000", help="outline colour #RRGGBB")
    style.add_argument("--outline", type=float, default=2.0, help="outline width")
    style.add_argument("--shadow", type=float, default=1.0, help="shadow depth")
    style.add_argument("--align", type=int, default=2, help="alignment 1-9 (default: 2)")
    style.add_argument("--margin-v", type=int, default=15, help="vertical margin")

    out = parser.add_argument_group("output")
    out.add_argument("--srt", metavar="PATH", help="intermediate .srt path")
    out.add_argument("--srt-only", action="store_true",
                     help="stop after transcription (produce only the .srt)")
    out.add_argument("--no-keep-srt", dest="keep_srt", action="store_false",
                     help="delete the intermediate .srt after burning")
    out.add_argument("--no-progress", dest="progress", action="store_false",
                     help="do not print a progress percentage")
    out.add_argument("--batch", action="store_true",
                     help="overlap transcription and burning across multiple files")

    return parser


def _options_from_args(args: argparse.Namespace) -> PipelineOptions:
    style = SubtitleStyle(
        font=args.font, fontsize=args.fontsize, color=args.color,
        outline_color=args.outline_color, outline=args.outline,
        shadow=args.shadow, align=args.align, margin_v=args.margin_v,
    )
    return PipelineOptions(
        transcribe=TranscribeOptions(
            model=args.model, language=args.language, device=args.device,
            vad=args.vad, beam_size=args.beam_size,
        ),
        formatting=SrtFormatting(
            max_chars=args.max_chars, max_duration=args.max_duration,
            offset=args.offset,
        ),
        burn=BurnOptions(
            mode=args.mode, style=style, offset=args.offset,
            vcodec=args.vcodec, preset=args.preset, crf=args.crf,
            acodec=args.acodec, abitrate=args.abitrate,
            soft_language=args.soft_language, overwrite=args.overwrite,
        ),
        keep_srt=args.keep_srt,
    )


def _make_progress(enabled: bool):
    """Return a progress callback that prints a percentage to stderr, or a no-op."""
    if not enabled:
        return lambda _f: None
    state = {"last": -1}

    def cb(fraction: float) -> None:
        pct = int(max(0.0, min(1.0, fraction)) * 100)
        if pct != state["last"]:
            state["last"] = pct
            print(f"\r{pct:3d}%", end="", file=sys.stderr, flush=True)
            if pct >= 100:
                print("", file=sys.stderr, flush=True)

    return cb


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.output and len(args.videos) > 1:
        parser.error("-o/--output cannot be used with multiple input videos")

    options = _options_from_args(args)
    log = print
    progress = _make_progress(args.progress)

    try:
        if len(args.videos) > 1 and args.batch and not args.srt_only:
            results = run_batch(args.videos, options=options, log=log)
            failures = sum(1 for r in results if r.output_video is None)
            if failures:
                print(f"{failures} of {len(results)} file(s) failed.",
                      file=sys.stderr)
                return EXIT_ERROR
            return EXIT_OK

        # One or more files processed sequentially (or --srt-only).
        for video in args.videos:
            result = run_pipeline(
                video, args.output,
                options=options, srt_path=args.srt, srt_only=args.srt_only,
                log=log, progress=progress,
            )
            if result.output_video:
                print(f"Done: {result.output_video}  ({result.num_cues} cues)")
            else:
                print(f"Done: {result.srt_path}  ({result.num_cues} cues)")
        return EXIT_OK

    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return EXIT_INTERRUPTED
    except Cancelled:
        print("Cancelled.", file=sys.stderr)
        return EXIT_INTERRUPTED
    except FFmpegNotFound as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_NO_FFMPEG
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_INVALID
    except Exception as exc:  # noqa: BLE001 — clean message, no traceback
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
