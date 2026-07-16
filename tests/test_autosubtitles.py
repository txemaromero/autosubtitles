"""Unit tests for autosubtitles.

These tests need neither FFmpeg nor faster-whisper, and they never open a
Tkinter window. ``build_ffmpeg_cmd`` is exercised as a pure function (it falls
back to the literal ``"ffmpeg"`` when the binary is absent), and the full
pipeline is exercised with ``transcribe_video`` and ``run_burn`` monkeypatched.

Run with:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

# Make the package importable from the src/ layout without installing it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autosubtitles import pipeline
from autosubtitles.burn import (
    BurnOptions,
    SubtitleStyle,
    ass_color_from_hex,
    build_ffmpeg_cmd,
    build_force_style,
)
from autosubtitles.pipeline import PipelineOptions
from autosubtitles.srt_utils import (
    Segment,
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


# --------------------------------------------------------------------------- #
# Time conversion
# --------------------------------------------------------------------------- #

class TestTimeConversion(unittest.TestCase):
    def test_seconds_to_srt_time(self) -> None:
        self.assertEqual(seconds_to_srt_time(0), "00:00:00,000")
        self.assertEqual(seconds_to_srt_time(61.234), "00:01:01,234")
        self.assertEqual(seconds_to_srt_time(3661.001), "01:01:01,001")

    def test_seconds_negative_clamped(self) -> None:
        self.assertEqual(seconds_to_srt_time(-5), "00:00:00,000")

    def test_seconds_roundtrip(self) -> None:
        for value in (0.0, 1.5, 61.234, 3661.001, 7325.9):
            self.assertAlmostEqual(
                srt_time_to_seconds(seconds_to_srt_time(value)), value, places=3)

    def test_srt_time_accepts_dot(self) -> None:
        self.assertAlmostEqual(srt_time_to_seconds("00:00:02.500"), 2.5)

    def test_srt_time_invalid(self) -> None:
        with self.assertRaises(ValueError):
            srt_time_to_seconds("not a time")

    def test_ms_roundtrip(self) -> None:
        for t in ("00:00:00,000", "01:02:03,004", "23:59:59,999"):
            self.assertEqual(ms_to_srt_time(srt_time_to_ms(t)), t)

    def test_ms_negative_clamped(self) -> None:
        self.assertEqual(ms_to_srt_time(-5), "00:00:00,000")


# --------------------------------------------------------------------------- #
# Text wrapping
# --------------------------------------------------------------------------- #

class TestWrapText(unittest.TestCase):
    def test_short_text_single_line(self) -> None:
        self.assertEqual(wrap_text("hello world", 42), ["hello world"])

    def test_empty(self) -> None:
        self.assertEqual(wrap_text("   ", 42), [])

    def test_wraps_on_word_boundaries(self) -> None:
        text = "the quick brown fox jumps over the lazy dog"
        lines = wrap_text(text, 20)
        for line in lines:
            self.assertLessEqual(len(line), 20)
        self.assertEqual(" ".join(lines).split(), text.split())

    def test_long_word_kept_whole(self) -> None:
        lines = wrap_text("supercalifragilisticexpialidocious ok", 10)
        self.assertEqual(lines[0], "supercalifragilisticexpialidocious")
        self.assertEqual(lines[1], "ok")

    def test_disabled_wrapping(self) -> None:
        self.assertEqual(wrap_text("a b c d e", 0), ["a b c d e"])


# --------------------------------------------------------------------------- #
# Segment shaping
# --------------------------------------------------------------------------- #

class TestSplitLongSegments(unittest.TestCase):
    def test_short_segment_untouched(self) -> None:
        segs = [Segment(0.0, 3.0, "short one here")]
        self.assertEqual(split_long_segments(segs, 6.0), segs)

    def test_splits_by_duration(self) -> None:
        segs = [Segment(0.0, 12.0, "one two three four five six")]
        out = split_long_segments(segs, 6.0)
        self.assertEqual(len(out), 2)
        self.assertAlmostEqual(out[0].end, 6.0)
        self.assertAlmostEqual(out[1].start, 6.0)
        self.assertEqual(
            (out[0].text + " " + out[1].text).split(),
            "one two three four five six".split())

    def test_single_word_not_split(self) -> None:
        segs = [Segment(0.0, 20.0, "word")]
        self.assertEqual(split_long_segments(segs, 5.0), segs)

    def test_disabled(self) -> None:
        segs = [Segment(0.0, 100.0, "a b c d")]
        self.assertEqual(split_long_segments(segs, 0), segs)


class TestApplyOffset(unittest.TestCase):
    def test_positive_offset(self) -> None:
        out = apply_offset([Segment(1.0, 2.0, "x")], 0.5)
        self.assertAlmostEqual(out[0].start, 1.5)
        self.assertAlmostEqual(out[0].end, 2.5)

    def test_negative_offset_clamped_at_zero(self) -> None:
        out = apply_offset([Segment(0.2, 1.0, "x")], -1.0)
        self.assertAlmostEqual(out[0].start, 0.0)
        self.assertGreaterEqual(out[0].end, out[0].start)

    def test_zero_offset_copies(self) -> None:
        original = [Segment(1.0, 2.0, "x")]
        out = apply_offset(original, 0.0)
        self.assertEqual(out[0].start, original[0].start)
        self.assertIsNot(out[0], original[0])


class TestBuildSrt(unittest.TestCase):
    def test_basic_document(self) -> None:
        segs = [Segment(0.0, 2.0, "Hello world"), Segment(2.0, 4.0, "Second cue")]
        srt = build_srt(segs, max_chars=42, max_duration=6.0, offset=0.0)
        expected = (
            "1\n00:00:00,000 --> 00:00:02,000\nHello world\n\n"
            "2\n00:00:02,000 --> 00:00:04,000\nSecond cue\n")
        self.assertEqual(srt, expected)

    def test_skips_empty_and_renumbers(self) -> None:
        segs = [Segment(0.0, 1.0, "  "), Segment(1.0, 2.0, "real")]
        srt = build_srt(segs, max_chars=42, max_duration=6.0)
        self.assertIn("1\n00:00:01,000 --> 00:00:02,000\nreal", srt)
        self.assertNotIn("2\n", srt)

    def test_empty_input_returns_empty_string(self) -> None:
        self.assertEqual(build_srt([], max_chars=42, max_duration=6.0), "")

    def test_offset_applied_once(self) -> None:
        srt = build_srt([Segment(0.0, 1.0, "hi")], max_chars=42,
                        max_duration=6.0, offset=1.0)
        self.assertIn("00:00:01,000 --> 00:00:02,000", srt)


# --------------------------------------------------------------------------- #
# ASS style helpers
# --------------------------------------------------------------------------- #

class TestAssColor(unittest.TestCase):
    def test_white_and_black(self) -> None:
        self.assertEqual(ass_color_from_hex("#FFFFFF"), "&H00FFFFFF")
        self.assertEqual(ass_color_from_hex("#000000"), "&H00000000")

    def test_bgr_order(self) -> None:
        # ASS is BGR: pure red -> B=00 G=00 R=FF
        self.assertEqual(ass_color_from_hex("#FF0000"), "&H000000FF")
        self.assertEqual(ass_color_from_hex("#00FF00"), "&H0000FF00")
        self.assertEqual(ass_color_from_hex("#0000FF"), "&H00FF0000")

    def test_without_hash(self) -> None:
        self.assertEqual(ass_color_from_hex("FFFFFF"), "&H00FFFFFF")

    def test_invalid_raises(self) -> None:
        for bad in ("#FFF", "#GGGGGG", "12345", ""):
            with self.assertRaises(ValueError):
                ass_color_from_hex(bad)


class TestForceStyle(unittest.TestCase):
    def test_includes_requested_fields(self) -> None:
        style = build_force_style(
            font="Arial", fontsize=21, color="#FFFFFF", outline_color="#000000",
            outline=2, shadow=1, align=2, margin_v=15, margin_l=None, margin_r=None)
        parts = style.split(",")
        self.assertIn("Fontname=Arial", parts)
        self.assertIn("Fontsize=21", parts)
        self.assertIn("PrimaryColour=&H00FFFFFF", parts)
        self.assertIn("OutlineColour=&H00000000", parts)
        self.assertIn("BorderStyle=1", parts)
        self.assertIn("Alignment=2", parts)
        self.assertIn("MarginV=15", parts)

    def test_omits_empty_fields(self) -> None:
        style = build_force_style(
            font=None, fontsize=None, color=None, outline_color=None,
            outline=None, shadow=None, align=None, margin_v=None,
            margin_l=None, margin_r=None)
        self.assertEqual(style, "BorderStyle=1")


# --------------------------------------------------------------------------- #
# Encoding detection and shifting
# --------------------------------------------------------------------------- #

class TestDetectEncoding(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _write(self, data: bytes) -> Path:
        p = Path(self.tmp.name) / "s.srt"
        p.write_bytes(data)
        return p

    def test_plain_utf8(self) -> None:
        p = self._write("Crème brûlée".encode("utf-8"))
        self.assertEqual(detect_srt_encoding(p), "utf-8")

    def test_utf8_bom(self) -> None:
        p = self._write(b"\xef\xbb\xbf1\n00:00:01,000 --> 00:00:02,000\nHello\n")
        self.assertEqual(detect_srt_encoding(p), "utf-8-sig")

    def test_utf16_bom(self) -> None:
        p = self._write("1\nHello".encode("utf-16"))
        self.assertEqual(detect_srt_encoding(p), "utf-16")

    def test_cp1252_fallback(self) -> None:
        p = self._write("caf\xe9".encode("cp1252"))
        self.assertEqual(detect_srt_encoding(p), "cp1252")


class TestShiftSrt(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def _shift(self, content: str, offset: float) -> str:
        src = self.dir / "in.srt"
        dst = self.dir / "out.srt"
        src.write_text(content, encoding="utf-8")
        shift_srt_file(src, offset, dst, encoding="utf-8")
        return dst.read_text(encoding="utf-8")

    def test_positive_shift(self) -> None:
        out = self._shift("1\n00:00:01,000 --> 00:00:02,000\nHello\n", 1.0)
        self.assertIn("00:00:02,000 --> 00:00:03,000", out)
        self.assertIn("Hello", out)

    def test_block_fully_before_zero_is_dropped(self) -> None:
        out = self._shift("1\n00:00:00,500 --> 00:00:01,000\nHello\n", -2.0)
        self.assertNotIn("Hello", out)

    def test_renumbering_after_drop(self) -> None:
        content = (
            "1\n00:00:00,500 --> 00:00:01,000\nOne\n\n"
            "2\n00:00:05,000 --> 00:00:06,000\nTwo\n")
        out = self._shift(content, -2.0)
        self.assertNotIn("One", out)
        self.assertIn("Two", out)
        self.assertTrue(out.lstrip().startswith("1"))

    def test_partial_block_clamped_to_zero(self) -> None:
        out = self._shift("1\n00:00:01,000 --> 00:00:03,000\nHello\n", -1.5)
        self.assertIn("00:00:00,000 --> 00:00:01,500", out)


# --------------------------------------------------------------------------- #
# Quality args
# --------------------------------------------------------------------------- #

class TestVideoQualityArgs(unittest.TestCase):
    def setUp(self) -> None:
        from autosubtitles import video_quality_args
        self.f = video_quality_args

    def test_software_uses_crf(self) -> None:
        self.assertEqual(self.f("libx264", 18), ["-crf", "18"])
        self.assertEqual(self.f("libx265", 20), ["-crf", "20"])

    def test_nvenc_uses_cq(self) -> None:
        self.assertEqual(self.f("h264_nvenc", 23), ["-cq", "23"])

    def test_qsv_uses_global_quality(self) -> None:
        self.assertEqual(self.f("h264_qsv", 25), ["-global_quality", "25"])

    def test_videotoolbox_uses_qv(self) -> None:
        self.assertEqual(self.f("h264_videotoolbox", 30), ["-q:v", "30"])

    def test_unknown_defaults_to_crf(self) -> None:
        self.assertEqual(self.f("libvpx-vp9", 31), ["-crf", "31"])


# --------------------------------------------------------------------------- #
# build_ffmpeg_cmd (pure — no FFmpeg needed)
# --------------------------------------------------------------------------- #

class TestBuildFfmpegCmd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.video = self.dir / "in.mp4"
        self.video.write_bytes(b"\x00")
        self.srt = self.dir / "in.srt"
        self.srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nHi\n", encoding="utf-8")

    def test_soft_mp4_uses_mov_text(self) -> None:
        out = self.dir / "out.mp4"
        opts = BurnOptions(mode="soft", soft_language="spa")
        cmd, temp_dir = build_ffmpeg_cmd(self.video, self.srt, out, opts)
        self.assertIsNone(temp_dir)
        self.assertIn("-c:s", cmd)
        self.assertEqual(cmd[cmd.index("-c:s") + 1], "mov_text")
        self.assertIn("language=spa", cmd)
        self.assertEqual(cmd[-1], str(out))

    def test_soft_mkv_uses_srt(self) -> None:
        out = self.dir / "out.mkv"
        cmd, _ = build_ffmpeg_cmd(self.video, self.srt, out, BurnOptions(mode="soft"))
        self.assertEqual(cmd[cmd.index("-c:s") + 1], "srt")

    def test_burn_builds_subtitles_filter(self) -> None:
        out = self.dir / "out.mp4"
        opts = BurnOptions(mode="burn", style=SubtitleStyle(), vcodec="libx264", crf=18)
        cmd, temp_dir = build_ffmpeg_cmd(self.video, self.srt, out, opts)
        self.assertIsNone(temp_dir)  # no offset -> no temp shift dir
        self.assertIn("-vf", cmd)
        vf = cmd[cmd.index("-vf") + 1]
        self.assertIn("subtitles=filename=", vf)
        self.assertIn("force_style=", vf)
        self.assertIn("-crf", cmd)
        self.assertEqual(cmd[cmd.index("-crf") + 1], "18")
        self.assertEqual(cmd[-1], str(out))

    def test_burn_with_offset_returns_live_temp_dir(self) -> None:
        out = self.dir / "out.mp4"
        opts = BurnOptions(mode="burn", offset=2.0)
        cmd, temp_dir = build_ffmpeg_cmd(self.video, self.srt, out, opts)
        self.assertIsNotNone(temp_dir)
        # The shifted .srt referenced by the filter must exist while temp_dir lives.
        self.assertTrue(Path(temp_dir.name).exists())
        temp_dir.cleanup()

    def test_gpu_encoder_uses_cq_not_crf(self) -> None:
        out = self.dir / "out.mp4"
        opts = BurnOptions(mode="burn", vcodec="h264_nvenc", crf=23)
        cmd, _ = build_ffmpeg_cmd(self.video, self.srt, out, opts)
        self.assertIn("-cq", cmd)
        self.assertNotIn("-crf", cmd)


# --------------------------------------------------------------------------- #
# Full pipeline with transcribe_video / run_burn monkeypatched
# --------------------------------------------------------------------------- #

class TestPipelineChaining(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.video = self.dir / "clip.mp4"
        self.video.write_bytes(b"\x00")

    def _run(self, **kwargs):
        segments = [Segment(0.0, 1.0, "Hello"), Segment(1.0, 2.0, "world")]
        fractions: list[float] = []

        def fake_transcribe(video, options, *, total_duration=None, log=None,
                            progress=None, cancel=None, proc_holder=None):
            if progress:
                progress(0.5)
                progress(1.0)
            return segments

        def fake_run_burn(video, srt, out, options, *, log=None, progress=None,
                          cancel=None, proc_holder=None):
            if progress:
                progress(0.5)
                progress(1.0)
            Path(out).write_bytes(b"\x00")
            return str(out)

        with mock.patch.object(pipeline.transcribe, "transcribe_video", fake_transcribe), \
             mock.patch.object(pipeline.burn, "run_burn", fake_run_burn), \
             mock.patch.object(pipeline, "which_ffmpeg", lambda: "ffmpeg"), \
             mock.patch.object(pipeline, "which_ffprobe", lambda: "ffprobe"), \
             mock.patch.object(pipeline, "probe_video_info",
                               lambda p: {"has_audio": True, "duration": 2.0}):
            result = pipeline.run_pipeline(
                self.video, progress=fractions.append, **kwargs)
        return result, fractions

    def test_chaining_writes_srt_and_output(self) -> None:
        result, _ = self._run()
        self.assertTrue(result.srt_path.exists())
        self.assertEqual(result.num_cues, 2)
        self.assertTrue(result.output_video.exists())
        self.assertEqual(result.output_video.name, "clip.subtitled.mp4")

    def test_combined_progress_monotonic_ending_at_one(self) -> None:
        _, fractions = self._run()
        self.assertTrue(fractions)
        for a, b in zip(fractions, fractions[1:]):
            self.assertLessEqual(a, b + 1e-9, f"progress went backwards: {fractions}")
        self.assertAlmostEqual(fractions[-1], 1.0)
        # Phase 1 stays within its 0.85 weight.
        self.assertLessEqual(max(f for f in fractions if f <= 0.85 + 1e-9), 0.85 + 1e-9)

    def test_srt_only_stops_after_phase_one(self) -> None:
        result, fractions = self._run(srt_only=True)
        self.assertIsNone(result.output_video)
        self.assertTrue(result.srt_path.exists())
        self.assertAlmostEqual(fractions[-1], 1.0)

    def test_output_equal_to_input_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._run(output=self.video)

    def test_no_keep_srt_removes_intermediate(self) -> None:
        opts = PipelineOptions(keep_srt=False)
        result, _ = self._run(options=opts)
        self.assertIsNone(result.srt_path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
