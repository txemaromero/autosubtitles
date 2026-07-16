"""autosubtitles — Tkinter GUI for the one-step video → subtitled video flow.

A single window in the spirit of the two sibling apps: a Files section (with
ffprobe info: resolution, duration, fps, whether it has audio), three numbered
blocks — 1 · Transcription, 2 · Formatting, 3 · Add to video (burn/soft radios
that enable/disable their options) — plus Process/Cancel/Open-folder buttons, a
real combined progress bar and a log panel.

The heavy work runs on a background thread and talks to the UI through a
``queue.Queue`` polled with ``after(100, ...)``, so the window never freezes. The
combined progress bar weights transcription at ~0.85 and adding at ~0.15.

Importing this module never opens a window: the ``App`` is only created by
:func:`main`, which is called under the ``if __name__ == "__main__"`` guard (or
by the ``autosubtitles-gui`` console entry point).
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

from . import (
    BurnOptions,
    Cancelled,
    PipelineOptions,
    SrtFormatting,
    SubtitleStyle,
    TranscribeOptions,
    available_video_encoders,
    ffmpeg_install_hint,
    probe_video_info,
    run_pipeline,
    which_ffmpeg,
    which_ffprobe,
)
from .burn import _kill_proc
from .transcribe import (
    DEFAULT_DEVICE,
    DEFAULT_LANGUAGE,
    DEFAULT_MODEL,
    DEVICES,
    LANGUAGES,
    WHISPER_MODELS,
)

APP_NAME = "autosubtitles_gui"


def config_dir() -> Path:
    """Directory where settings.json lives.

    Windows: ``%APPDATA%\\autosubtitles_gui``. Others: ``~/autosubtitles_gui``.
    """
    if sys.platform.startswith("win"):
        base = os.environ.get("APPDATA") or str(Path.home())
        return Path(base) / APP_NAME
    return Path.home() / APP_NAME


def config_file() -> Path:
    return config_dir() / "settings.json"


def load_settings() -> dict:
    try:
        with open(config_file(), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(settings: dict) -> None:
    try:
        config_dir().mkdir(parents=True, exist_ok=True)
        with open(config_file(), "w", encoding="utf-8") as fh:
            json.dump(settings, fh, indent=2, ensure_ascii=False)
    except OSError:
        pass  # never crash over a settings write


def _fmt_duration(seconds: float) -> str:
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


class App(tk.Tk):
    """The single application window."""

    def __init__(self) -> None:
        super().__init__()
        self.title("autosubtitles — video to subtitled video")
        self.minsize(820, 760)

        self.settings = load_settings()
        self.msg_queue: "queue.Queue[tuple]" = queue.Queue()
        self.worker_thread: threading.Thread | None = None
        self.cancel_event = threading.Event()
        self.proc_holder: list = []
        self.last_output: Path | None = None
        self.video_duration: float | None = None

        # Available encoders, with a fallback if the saved one is gone (trap 9).
        self._venc_choices = available_video_encoders()

        self._init_vars()
        self._build_ui()
        self._check_ffmpeg_on_start()
        self.after(100, self._poll_queue)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # -- state ----------------------------------------------------------- #
    def _init_vars(self) -> None:
        s = self.settings
        self.var_video = tk.StringVar()
        self.var_output = tk.StringVar()

        # 1 · transcription
        self.var_model = tk.StringVar(value=s.get("model", DEFAULT_MODEL))
        self.var_language = tk.StringVar(value=s.get("language", DEFAULT_LANGUAGE))
        self.var_device = tk.StringVar(value=s.get("device", DEFAULT_DEVICE))
        self.var_vad = tk.BooleanVar(value=s.get("vad", True))

        # 2 · formatting
        self.var_max_chars = tk.StringVar(value=str(s.get("max_chars", 42)))
        self.var_max_duration = tk.StringVar(value=str(s.get("max_duration", 6.0)))
        self.var_offset = tk.StringVar(value=str(s.get("offset", 0.0)))

        # 3 · add to video
        self.var_mode = tk.StringVar(value=s.get("mode", "burn"))
        self.var_soft_lang = tk.StringVar(value=s.get("soft_language", "eng"))
        self.var_overwrite = tk.BooleanVar(value=s.get("overwrite", True))

        # style
        self.var_font = tk.StringVar(value=s.get("font", ""))
        self.var_fontsize = tk.StringVar(value=str(s.get("fontsize", 21)))
        self.var_color = tk.StringVar(value=s.get("color", "#FFFFFF"))
        self.var_outline_color = tk.StringVar(value=s.get("outline_color", "#000000"))
        self.var_outline = tk.StringVar(value=str(s.get("outline", 2)))
        self.var_shadow = tk.StringVar(value=str(s.get("shadow", 1)))
        self.var_align = tk.StringVar(value=str(s.get("align", 2)))
        self.var_margin_v = tk.StringVar(value=str(s.get("margin_v", 15)))

        # encode params
        saved_vcodec = s.get("vcodec", "libx264")
        if saved_vcodec not in self._venc_choices:  # trap 9: fall back
            saved_vcodec = self._venc_choices[0]
        self.var_vcodec = tk.StringVar(value=saved_vcodec)
        self.var_preset = tk.StringVar(value=s.get("preset", "medium"))
        self.var_crf = tk.StringVar(value=str(s.get("crf", 18)))
        self.var_acodec = tk.StringVar(value=s.get("acodec", "copy"))
        self.var_abitrate = tk.StringVar(value=s.get("abitrate", "192k"))

        self.var_keep_srt = tk.BooleanVar(value=s.get("keep_srt", True))
        self.var_status = tk.StringVar(value="Ready.")
        self.last_dir = s.get("last_dir", str(Path.home()))

    # -- layout ---------------------------------------------------------- #
    def _build_ui(self) -> None:
        pad = {"padx": 8, "pady": 4}
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)
        root.columnconfigure(0, weight=1)

        # --- files ---
        files = ttk.LabelFrame(root, text="Files", padding=8)
        files.grid(row=0, column=0, sticky="ew", **pad)
        files.columnconfigure(1, weight=1)

        ttk.Label(files, text="Video:").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(files, textvariable=self.var_video).grid(row=0, column=1, sticky="ew", **pad)
        ttk.Button(files, text="Browse...", command=self._pick_video).grid(row=0, column=2, **pad)

        ttk.Label(files, text="Output video:").grid(row=1, column=0, sticky="w", **pad)
        ttk.Entry(files, textvariable=self.var_output).grid(row=1, column=1, sticky="ew", **pad)
        ttk.Button(files, text="Save as...", command=self._pick_output).grid(row=1, column=2, **pad)

        self.lbl_info = ttk.Label(files, text="", foreground="#555")
        self.lbl_info.grid(row=2, column=0, columnspan=3, sticky="w", **pad)

        # --- 1 · transcription ---
        tr = ttk.LabelFrame(root, text="1 · Transcription", padding=8)
        tr.grid(row=1, column=0, sticky="ew", **pad)
        ttk.Label(tr, text="Model:").grid(row=0, column=0, sticky="w", **pad)
        ttk.Combobox(tr, textvariable=self.var_model, values=WHISPER_MODELS,
                     state="readonly", width=12).grid(row=0, column=1, sticky="w", **pad)
        ttk.Label(tr, text="Language:").grid(row=0, column=2, sticky="w", **pad)
        ttk.Combobox(tr, textvariable=self.var_language, values=LANGUAGES,
                     state="readonly", width=12).grid(row=0, column=3, sticky="w", **pad)
        ttk.Label(tr, text="Device:").grid(row=0, column=4, sticky="w", **pad)
        ttk.Combobox(tr, textvariable=self.var_device, values=DEVICES,
                     state="readonly", width=10).grid(row=0, column=5, sticky="w", **pad)
        ttk.Checkbutton(tr, text="VAD filter (skip silences)",
                        variable=self.var_vad).grid(row=1, column=0, columnspan=3, sticky="w", **pad)

        # --- 2 · formatting ---
        fmt = ttk.LabelFrame(root, text="2 · Formatting", padding=8)
        fmt.grid(row=2, column=0, sticky="ew", **pad)
        ttk.Label(fmt, text="Max chars/line:").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(fmt, textvariable=self.var_max_chars, width=8).grid(row=0, column=1, sticky="w", **pad)
        ttk.Label(fmt, text="Max duration (s):").grid(row=0, column=2, sticky="w", **pad)
        ttk.Entry(fmt, textvariable=self.var_max_duration, width=8).grid(row=0, column=3, sticky="w", **pad)
        ttk.Label(fmt, text="Offset (s):").grid(row=0, column=4, sticky="w", **pad)
        ttk.Entry(fmt, textvariable=self.var_offset, width=8).grid(row=0, column=5, sticky="w", **pad)

        # --- 3 · add to video ---
        add = ttk.LabelFrame(root, text="3 · Add to video", padding=8)
        add.grid(row=3, column=0, sticky="ew", **pad)
        add.columnconfigure(6, weight=1)

        ttk.Radiobutton(add, text="Burn in (hard-coded)", variable=self.var_mode,
                        value="burn", command=self._toggle_mode).grid(row=0, column=0, columnspan=2, sticky="w", **pad)
        ttk.Radiobutton(add, text="Embed track (soft)", variable=self.var_mode,
                        value="soft", command=self._toggle_mode).grid(row=0, column=2, columnspan=2, sticky="w", **pad)
        ttk.Checkbutton(add, text="Overwrite output", variable=self.var_overwrite).grid(
            row=0, column=4, columnspan=2, sticky="w", **pad)

        # soft-only: track language
        self.soft_widgets: list[tk.Widget] = []
        lbl_soft = ttk.Label(add, text="Soft track language:")
        lbl_soft.grid(row=1, column=0, sticky="w", **pad)
        ent_soft = ttk.Entry(add, textvariable=self.var_soft_lang, width=8)
        ent_soft.grid(row=1, column=1, sticky="w", **pad)
        self.soft_widgets += [lbl_soft, ent_soft]

        # burn-only: style + encode (kept in a subframe we can disable)
        self.burn_frame = ttk.LabelFrame(root, text="Burn style & re-encode", padding=8)
        self.burn_frame.grid(row=4, column=0, sticky="ew", **pad)

        s1 = ttk.Frame(self.burn_frame); s1.pack(fill="x", pady=2)
        ttk.Label(s1, text="Font:").pack(side="left")
        ttk.Entry(s1, textvariable=self.var_font, width=18).pack(side="left", padx=6)
        ttk.Label(s1, text="Size:").pack(side="left", padx=(12, 0))
        ttk.Entry(s1, textvariable=self.var_fontsize, width=5).pack(side="left", padx=6)
        ttk.Label(s1, text="Colour:").pack(side="left", padx=(12, 0))
        ttk.Entry(s1, textvariable=self.var_color, width=9).pack(side="left", padx=6)
        ttk.Label(s1, text="Outline colour:").pack(side="left", padx=(12, 0))
        ttk.Entry(s1, textvariable=self.var_outline_color, width=9).pack(side="left", padx=6)

        s2 = ttk.Frame(self.burn_frame); s2.pack(fill="x", pady=2)
        ttk.Label(s2, text="Outline:").pack(side="left")
        ttk.Entry(s2, textvariable=self.var_outline, width=5).pack(side="left", padx=6)
        ttk.Label(s2, text="Shadow:").pack(side="left", padx=(12, 0))
        ttk.Entry(s2, textvariable=self.var_shadow, width=5).pack(side="left", padx=6)
        ttk.Label(s2, text="Align (1-9):").pack(side="left", padx=(12, 0))
        ttk.Entry(s2, textvariable=self.var_align, width=5).pack(side="left", padx=6)
        ttk.Label(s2, text="Margin V:").pack(side="left", padx=(12, 0))
        ttk.Entry(s2, textvariable=self.var_margin_v, width=5).pack(side="left", padx=6)

        s3 = ttk.Frame(self.burn_frame); s3.pack(fill="x", pady=2)
        ttk.Label(s3, text="VCodec:").pack(side="left")
        ttk.Combobox(s3, textvariable=self.var_vcodec, values=self._venc_choices,
                     width=16).pack(side="left", padx=6)
        ttk.Label(s3, text="Preset:").pack(side="left", padx=(12, 0))
        ttk.Entry(s3, textvariable=self.var_preset, width=9).pack(side="left", padx=6)
        ttk.Label(s3, text="Quality (CRF/CQ):").pack(side="left", padx=(12, 0))
        ttk.Entry(s3, textvariable=self.var_crf, width=5).pack(side="left", padx=6)
        ttk.Label(s3, text="ACodec:").pack(side="left", padx=(12, 0))
        ttk.Entry(s3, textvariable=self.var_acodec, width=8).pack(side="left", padx=6)
        ttk.Label(s3, text="A bitrate:").pack(side="left", padx=(12, 0))
        ttk.Entry(s3, textvariable=self.var_abitrate, width=7).pack(side="left", padx=6)

        # --- actions ---
        actions = ttk.Frame(root)
        actions.grid(row=5, column=0, sticky="ew", **pad)
        self.btn_process = ttk.Button(actions, text="Process", command=self._on_process)
        self.btn_process.pack(side="left", padx=4)
        self.btn_cancel = ttk.Button(actions, text="Cancel", command=self._on_cancel, state="disabled")
        self.btn_cancel.pack(side="left", padx=4)
        self.btn_open = ttk.Button(actions, text="Open folder", command=self._open_folder, state="disabled")
        self.btn_open.pack(side="left", padx=4)
        ttk.Checkbutton(actions, text="Keep .srt", variable=self.var_keep_srt).pack(side="left", padx=12)

        # --- progress ---
        self.progress = ttk.Progressbar(root, mode="determinate", maximum=100)
        self.progress.grid(row=6, column=0, sticky="ew", **pad)
        ttk.Label(root, textvariable=self.var_status).grid(row=7, column=0, sticky="w", **pad)

        # --- log ---
        log_frame = ttk.LabelFrame(root, text="Log", padding=4)
        log_frame.grid(row=8, column=0, sticky="nsew", **pad)
        root.rowconfigure(8, weight=1)
        self.txt_log = scrolledtext.ScrolledText(log_frame, height=12, state="disabled", wrap="word")
        self.txt_log.pack(fill="both", expand=True)

        self._toggle_mode()

    # -- logging helpers ------------------------------------------------- #
    def _append_log(self, message: str) -> None:
        self.txt_log.configure(state="normal")
        self.txt_log.insert("end", message + "\n")
        self.txt_log.see("end")
        self.txt_log.configure(state="disabled")

    # -- ffmpeg check ---------------------------------------------------- #
    def _check_ffmpeg_on_start(self) -> None:
        missing = []
        if not which_ffmpeg():
            missing.append("ffmpeg")
        if not which_ffprobe():
            missing.append("ffprobe")
        if missing:
            messagebox.showerror(
                "FFmpeg not found",
                "This application needs FFmpeg (" + " and ".join(missing) + ") on "
                "the PATH.\n\nInstall it and reopen the app:\n\n" + ffmpeg_install_hint(),
            )
            self._append_log("WARNING: FFmpeg not found on PATH. Install it to process videos.")

    # -- mode toggle ----------------------------------------------------- #
    def _toggle_mode(self) -> None:
        burn = self.var_mode.get() == "burn"
        if burn:
            self.burn_frame.grid()
        else:
            self.burn_frame.grid_remove()
        for w in self.soft_widgets:
            w.configure(state="normal" if not burn else "disabled")
        self._refresh_default_output()

    def _refresh_default_output(self) -> None:
        video = self.var_video.get().strip()
        if not video:
            return
        vp = Path(video)
        self.var_output.set(str(vp.with_name(f"{vp.stem}.subtitled{vp.suffix or '.mp4'}")))

    # -- file pickers ---------------------------------------------------- #
    def _pick_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Select a video",
            initialdir=self.last_dir,
            filetypes=[
                ("Video files", "*.mp4 *.mkv *.mov *.avi *.webm *.m4v *.flv *.wmv"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        self.var_video.set(path)
        self.last_dir = str(Path(path).parent)
        self._refresh_default_output()
        self._show_video_info(path)

    def _pick_output(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save output video as",
            initialdir=self.last_dir,
            defaultextension=".mp4",
            filetypes=[("MP4", "*.mp4"), ("MKV", "*.mkv"), ("MOV", "*.mov"),
                       ("All files", "*.*")],
        )
        if path:
            self.var_output.set(path)

    def _show_video_info(self, path: str) -> None:
        try:
            info = probe_video_info(path)
        except Exception as exc:
            self.lbl_info.configure(text="Could not read video info.")
            self._append_log(f"ffprobe error: {exc}")
            self.video_duration = None
            return

        self.video_duration = info.get("duration")
        parts = []
        if info.get("width") and info.get("height"):
            parts.append(f"{info['width']}x{info['height']}")
        if info.get("fps"):
            parts.append(f"{info['fps']:.2f} fps")
        if info.get("duration"):
            parts.append(_fmt_duration(info["duration"]))
        parts.append("audio: yes" if info.get("has_audio") else "audio: NONE")
        self.lbl_info.configure(text="  •  ".join(parts))
        if not info.get("has_audio"):
            self._append_log("WARNING: this video has no audio track — nothing to transcribe.")

    # -- process / cancel ------------------------------------------------ #
    def _collect_options(self) -> PipelineOptions | None:
        try:
            max_chars = int(float(self.var_max_chars.get()))
            max_duration = float(self.var_max_duration.get())
            offset = float(self.var_offset.get())
            fontsize = int(float(self.var_fontsize.get()))
            outline = float(self.var_outline.get())
            shadow = float(self.var_shadow.get())
            align = int(float(self.var_align.get()))
            margin_v = int(float(self.var_margin_v.get()))
            crf = int(float(self.var_crf.get()))
        except ValueError:
            messagebox.showerror("Invalid options", "Numeric fields must be numbers.")
            return None

        style = SubtitleStyle(
            font=self.var_font.get().strip() or None, fontsize=fontsize,
            color=self.var_color.get().strip() or "#FFFFFF",
            outline_color=self.var_outline_color.get().strip() or "#000000",
            outline=outline, shadow=shadow, align=align, margin_v=margin_v,
        )
        return PipelineOptions(
            transcribe=TranscribeOptions(
                model=self.var_model.get(), language=self.var_language.get(),
                device=self.var_device.get(), vad=bool(self.var_vad.get()),
            ),
            formatting=SrtFormatting(
                max_chars=max_chars, max_duration=max_duration, offset=offset,
            ),
            burn=BurnOptions(
                mode=self.var_mode.get(), style=style, offset=offset,
                vcodec=self.var_vcodec.get().strip() or "libx264",
                preset=self.var_preset.get().strip() or "medium", crf=crf,
                acodec=self.var_acodec.get().strip() or "copy",
                abitrate=self.var_abitrate.get().strip() or "192k",
                soft_language=self.var_soft_lang.get().strip() or "eng",
                overwrite=bool(self.var_overwrite.get()),
            ),
            keep_srt=bool(self.var_keep_srt.get()),
        )

    def _on_process(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            return
        if not which_ffmpeg() or not which_ffprobe():
            messagebox.showerror("FFmpeg not found",
                                 "FFmpeg is required.\n\n" + ffmpeg_install_hint())
            return

        video = self.var_video.get().strip()
        output = self.var_output.get().strip()
        if not video or not os.path.isfile(video):
            messagebox.showerror("Missing video", "Please select an existing video file.")
            return
        if not output:
            messagebox.showerror("Missing output", "Please choose an output path.")
            return

        options = self._collect_options()
        if options is None:
            return

        self._save_current_settings()
        self.cancel_event.clear()
        self.proc_holder.clear()
        self.progress.configure(value=0)
        self.var_status.set("Processing...")
        self.btn_process.configure(state="disabled")
        self.btn_open.configure(state="disabled")
        self.btn_cancel.configure(state="normal")

        self.worker_thread = threading.Thread(
            target=self._run_job, args=(video, output, options), daemon=True,
        )
        self.worker_thread.start()

    def _run_job(self, video: str, output: str, options: PipelineOptions) -> None:
        def log(msg: str) -> None:
            self.msg_queue.put(("log", msg))

        def progress(frac: float) -> None:
            self.msg_queue.put(("progress", frac))

        try:
            result = run_pipeline(
                video, output, options=options,
                log=log, progress=progress,
                cancel=self.cancel_event, proc_holder=self.proc_holder,
            )
            self.msg_queue.put(("done", result))
        except Cancelled:
            self.msg_queue.put(("cancelled",))
        except Exception as exc:  # noqa: BLE001
            self.msg_queue.put(("error", str(exc)))

    def _on_cancel(self) -> None:
        self.var_status.set("Cancelling...")
        self._append_log("Cancellation requested...")
        self.cancel_event.set()
        if self.proc_holder:
            try:
                _kill_proc(self.proc_holder[0])
            except Exception:
                pass

    # -- queue polling --------------------------------------------------- #
    def _poll_queue(self) -> None:
        try:
            while True:
                msg = self.msg_queue.get_nowait()
                kind = msg[0]
                if kind == "log":
                    self._append_log(msg[1])
                elif kind == "progress":
                    pct = max(0.0, min(1.0, msg[1])) * 100
                    self.progress.configure(value=pct)
                    self.var_status.set(f"Processing... {pct:.0f}%")
                elif kind == "done":
                    self._on_done(msg[1])
                elif kind == "error":
                    self._on_error(msg[1])
                elif kind == "cancelled":
                    self._on_cancelled()
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    def _reset_buttons(self) -> None:
        self.btn_process.configure(state="normal")
        self.btn_cancel.configure(state="disabled")

    def _on_done(self, result) -> None:
        self.progress.configure(value=100)
        self.var_status.set("Done.")
        self._append_log(f"Done: {result.output_video}  ({result.num_cues} cues)")
        self.last_output = result.output_video
        self.btn_open.configure(state="normal")
        self._reset_buttons()

    def _on_error(self, message: str) -> None:
        self.var_status.set("Error.")
        self._append_log("ERROR: " + message)
        messagebox.showerror("Error", message)
        self._reset_buttons()

    def _on_cancelled(self) -> None:
        self.progress.configure(value=0)
        self.var_status.set("Cancelled.")
        self._append_log("Cancelled. Temporary files were removed.")
        self._reset_buttons()

    # -- misc ------------------------------------------------------------ #
    def _open_folder(self) -> None:
        out = self.last_output
        if not out:
            return
        folder = str(Path(out).parent)
        try:
            if sys.platform.startswith("win"):
                os.startfile(folder)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.run(["open", folder])
            else:
                subprocess.run(["xdg-open", folder])
        except Exception as exc:
            messagebox.showerror("Open folder", f"Could not open the folder:\n{exc}")

    def _save_current_settings(self) -> None:
        save_settings({
            "model": self.var_model.get(), "language": self.var_language.get(),
            "device": self.var_device.get(), "vad": bool(self.var_vad.get()),
            "max_chars": self.var_max_chars.get(),
            "max_duration": self.var_max_duration.get(),
            "offset": self.var_offset.get(),
            "mode": self.var_mode.get(), "soft_language": self.var_soft_lang.get(),
            "overwrite": bool(self.var_overwrite.get()),
            "font": self.var_font.get(), "fontsize": self.var_fontsize.get(),
            "color": self.var_color.get(), "outline_color": self.var_outline_color.get(),
            "outline": self.var_outline.get(), "shadow": self.var_shadow.get(),
            "align": self.var_align.get(), "margin_v": self.var_margin_v.get(),
            "vcodec": self.var_vcodec.get(), "preset": self.var_preset.get(),
            "crf": self.var_crf.get(), "acodec": self.var_acodec.get(),
            "abitrate": self.var_abitrate.get(),
            "keep_srt": bool(self.var_keep_srt.get()),
            "last_dir": self.last_dir,
        })

    def _on_close(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            self.cancel_event.set()
            if self.proc_holder:
                try:
                    _kill_proc(self.proc_holder[0])
                except Exception:
                    pass
        self._save_current_settings()
        self.destroy()


def main() -> None:
    """Launch the GUI window."""
    App().mainloop()


if __name__ == "__main__":
    main()
