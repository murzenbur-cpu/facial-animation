import os
import pathlib as plb
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from project_paths import ensure_dirs, get_data_root, paths


SUPPORTED_MEDIA_EXTENSIONS = [".mp4", ".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg"]


class FacialAnimationApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Speech-Driven Facial Animation")
        self.geometry("1220x800")
        self.minsize(1100, 740)

        self.repo_root = plb.Path(__file__).resolve().parents[1]
        self.data_root = get_data_root(None)
        self.pipeline_paths = paths(self.data_root)
        self.python_executable = os.environ.get("SFA_PYTHON_EXE") or sys.executable
        ensure_dirs(self.pipeline_paths["root"])

        self.palette = {
            "bg": "#f3f5f9",
            "panel": "#ffffff",
            "panel_alt": "#f8fafc",
            "hero": "#0f172a",
            "hero_soft": "#172554",
            "text": "#172033",
            "muted": "#607089",
            "line": "#d9e2ef",
            "accent": "#e11d48",
            "accent_soft": "#ffe4ec",
            "cta": "#2563eb",
            "cta_hover": "#1d4ed8",
            "cta_soft": "#dbeafe",
            "success": "#0f766e",
            "log_bg": "#0b1220",
            "log_fg": "#dbe7f3",
        }

        self.selected_video = tk.StringVar()
        self.video_details = tk.StringVar(value="No video selected")
        self.status = tk.StringVar(value="Ready")
        self.stage = tk.StringVar(value="Select an input file and start the render pipeline.")
        self.expression_scale = tk.DoubleVar(value=float(os.environ.get("SFA_EXPRESSION_SCALE", "7")))
        self.mouth_scale = tk.DoubleVar(value=float(os.environ.get("SFA_MOUTH_SCALE", "6")))
        self.audio_mouth_strength = tk.DoubleVar(value=float(os.environ.get("SFA_AUDIO_MOUTH_STRENGTH", "1.2")))
        self.use_fallback_inference = tk.BooleanVar(
            value=os.environ.get("SFA_DISABLE_CNTK", "").strip().lower() in {"1", "true", "yes", "on"}
        )
        self.comparison_output = tk.StringVar(value="Not generated yet")
        self.output_3d = tk.StringVar(value="Not generated yet")

        self._configure_style()
        self._build_ui()

    def _configure_style(self):
        self.configure(bg=self.palette["bg"])
        self.option_add("*Font", ("Segoe UI", 10))

        self.style = ttk.Style(self)
        try:
            self.style.theme_use("clam")
        except tk.TclError:
            pass

        self.style.configure(
            "Accent.Horizontal.TProgressbar",
            troughcolor=self.palette["cta_soft"],
            background=self.palette["cta"],
            bordercolor=self.palette["cta_soft"],
            lightcolor=self.palette["cta"],
            darkcolor=self.palette["cta"],
        )

    def _build_ui(self):
        root = tk.Frame(self, bg=self.palette["bg"])
        root.pack(fill=tk.BOTH, expand=True)

        self._build_header(root)

        body = tk.Frame(root, bg=self.palette["bg"], padx=22, pady=18)
        body.pack(fill=tk.BOTH, expand=True)
        body.grid_columnconfigure(0, weight=7)
        body.grid_columnconfigure(1, weight=4)
        body.grid_rowconfigure(0, weight=1)

        left_col = tk.Frame(body, bg=self.palette["bg"])
        left_col.grid(row=0, column=0, sticky=tk.NSEW, padx=(0, 14))
        left_col.grid_columnconfigure(0, weight=1)
        left_col.grid_rowconfigure(3, weight=1)

        right_col = tk.Frame(body, bg=self.palette["bg"])
        right_col.grid(row=0, column=1, sticky=tk.NSEW)
        right_col.grid_columnconfigure(0, weight=1)

        self._build_input_card(left_col)
        self._build_output_card(left_col)
        self._build_status_card(left_col)
        self._build_log_card(left_col)

        self._build_overview_card(right_col)
        self._build_actions_card(right_col)
        self._build_tuning_card(right_col)
        self._build_preset_card(right_col)
        self._build_notes_card(right_col)

    def _build_header(self, parent):
        header = tk.Frame(parent, bg=self.palette["hero"], height=178)
        header.pack(fill=tk.X)
        header.pack_propagate(False)

        top = tk.Frame(header, bg=self.palette["hero"])
        top.pack(fill=tk.BOTH, expand=True, padx=28, pady=(22, 10))
        top.grid_columnconfigure(0, weight=1)
        top.grid_columnconfigure(1, weight=0)

        left = tk.Frame(top, bg=self.palette["hero"])
        left.grid(row=0, column=0, sticky=tk.NW)

        tk.Label(
            left,
            text="Speech-Driven Facial Animation Studio",
            bg=self.palette["hero"],
            fg="#ffffff",
            font=("Segoe UI Semibold", 25),
        ).pack(anchor=tk.W)
        tk.Label(
            left,
            text="Import media, tune motion strength, and export comparison plus 3D renders from a single workspace.",
            bg=self.palette["hero"],
            fg="#b9c7df",
            font=("Segoe UI", 10),
        ).pack(anchor=tk.W, pady=(6, 0))

        badges = tk.Frame(left, bg=self.palette["hero"])
        badges.pack(anchor=tk.W, pady=(14, 0))
        self._header_badge(badges, "Pretrained inference")
        self._header_badge(badges, "Audio-reactive lips")
        self._header_badge(badges, "Dual video export")

        right = tk.Frame(top, bg=self.palette["hero_soft"], padx=18, pady=16, highlightbackground="#223565", highlightthickness=1)
        right.grid(row=0, column=1, sticky=tk.NE)
        tk.Label(right, text="Workflow", bg=self.palette["hero_soft"], fg="#dbe8ff", font=("Segoe UI Semibold", 10)).pack(anchor=tk.W)
        self._workflow_item(right, "1", "Select source clip or audio")
        self._workflow_item(right, "2", "Dial in expression and mouth motion")
        self._workflow_item(right, "3", "Render and open final outputs")

        footer_band = tk.Frame(header, bg="#16284d", height=8)
        footer_band.pack(fill=tk.X, side=tk.BOTTOM)

    def _build_input_card(self, parent):
        card = self._card(parent)
        card.grid(row=0, column=0, sticky=tk.EW, pady=(0, 14))
        card.grid_columnconfigure(0, weight=1)

        self._section_header(
            card,
            0,
            "Input Media",
            "Choose a source clip or audio file, then generate the rendered output videos.",
        )

        chips = tk.Frame(card, bg=self.palette["panel"])
        chips.grid(row=1, column=0, sticky=tk.W, pady=(0, 14))
        self._info_chip(chips, "Step 1", "Select")
        self._info_chip(chips, "Formats", "MP4 WAV MP3")
        self._info_chip(chips, "Import", "Auto-copy")

        shell = tk.Frame(card, bg=self.palette["panel_alt"], highlightbackground=self.palette["line"], highlightthickness=1)
        shell.grid(row=2, column=0, sticky=tk.EW)
        shell.grid_columnconfigure(0, weight=1)

        self.file_entry = tk.Entry(
            shell,
            textvariable=self.selected_video,
            relief=tk.FLAT,
            bd=0,
            bg="#ffffff",
            fg=self.palette["text"],
            insertbackground=self.palette["text"],
            font=("Segoe UI", 10),
        )
        self.file_entry.grid(row=0, column=0, sticky=tk.EW, padx=(14, 10), pady=14, ipady=5)

        self.browse_btn = self._button(shell, "Browse Media", self.browse_video, kind="secondary")
        self.browse_btn.grid(row=0, column=1, padx=(0, 14), pady=14)

        info = tk.Frame(card, bg=self.palette["panel_alt"], padx=14, pady=12, highlightbackground=self.palette["line"], highlightthickness=1)
        info.grid(row=3, column=0, sticky=tk.EW, pady=(12, 0))
        info.grid_columnconfigure(0, weight=1)

        tk.Label(info, text="Selected asset", bg=self.palette["panel_alt"], fg=self.palette["muted"], font=("Segoe UI", 9)).grid(row=0, column=0, sticky=tk.W)
        tk.Label(
            info,
            textvariable=self.video_details,
            bg=self.palette["panel_alt"],
            fg=self.palette["text"],
            font=("Segoe UI Semibold", 10),
            wraplength=640,
            justify=tk.LEFT,
        ).grid(row=1, column=0, sticky=tk.W, pady=(5, 0))

        self.generate_btn = self._button(card, "Generate Output Video", self.start_run, kind="primary")
        self.generate_btn.grid(row=4, column=0, sticky=tk.EW, pady=(14, 0))

    def _build_output_card(self, parent):
        card = self._card(parent)
        card.grid(row=1, column=0, sticky=tk.EW, pady=(0, 14))
        card.grid_columnconfigure(0, weight=1)

        self._section_header(
            card,
            0,
            "Generated Outputs",
            "Open final files directly or jump to the render folders once processing finishes.",
        )

        outputs = tk.Frame(card, bg=self.palette["panel"])
        outputs.grid(row=1, column=0, sticky=tk.EW)
        outputs.grid_columnconfigure(0, weight=1)

        self._output_row(outputs, 0, "Comparison video", self.comparison_output, "open_compare_file_btn", self.open_comparison_file)
        self._output_row(outputs, 1, "3D-only render", self.output_3d, "open_3d_file_btn", self.open_3d_file)

        folders = tk.Frame(card, bg=self.palette["panel"])
        folders.grid(row=2, column=0, sticky=tk.W, pady=(14, 0))
        self.compare_folder_btn = self._button(folders, "Open Comparison Folder", self.open_comparison_folder, kind="secondary")
        self.compare_folder_btn.pack(side=tk.LEFT)
        self.output_folder_btn = self._button(folders, "Open 3D Folder", self.open_3d_folder, kind="secondary")
        self.output_folder_btn.pack(side=tk.LEFT, padx=(8, 0))

        self._set_output_buttons(False)

    def _build_status_card(self, parent):
        shell = tk.Frame(parent, bg=self.palette["bg"])
        shell.grid(row=2, column=0, sticky=tk.EW, pady=(0, 14))
        shell.grid_columnconfigure(0, weight=1)

        top = tk.Frame(shell, bg=self.palette["bg"])
        top.grid(row=0, column=0, sticky=tk.EW)
        top.grid_columnconfigure(0, weight=1)

        tk.Label(top, textvariable=self.status, bg=self.palette["bg"], fg=self.palette["text"], font=("Segoe UI Semibold", 11)).grid(row=0, column=0, sticky=tk.W)
        self.run_btn = self._button(top, "Generate Output Video", self.start_run, kind="primary")
        self.run_btn.grid(row=0, column=1, padx=(12, 0))

        self.progress = ttk.Progressbar(shell, mode="determinate", maximum=100, style="Accent.Horizontal.TProgressbar")
        self.progress.grid(row=1, column=0, sticky=tk.EW, pady=(10, 4), ipady=5)

        tk.Label(shell, textvariable=self.stage, bg=self.palette["bg"], fg=self.palette["muted"], font=("Segoe UI", 9)).grid(row=2, column=0, sticky=tk.W)

    def _build_log_card(self, parent):
        card = self._card(parent)
        card.grid(row=3, column=0, sticky=tk.NSEW)
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(1, weight=1)

        self._section_header(
            card,
            0,
            "Processing Log",
            "Live command output appears here while inference and rendering are running.",
        )

        log_shell = tk.Frame(card, bg=self.palette["log_bg"], highlightbackground="#1f2b40", highlightthickness=1)
        log_shell.grid(row=1, column=0, sticky=tk.NSEW)
        log_shell.grid_columnconfigure(0, weight=1)
        log_shell.grid_rowconfigure(0, weight=1)

        self.log = tk.Text(
            log_shell,
            height=12,
            wrap=tk.WORD,
            bg=self.palette["log_bg"],
            fg=self.palette["log_fg"],
            insertbackground="#ffffff",
            relief=tk.FLAT,
            padx=14,
            pady=14,
            font=("Consolas", 10),
        )
        self.log.grid(row=0, column=0, sticky=tk.NSEW)

        scroll = ttk.Scrollbar(log_shell, orient=tk.VERTICAL, command=self.log.yview)
        scroll.grid(row=0, column=1, sticky=tk.NS)
        self.log.configure(yscrollcommand=scroll.set)

    def _build_overview_card(self, parent):
        card = self._card(parent)
        card.grid(row=0, column=0, sticky=tk.EW, pady=(0, 14))
        card.grid_columnconfigure(0, weight=1)
        card.grid_columnconfigure(1, weight=1)

        self._section_header(
            card,
            0,
            "Session Overview",
            "A compact snapshot of the current session while you tune controls and launch renders.",
        )

        self._metric_card(card, 1, 0, "Status", self.status)
        self._metric_card(card, 1, 1, "Stage", self.stage)
        self._metric_card(card, 2, 0, "Comparison", self.comparison_output)
        self._metric_card(card, 2, 1, "3D Render", self.output_3d)

    def _build_actions_card(self, parent):
        card = self._card(parent)
        card.grid(row=1, column=0, sticky=tk.EW, pady=(0, 14))
        card.grid_columnconfigure(0, weight=1)

        self._section_header(
            card,
            0,
            "Run Controls",
            "Choose inference mode and quickly open project data/output folders.",
        )

        mode_shell = tk.Frame(card, bg=self.palette["panel_alt"], padx=12, pady=10, highlightbackground=self.palette["line"], highlightthickness=1)
        mode_shell.grid(row=1, column=0, sticky=tk.EW, pady=(0, 10))

        cb = tk.Checkbutton(
            mode_shell,
            text="Use fallback inference (skip CNTK for higher compatibility)",
            variable=self.use_fallback_inference,
            bg=self.palette["panel_alt"],
            fg=self.palette["text"],
            activebackground=self.palette["panel_alt"],
            activeforeground=self.palette["text"],
            selectcolor=self.palette["panel_alt"],
            font=("Segoe UI", 9),
            anchor="w",
            relief=tk.FLAT,
            bd=0,
            highlightthickness=0,
        )
        cb.pack(fill=tk.X)

        action_row = tk.Frame(card, bg=self.palette["panel"])
        action_row.grid(row=2, column=0, sticky=tk.W)
        self._button(action_row, "Open Data Folder", self.open_data_folder, kind="secondary").pack(side=tk.LEFT)
        self._button(action_row, "Open Outputs Root", self.open_outputs_root, kind="secondary").pack(side=tk.LEFT, padx=(8, 0))

    def _build_tuning_card(self, parent):
        card = self._card(parent)
        card.grid(row=2, column=0, sticky=tk.EW, pady=(0, 14))
        card.grid_columnconfigure(0, weight=1)

        self._section_header(
            card,
            0,
            "Render Tuning",
            "Higher values exaggerate facial performance. Pull them down for a more natural result.",
        )

        self._add_slider(card, "Expression", self.expression_scale, 2, 12, 1)
        self._add_slider(card, "Mouth", self.mouth_scale, 2, 12, 2)
        self._add_slider(card, "Audio Mouth", self.audio_mouth_strength, 0, 2, 3)

    def _build_preset_card(self, parent):
        card = self._card(parent)
        card.grid(row=3, column=0, sticky=tk.EW, pady=(0, 14))
        card.grid_columnconfigure(0, weight=1)
        card.grid_columnconfigure(1, weight=1)
        card.grid_columnconfigure(2, weight=1)

        self._section_header(
            card,
            0,
            "Quick Presets",
            "Start from a tuned profile and then refine individual sliders only if a specific shot needs it.",
        )

        self._preset_button(card, 1, 0, "Natural", "Subtle facial motion", 5, 4, 0.7)
        self._preset_button(card, 1, 1, "Balanced", "Default studio mix", 7, 6, 1.2)
        self._preset_button(card, 1, 2, "Strong Lips", "More pronounced speech", 9, 8, 1.6)

    def _build_notes_card(self, parent):
        card = self._card(parent)
        card.grid(row=4, column=0, sticky=tk.EW)
        card.grid_columnconfigure(0, weight=1)

        self._section_header(
            card,
            0,
            "Workflow Notes",
            "Practical reminders to keep render iterations fast and predictable.",
        )

        notes = [
            "Use shorter clips first to validate timing and mouth motion before full-length renders.",
            "Inputs already inside the data directory are processed in place without an additional copy step.",
            "Output actions stay disabled until a successful run completes.",
        ]
        for idx, note in enumerate(notes, start=1):
            self._note_row(card, idx, note)

    def _card(self, parent):
        return tk.Frame(
            parent,
            bg=self.palette["panel"],
            bd=0,
            highlightbackground="#e4eaf3",
            highlightthickness=1,
            padx=18,
            pady=18,
        )

    def _section_header(self, parent, row, title, subtitle):
        wrap = tk.Frame(parent, bg=self.palette["panel"])
        wrap.grid(row=row, column=0, columnspan=3, sticky=tk.EW, pady=(0, 12))
        wrap.grid_columnconfigure(0, weight=1)
        tk.Label(wrap, text=title, bg=self.palette["panel"], fg=self.palette["text"], font=("Segoe UI Semibold", 15)).grid(row=0, column=0, sticky=tk.W)
        tk.Label(wrap, text=subtitle, bg=self.palette["panel"], fg=self.palette["muted"], font=("Segoe UI", 9)).grid(row=1, column=0, sticky=tk.W, pady=(4, 0))

    def _header_badge(self, parent, text):
        label = tk.Label(
            parent,
            text=text,
            bg="#18233b",
            fg="#dbe6f5",
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=4,
        )
        label.pack(side=tk.LEFT, padx=(0, 8))

    def _workflow_item(self, parent, number, text):
        row = tk.Frame(parent, bg=self.palette["hero_soft"])
        row.pack(anchor=tk.W, pady=(8, 0), fill=tk.X)
        chip = tk.Label(row, text=number, width=2, bg=self.palette["accent"], fg="#ffffff", font=("Segoe UI Semibold", 8), padx=2, pady=4)
        chip.pack(side=tk.LEFT)
        tk.Label(row, text=text, bg=self.palette["hero_soft"], fg="#dbe8ff", font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(10, 0))

    def _info_chip(self, parent, title, value):
        chip = tk.Frame(parent, bg=self.palette["accent_soft"], padx=10, pady=7)
        chip.pack(side=tk.LEFT, padx=(0, 8))
        tk.Label(chip, text=title.upper(), bg=self.palette["accent_soft"], fg=self.palette["accent"], font=("Segoe UI", 7, "bold")).pack(anchor=tk.W)
        tk.Label(chip, text=value, bg=self.palette["accent_soft"], fg=self.palette["text"], font=("Segoe UI Semibold", 9)).pack(anchor=tk.W)

    def _metric_card(self, parent, row, column, title, variable):
        box = tk.Frame(parent, bg=self.palette["panel_alt"], padx=12, pady=12, highlightbackground=self.palette["line"], highlightthickness=1)
        box.grid(row=row, column=column, sticky=tk.NSEW, padx=(0, 10) if column == 0 else (0, 0), pady=(0, 10))
        box.grid_columnconfigure(0, weight=1)
        tk.Label(box, text=title, bg=self.palette["panel_alt"], fg=self.palette["muted"], font=("Segoe UI", 9)).grid(row=0, column=0, sticky=tk.W)
        tk.Label(
            box,
            textvariable=variable,
            bg=self.palette["panel_alt"],
            fg=self.palette["text"],
            font=("Segoe UI Semibold", 10),
            wraplength=210,
            justify=tk.LEFT,
        ).grid(row=1, column=0, sticky=tk.W, pady=(4, 0))

    def _output_row(self, parent, row, label_text, variable, button_attr, command):
        shell = tk.Frame(parent, bg=self.palette["panel_alt"], padx=12, pady=12, highlightbackground=self.palette["line"], highlightthickness=1)
        shell.grid(row=row, column=0, sticky=tk.EW, pady=(0, 10))
        shell.grid_columnconfigure(1, weight=1)

        tk.Label(shell, text=label_text, bg=self.palette["panel_alt"], fg=self.palette["text"], font=("Segoe UI Semibold", 10)).grid(row=0, column=0, sticky=tk.W)
        tk.Label(
            shell,
            textvariable=variable,
            bg=self.palette["panel_alt"],
            fg=self.palette["muted"],
            font=("Segoe UI", 9),
            wraplength=470,
            justify=tk.LEFT,
        ).grid(row=0, column=1, sticky=tk.EW, padx=12)

        button = self._button(shell, "Open File", command, kind="secondary")
        button.grid(row=0, column=2, padx=(8, 0))
        setattr(self, button_attr, button)

    def _add_slider(self, parent, label, variable, from_, to, row):
        shell = tk.Frame(parent, bg=self.palette["panel_alt"], padx=12, pady=10, highlightbackground=self.palette["line"], highlightthickness=1)
        shell.grid(row=row, column=0, sticky=tk.EW, pady=(0, 10))
        shell.grid_columnconfigure(1, weight=1)

        tk.Label(shell, text=label, bg=self.palette["panel_alt"], fg=self.palette["text"], font=("Segoe UI Semibold", 10), width=14, anchor="w").grid(row=0, column=0, sticky=tk.W)

        scale = tk.Scale(
            shell,
            variable=variable,
            from_=from_,
            to=to,
            resolution=0.1,
            orient=tk.HORIZONTAL,
            showvalue=False,
            bg=self.palette["panel_alt"],
            fg=self.palette["text"],
            highlightthickness=0,
            bd=0,
            sliderrelief=tk.FLAT,
            troughcolor=self.palette["cta_soft"],
            activebackground=self.palette["cta"],
            length=260,
        )
        scale.grid(row=0, column=1, sticky=tk.EW, padx=8)

        tk.Label(shell, textvariable=variable, bg=self.palette["panel_alt"], fg=self.palette["text"], font=("Segoe UI Semibold", 10), width=5).grid(row=0, column=2, sticky=tk.E)

    def _preset_button(self, parent, row, column, title, subtitle, expression, mouth, audio_mouth):
        shell = tk.Frame(parent, bg=self.palette["panel_alt"], padx=12, pady=12, highlightbackground=self.palette["line"], highlightthickness=1)
        shell.grid(row=row, column=column, sticky=tk.NSEW, padx=(0, 8) if column < 2 else (0, 0))
        tk.Label(shell, text=title, bg=self.palette["panel_alt"], fg=self.palette["text"], font=("Segoe UI Semibold", 10)).pack(anchor=tk.W)
        tk.Label(shell, text=subtitle, bg=self.palette["panel_alt"], fg=self.palette["muted"], font=("Segoe UI", 8)).pack(anchor=tk.W, pady=(2, 10))
        self._button(shell, "Apply", lambda: self.apply_preset(expression, mouth, audio_mouth), kind="secondary").pack(anchor=tk.W)

    def _note_row(self, parent, row, text):
        shell = tk.Frame(parent, bg=self.palette["panel"])
        shell.grid(row=row, column=0, sticky=tk.EW, pady=(0, 8))

        dot = tk.Canvas(shell, width=14, height=14, bg=self.palette["panel"], highlightthickness=0)
        dot.grid(row=0, column=0, padx=(0, 8), sticky=tk.NW)
        dot.create_oval(3, 3, 11, 11, fill=self.palette["success"], outline=self.palette["success"])

        tk.Label(
            shell,
            text=text,
            bg=self.palette["panel"],
            fg="#334155",
            font=("Segoe UI", 10),
            wraplength=310,
            justify=tk.LEFT,
        ).grid(row=0, column=1, sticky=tk.W)

    def _button(self, parent, text, command, kind="secondary"):
        if kind == "primary":
            bg = self.palette["cta"]
            fg = "#ffffff"
            active_bg = self.palette["cta_hover"]
            active_fg = "#ffffff"
        else:
            bg = self.palette["panel_alt"]
            fg = self.palette["text"]
            active_bg = "#e8eef8"
            active_fg = self.palette["text"]

        return tk.Button(
            parent,
            text=text,
            command=command,
            relief=tk.FLAT,
            bd=0,
            bg=bg,
            fg=fg,
            activebackground=active_bg,
            activeforeground=active_fg,
            cursor="hand2",
            font=("Segoe UI Semibold", 10 if kind == "primary" else 9),
            padx=14,
            pady=9,
        )

    def apply_preset(self, expression, mouth, audio_mouth):
        self.expression_scale.set(expression)
        self.mouth_scale.set(mouth)
        self.audio_mouth_strength.set(audio_mouth)
        self.stage.set("Preset applied. Run again to render with these values.")

    def browse_video(self):
        path = filedialog.askopenfilename(
            title="Select video or audio file",
            filetypes=[
                ("Media files", "*.mp4 *.wav *.mp3 *.m4a *.aac *.flac *.ogg"),
                ("Video files", "*.mp4"),
                ("Audio files", "*.wav *.mp3 *.m4a *.aac *.flac *.ogg"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.selected_video.set(path)
            video = plb.Path(path)
            size_mb = video.stat().st_size / (1024.0 * 1024.0)
            self.video_details.set("{} | {:.2f} MB | {}".format(video.name, size_mb, video.parent))
            self.stage.set("Selected: " + video.name)

    def append_log(self, text):
        self.log.insert(tk.END, text)
        self.log.see(tk.END)

    def set_running(self, running):
        state = tk.DISABLED if running else tk.NORMAL
        self.run_btn.configure(state=state)
        self.generate_btn.configure(state=state)
        self.browse_btn.configure(state=state)
        if running:
            self._set_output_buttons(False)

    def _set_output_buttons(self, enabled):
        state = tk.NORMAL if enabled else tk.DISABLED
        self.open_compare_file_btn.configure(state=state)
        self.open_3d_file_btn.configure(state=state)
        self.compare_folder_btn.configure(state=state)
        self.output_folder_btn.configure(state=state)

    def start_run(self):
        video = plb.Path(self.selected_video.get().strip('"'))
        if not video.exists() or video.suffix.lower() not in SUPPORTED_MEDIA_EXTENSIONS:
            messagebox.showerror("Invalid media", "Please select a valid video or audio file.")
            return

        runtime_error = self._check_runtime()
        if runtime_error:
            self.status.set("Setup required")
            self.stage.set(runtime_error)
            messagebox.showerror("Pipeline setup required", runtime_error)
            return

        self.set_running(True)
        self.status.set("Processing")
        self.stage.set("Preparing input media...")
        self.progress["value"] = 0
        self.comparison_output.set("Not generated yet")
        self.output_3d.set("Not generated yet")
        self.log.delete("1.0", tk.END)

        thread = threading.Thread(target=self.run_pipeline, args=(video,), daemon=True)
        thread.start()

    def run_pipeline(self, source_video):
        try:
            data_video = self.pipeline_paths["root"] / source_video.name
            if source_video.resolve() != data_video.resolve():
                ensure_dirs(data_video.parent)
                self.after(0, self.append_log, "Copying media to data folder...\n")
                shutil.copy2(str(source_video), str(data_video))

            env = self._build_process_env()
            env["SFA_EXPRESSION_SCALE"] = "{:.2f}".format(self.expression_scale.get())
            env["SFA_MOUTH_SCALE"] = "{:.2f}".format(self.mouth_scale.get())
            env["SFA_AUDIO_MOUTH_STRENGTH"] = "{:.2f}".format(self.audio_mouth_strength.get())
            if self.use_fallback_inference.get():
                env["SFA_DISABLE_CNTK"] = "1"
            else:
                env.pop("SFA_DISABLE_CNTK", None)

            commands = [
                (
                    "Running pretrained inference...",
                    10,
                    55,
                    [self.python_executable, str(self.repo_root / "src" / "infer_pretrained.py"), "--data-root", str(self.data_root), "--only-media", source_video.name],
                ),
                (
                    "Rendering comparison and 3D videos...",
                    60,
                    95,
                    [self.python_executable, str(self.repo_root / "src" / "shape_renderer.py"), "--data-root", str(self.data_root), "--only-media", source_video.name],
                ),
            ]

            for stage_text, start_progress, end_progress, command in commands:
                self.after(0, self.stage.set, stage_text)
                self.after(0, self._set_progress, start_progress)
                self.after(0, self.append_log, "\nRunning: " + " ".join(command) + "\n")
                self._run_command(command, env, stage_text)
                self.after(0, self._set_progress, end_progress)

            video_name = source_video.stem + ".mp4"
            output_compare = self.pipeline_paths["outputs"] / "rendered_videos" / "default" / video_name
            output_3d = self.pipeline_paths["outputs"] / "rendered_videos_3d" / "default" / video_name

            self.after(0, self.append_log, "\nDone.\n")
            self.after(0, self.append_log, "Comparison video: {}\n".format(output_compare))
            self.after(0, self.append_log, "3D-only video: {}\n".format(output_3d))
            self.after(0, self.comparison_output.set, str(output_compare))
            self.after(0, self.output_3d.set, str(output_3d))
            self.after(0, self.status.set, "Completed")
            self.after(0, self.stage.set, "Output videos generated successfully.")
            self.after(0, self._set_progress, 100)
            self.after(0, self._set_output_buttons, True)
        except Exception as exc:
            self.after(0, self.append_log, "\nError: {}\n".format(exc))
            self.after(0, self.status.set, "Failed")
            self.after(0, self.stage.set, "Processing failed. See log for details.")
            self.after(0, messagebox.showerror, "Run failed", str(exc))
        finally:
            self.after(0, self.set_running, False)

    def _check_runtime(self):
        if not plb.Path(self.python_executable).exists():
            return "Python executable not found: " + str(self.python_executable)

        if shutil.which("ffmpeg") is None:
            return "ffmpeg was not found on PATH. Install ffmpeg or add it to PATH before generating output videos."

        model_file = self.pipeline_paths["models"] / "model_audio2exp_2019-03-24-21-03.dnn"
        bundled_model = self.repo_root / "Outputs" / "model_audio2exp_2019-03-24-21-03" / "model_audio2exp_2019-03-24-21-03.dnn"
        if not model_file.exists() and not bundled_model.exists():
            return "Pretrained model not found. Expected model_audio2exp_2019-03-24-21-03.dnn in data/models or Outputs/model_audio2exp_2019-03-24-21-03."

        disable_cntk = os.environ.get("SFA_DISABLE_CNTK", "").strip().lower() in {"1", "true", "yes", "on"}
        import_probe = "import cv2, librosa, scipy, numpy"
        if not disable_cntk:
            import_probe = "import cntk, cv2, librosa, scipy, numpy"
        check = subprocess.run(
            [self.python_executable, "-c", import_probe],
            cwd=str(self.repo_root),
            env=self._build_process_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
        )
        if check.returncode != 0:
            detail = check.stdout.strip().splitlines()[-1] if check.stdout.strip() else "dependency import failed"
            if disable_cntk:
                return (
                    "The selected Python cannot run the fallback pipeline because a required dependency is missing.\n\n"
                    "Python: {}\n"
                    "Error: {}\n\n"
                    "Install OpenCV, librosa, scipy, and numpy in this environment."
                ).format(self.python_executable, detail)
            return (
                "The selected Python cannot run the pipeline because a required dependency is missing.\n\n"
                "Python: {}\n"
                "Error: {}\n\n"
                "Install CNTK and the project dependencies in this environment, or set SFA_DISABLE_CNTK=1 to use fallback inference."
            ).format(self.python_executable, detail)
        return None

    def _build_process_env(self):
        env = os.environ.copy()
        python_path = plb.Path(self.python_executable)
        env_root = python_path.parent
        conda_dll_dirs = [
            env_root,
            env_root / "Library" / "bin",
            env_root / "Scripts",
            env_root / "DLLs",
        ]
        existing = env.get("PATH", "")
        prefix = os.pathsep.join(str(path) for path in conda_dll_dirs if path.exists())
        if prefix:
            env["PATH"] = prefix + os.pathsep + existing
        return env

    def _run_command(self, command, env, label):
        def execute(run_env):
            process = subprocess.Popen(
                command,
                cwd=str(self.repo_root),
                env=run_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1,
            )
            output_tail = []
            for line in process.stdout:
                output_tail.append(line.rstrip())
                output_tail = output_tail[-12:]
                self.after(0, self.append_log, line)
            return process.wait(), output_tail

        return_code, output_tail = execute(env)
        if return_code == 3228369022 and "infer_pretrained.py" in " ".join(command):
            if env.get("SFA_DISABLE_CNTK", "").strip() == "":
                retry_env = dict(env)
                retry_env["SFA_DISABLE_CNTK"] = "1"
                self.after(0, self.append_log, "\nCNTK crashed (3228369022). Retrying inference with fallback mode...\n")
                self.after(0, self.stage.set, "CNTK crashed. Retrying with fallback inference...")
                return_code, output_tail = execute(retry_env)

        if return_code != 0:
            detail = "\n".join(output_tail) if output_tail else "No command output was captured."
            raise RuntimeError("{} failed with exit code {}\n\n{}".format(label, return_code, detail))

    def _set_progress(self, value):
        self.progress["value"] = value

    def _open_path(self, path_text):
        path = plb.Path(path_text)
        if path.exists():
            os.startfile(str(path))
        else:
            messagebox.showwarning("Missing output", "This output file has not been generated yet.")

    def open_comparison_file(self):
        self._open_path(self.comparison_output.get())

    def open_3d_file(self):
        self._open_path(self.output_3d.get())

    def open_comparison_folder(self):
        output_dir = self.pipeline_paths["outputs"] / "rendered_videos" / "default"
        ensure_dirs(output_dir)
        os.startfile(str(output_dir))

    def open_3d_folder(self):
        output_dir = self.pipeline_paths["outputs"] / "rendered_videos_3d" / "default"
        ensure_dirs(output_dir)
        os.startfile(str(output_dir))

    def open_data_folder(self):
        ensure_dirs(self.pipeline_paths["root"])
        os.startfile(str(self.pipeline_paths["root"]))

    def open_outputs_root(self):
        ensure_dirs(self.pipeline_paths["outputs"])
        os.startfile(str(self.pipeline_paths["outputs"]))


if __name__ == "__main__":
    app = FacialAnimationApp()
    app.mainloop()
