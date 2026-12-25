"""
gui.py
======
Modern graphical interface for Ink2MD (Document -> Markdown tool).

Uses CustomTkinter if installed, otherwise falls back to standard tkinter.
Conversion runs in a separate thread so the UI stays responsive, showing a
progress bar and a live log via a callback from the engine.
"""

from __future__ import annotations

import ctypes
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

# Set runtime env flags BEFORE importing torch/transformers/huggingface_hub
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("USE_HUB_KERNELS", "0")

_CONFIG = Path(__file__).with_name("config.json")


def _load_cfg() -> dict:
    try:
        return json.loads(_CONFIG.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_cfg(data: dict) -> None:
    try:
        _CONFIG.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:
        pass


# --- Choose UI library ------------------------------------------------------ #
try:
    import customtkinter as ctk
    _CTK = True
except Exception:
    import tkinter as ctk  # type: ignore
    _CTK = False

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import branding
from engine import (
    EngineConfig,
    PdfToMarkdownEngine,
    BACKENDS,
    BACKEND_ALIASES,
    SUPPORTED_EXTENSIONS,
)

_ENGINE_HELP = {
    "windows": "Fastest (~1s) · Lowest resources · Best for clean modern digital PDFs.",
    "fast":    "Balanced · Instant on clean pages, AI vision only on pages that fail quality check.",
    "docling": "High quality · Best Markdown headings, layout & tables · Medium speed & GPU/RAM.",
    "arabic":  "Maximum Arabic accuracy · Vision AI on every page (scanned/diacritized books) · Slowest, GPU heavy.",
    "mineru":  "Academic LaTeX & scientific formulas · Heavy · Requires optional .venv-mineru.",
    "english": "Marker/Surya full layout OCR for English books · Heavy (note: needs transformers<5).",
}

# Ordered from Fastest/Lightest -> Highest Quality/Heaviest, strictly filtered per language
_ARABIC_ENGINE_CHOICES: list[tuple[str, str]] = [
    ("windows", "1. Fastest · Digital / WinOCR"),
    ("fast",    "2. Balanced · Smart Auto"),
    ("docling", "3. High Quality · Headings & Tables"),
    ("arabic",  "4. Maximum · Deep Arabic AI (Slowest)"),
]

_ENGLISH_ENGINE_CHOICES: list[tuple[str, str]] = [
    ("windows", "1. Fastest · Digital Text"),
    ("fast",    "2. Balanced · Smart Layout"),
    ("docling", "3. High Quality · Tables & Reports"),
    ("mineru",  "4. Academic · LaTeX Papers (MinerU)"),
    ("english", "5. Layout OCR · Marker"),
]

_ENGINE_INFO_ROWS = {
    "Arabic": [
        ("1. Fastest · Digital / WinOCR", "windows", "⚡ ~1 sec / 45p", "Good (modern PDFs)", "Very Low (CPU)", "Modern digital Arabic PDFs & quick exports"),
        ("2. Balanced · Smart Auto", "fast", "⚡ Fast (AI only if needed)", "High", "Low–Medium", "Everyday Arabic & bilingual PDFs (Recommended)"),
        ("3. High Quality · Headings & Tables", "docling", "⏱ Medium", "Very High", "Medium (GPU)", "Structured docs, headings, tables & bilingual accuracy"),
        ("4. Maximum · Deep Arabic AI", "arabic", "🐢 Slowest (min/page)", "Highest (scanned)", "High (GPU VRAM)", "Scanned / classical diacritized Islamic books"),
    ],
    "English": [
        ("1. Fastest · Digital Text", "windows", "⚡ ~1 sec", "Basic (plain text)", "Very Low (CPU)", "Quick plain-text extraction"),
        ("2. Balanced · Smart Layout", "fast", "⚡ Fast", "High (Markdown)", "Low", "Standard digital English PDFs (Recommended)"),
        ("3. High Quality · Tables & Reports", "docling", "⏱ Medium", "Very High", "Medium (GPU)", "Complex tables, reports & clean headings"),
        ("4. Academic · LaTeX Papers", "mineru", "🐢 Slow", "Very High (math)", "High (isolated venv)", "Formula-heavy scientific papers"),
        ("5. Layout OCR · Marker", "english", "⏱ Medium–Slow", "High", "High (GPU)", "Scanned English books (needs transformers<5)"),
    ],
}

_MODEL_HELP = {
    "katib": "0.8B fp16 — fits in 4 GB VRAM",
    "qari":  "2B 4-bit — best for classical Arabic, slower on 4 GB GPU",
}

_FOOTNOTE_MODES = {
    "Obsidian footnotes (clickable)": (True, False),
    "Remove footnotes": (False, True),
    "Keep as-is (no change)": (False, False),
}


def _as_int(s: str) -> int:
    """Parse a page-range box; blank or junk means 'no limit'."""
    try:
        return max(0, int(str(s).strip()))
    except Exception:
        return 0


def _enable_windows_drag_drop(root, on_drop_cb):
    """Enable native Windows Drag & Drop (WM_DROPFILES) with zero external deps.
    Returns the WNDPROC callback reference (caller must keep it alive) or None.
    """
    if not sys.platform.startswith("win"):
        return None
    try:
        import ctypes.wintypes as wt

        shell32 = ctypes.windll.shell32
        user32 = ctypes.windll.user32
        GWL_WNDPROC = -4
        WM_DROPFILES = 0x0233

        WNDPROCTYPE = ctypes.WINFUNCTYPE(
            ctypes.c_longlong, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM
        )
        user32.SetWindowLongPtrW.restype = ctypes.c_longlong
        user32.SetWindowLongPtrW.argtypes = [wt.HWND, ctypes.c_int, ctypes.c_void_p]
        user32.CallWindowProcW.restype = ctypes.c_longlong
        user32.CallWindowProcW.argtypes = [
            ctypes.c_void_p, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM
        ]
        shell32.DragQueryFileW.argtypes = [
            wt.HANDLE, wt.UINT, wt.LPWSTR, wt.UINT
        ]
        shell32.DragQueryFileW.restype = wt.UINT
        shell32.DragFinish.argtypes = [wt.HANDLE]

        root.update_idletasks()
        hwnd = user32.GetParent(root.winfo_id()) or root.winfo_id()
        shell32.DragAcceptFiles(hwnd, True)

        old_proc = [0]

        def _wnd_proc(h, msg, wparam, lparam):
            if msg == WM_DROPFILES:
                try:
                    count = shell32.DragQueryFileW(wparam, 0xFFFFFFFF, None, 0)
                    if count > 0:
                        length = shell32.DragQueryFileW(wparam, 0, None, 0)
                        buf = ctypes.create_unicode_buffer(length + 1)
                        shell32.DragQueryFileW(wparam, 0, buf, length + 1)
                        dropped = buf.value
                        if dropped:
                            root.after(0, on_drop_cb, dropped)
                finally:
                    shell32.DragFinish(wparam)
                return 0
            return user32.CallWindowProcW(old_proc[0], h, msg, wparam, lparam)

        cb = WNDPROCTYPE(_wnd_proc)
        old_proc[0] = user32.SetWindowLongPtrW(
            hwnd, GWL_WNDPROC, ctypes.cast(cb, ctypes.c_void_p)
        )
        return cb
    except Exception:
        return None


def _open_folder(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception:
        pass


class App:
    def __init__(self):
        self.cfg = _load_cfg()
        self.theme_mode = self.cfg.get("appearance", "System")
        if self.theme_mode not in ("System", "Dark", "Light"):
            self.theme_mode = "System"

        # Give Windows Taskbar its own AppUserModelID so it shows Ink2MD's icon
        if sys.platform.startswith("win"):
            try:
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                    "AhmedAdelAllam.Ink2MD.App"
                )
            except Exception:
                pass

        if _CTK:
            ctk.set_appearance_mode(self.theme_mode)
            ctk.set_default_color_theme("blue")
            self.root = ctk.CTk()
        else:
            self.root = tk.Tk()

        self.root.title(branding.WINDOW_TITLE)
        self.root.geometry("740x700")
        self.root.minsize(680, 560)
        self._header_icon = None
        self._apply_window_icon()
        # CustomTkinter re-applies its default icon shortly after init on Windows
        self.root.after(220, self._apply_window_icon)

        self.q: "queue.Queue[tuple]" = queue.Queue()
        self.worker: threading.Thread | None = None
        self.stop = threading.Event()
        self._log_visible = True
        self._adv_open = False

        # Core state variables
        self.lang_mode_var = tk.StringVar(
            value=self.cfg.get("lang_mode", "Arabic")
        )
        # Arabic profiles: "standard" | "mixed" | "islamic"
        saved_profile = self.cfg.get("arabic_profile", "standard")
        if saved_profile not in ("standard", "mixed", "islamic"):
            saved_profile = "standard"
        self.arabic_profile_var = tk.StringVar(value=saved_profile)
        if saved_profile in ("mixed", "islamic"):
            self._adv_open = True

        saved_ocr = self.cfg.get("ocr", "fast")
        saved_ocr = BACKEND_ALIASES.get(saved_ocr, saved_ocr)
        if saved_ocr not in BACKENDS:
            saved_ocr = "fast"
        self.ocr_var = tk.StringVar(value=saved_ocr)
        self.ocr_label_var = tk.StringVar(value="")
        self._label_to_engine: dict[str, str] = {}
        self._engine_to_label: dict[str, str] = {}
        self._dnd_proc = None

        saved_model = self.cfg.get("arabic_model", "katib")
        if saved_model not in ("katib", "qari"):
            saved_model = "katib"
        self.armodel_var = tk.StringVar(value=saved_model)

        self.in_var = tk.StringVar()
        self.out_var = tk.StringVar(value=str(Path.cwd() / "output_md"))
        self.gpu_var = tk.BooleanVar(value=True)
        self.reflow_var = tk.BooleanVar(value=False)
        self.sym_var = tk.BooleanVar(value=(saved_profile == "islamic"))
        self.quran_var = tk.BooleanVar(value=False)
        self.fn_mode_var = tk.StringVar(value="Obsidian footnotes (clickable)")
        self.pfrom_var = tk.StringVar(value="")
        self.pto_var = tk.StringVar(value="")

        self._build_menu()
        self._build()
        self._sync_ui_state(apply_defaults=False)

        self.root.after(150, self._init_drag_drop)
        self.root.after(120, self._poll)
        self.root.after(400, self._first_run_prompt)

    # ---- Window Icon & Branding ---------------------------------------- #
    def _apply_window_icon(self):
        assets = Path(__file__).with_name("assets")
        ico = assets / "ink2md.ico"
        png = assets / "ink2md.png"
        try:
            if ico.is_file() and sys.platform.startswith("win"):
                self.root.iconbitmap(str(ico))
            elif png.is_file():
                img = tk.PhotoImage(file=str(png))
                self.root.iconphoto(True, img)
                self._tk_icon_ref = img
        except Exception:
            pass

    def _build_menu(self):
        menubar = tk.Menu(self.root)
        helpmenu = tk.Menu(menubar, tearoff=0)
        helpmenu.add_command(label="About", command=self._about)
        helpmenu.add_command(label="Author's website", command=branding.open_site)
        menubar.add_cascade(label="Help", menu=helpmenu)
        try:
            self.root.config(menu=menubar)
        except Exception:
            pass

    def _about(self):
        messagebox.showinfo(
            f"About {branding.APP_NAME}", branding.ABOUT_TEXT, parent=self.root
        )

    def _first_run_prompt(self):
        """Ask once, on the very first launch only."""
        if not branding.should_prompt():
            return
        win = tk.Toplevel(self.root)
        win.title(branding.APP_NAME)
        win.transient(self.root)
        win.resizable(False, False)
        win.grab_set()

        tk.Label(
            win, text=branding.FIRST_RUN_QUESTION, justify="left", padx=16, pady=12
        ).pack(anchor="w")
        dont_ask = tk.BooleanVar(value=False)
        tk.Checkbutton(win, text="Don't ask again", variable=dont_ask).pack(
            anchor="w", padx=16
        )

        def close(visit: bool):
            branding.mark_prompted()
            win.destroy()
            if visit:
                branding.open_site()

        row = tk.Frame(win)
        row.pack(pady=12)
        tk.Button(row, text="Yes", width=10, command=lambda: close(True)).grid(
            row=0, column=0, padx=6
        )
        tk.Button(row, text="No", width=10, command=lambda: close(False)).grid(
            row=0, column=1, padx=6
        )
        win.protocol("WM_DELETE_WINDOW", lambda: close(False))

    # ---- Helpers for styling ------------------------------------------- #
    def _sec_btn(self, parent, text: str, command, width: int = 72):
        if _CTK:
            return ctk.CTkButton(
                parent,
                text=text,
                command=command,
                width=width,
                height=30,
                fg_color=("#d8dde6", "#2f3640"),
                hover_color=("#c4ccd8", "#3d4654"),
                text_color=("#1a1f29", "#eef2f7"),
            )
        return tk.Button(parent, text=text, command=command, width=max(6, width // 9))

    def _toggle_theme(self):
        if not _CTK:
            return
        order = ["Light", "Dark", "System"]
        nxt = order[(order.index(self.theme_mode) + 1) % len(order)]
        self.theme_mode = nxt
        ctk.set_appearance_mode(nxt)
        self.theme_btn.configure(text=f"Theme: {nxt}")
        self._persist_cfg()

    def _persist_cfg(self):
        _save_cfg({
            "ocr": self.ocr_var.get(),
            "arabic_model": self.armodel_var.get(),
            "lang_mode": self.lang_mode_var.get(),
            "arabic_profile": self.arabic_profile_var.get(),
            "appearance": self.theme_mode,
        })

    # ---- Build UI ------------------------------------------------------ #
    def _build(self):
        Frame = ctk.CTkFrame if _CTK else tk.Frame
        Label = ctk.CTkLabel if _CTK else tk.Label
        Button = ctk.CTkButton if _CTK else tk.Button
        Entry = ctk.CTkEntry if _CTK else tk.Entry
        Check = ctk.CTkCheckBox if _CTK else tk.Checkbutton

        # 0) Header bar
        hdr = Frame(self.root, fg_color="transparent") if _CTK else Frame(self.root)
        hdr.pack(fill="x", padx=16, pady=(12, 4))

        if _CTK:
            png = Path(__file__).with_name("assets") / "ink2md.png"
            if png.is_file():
                try:
                    from PIL import Image
                    self._header_icon = ctk.CTkImage(
                        light_image=Image.open(png),
                        dark_image=Image.open(png),
                        size=(28, 28),
                    )
                    Label(hdr, text="", image=self._header_icon).pack(
                        side="left", padx=(0, 8)
                    )
                except Exception:
                    pass
            Label(
                hdr,
                text="Ink2MD",
                font=ctk.CTkFont(size=20, weight="bold"),
            ).pack(side="left")
            Label(
                hdr,
                text="  ·  Document to Obsidian Markdown",
                text_color=("gray40", "gray65"),
                font=ctk.CTkFont(size=12),
            ).pack(side="left", pady=(4, 0))
            self.theme_btn = self._sec_btn(
                hdr, f"Theme: {self.theme_mode}", self._toggle_theme, width=108
            )
            self.theme_btn.pack(side="right")
        else:
            Label(hdr, text="Ink2MD — Document to Obsidian Markdown",
                  font=("Segoe UI", 12, "bold")).pack(side="left")

        # 1) Card 1 — Files
        files_card = Frame(self.root, corner_radius=10) if _CTK else Frame(self.root)
        files_card.pack(fill="x", padx=16, pady=6)
        files_card.columnconfigure(1, weight=1)

        Label(files_card, text="Document / folder:").grid(
            row=0, column=0, sticky="w", padx=(12, 8), pady=(10, 5)
        )
        Entry(files_card, textvariable=self.in_var).grid(
            row=0, column=1, sticky="ew", padx=(0, 8), pady=(10, 5)
        )
        self._sec_btn(files_card, "File", self._pick_file, width=68).grid(
            row=0, column=2, padx=(0, 6), pady=(10, 5)
        )
        self._sec_btn(files_card, "Folder", self._pick_dir, width=68).grid(
            row=0, column=3, padx=(0, 12), pady=(10, 5)
        )

        Label(files_card, text="Output folder:").grid(
            row=1, column=0, sticky="w", padx=(12, 8), pady=(5, 10)
        )
        Entry(files_card, textvariable=self.out_var).grid(
            row=1, column=1, sticky="ew", padx=(0, 8), pady=(5, 10)
        )
        self._sec_btn(files_card, "Browse", self._pick_out, width=68).grid(
            row=1, column=2, padx=(0, 6), pady=(5, 10)
        )
        self._sec_btn(files_card, "Open", self._open_out, width=68).grid(
            row=1, column=3, padx=(0, 12), pady=(5, 10)
        )

        # 2) Card 2 — Document Language & Progressive Arabic Profile
        mode_card = Frame(self.root, corner_radius=10) if _CTK else Frame(self.root)
        mode_card.pack(fill="x", padx=16, pady=6)

        lang_row = (
            Frame(mode_card, fg_color="transparent") if _CTK else Frame(mode_card)
        )
        lang_row.pack(fill="x", padx=12, pady=(10, 6))

        Label(
            lang_row,
            text="Document language:",
            font=ctk.CTkFont(weight="bold") if _CTK else None,
        ).pack(side="left", padx=(0, 12))

        if _CTK:
            self.lang_seg = ctk.CTkSegmentedButton(
                lang_row,
                values=["English", "Arabic"],
                variable=self.lang_mode_var,
                command=self._on_lang_change,
                width=220,
            )
            self.lang_seg.pack(side="left")
        else:
            for val in ("English", "Arabic"):
                tk.Radiobutton(
                    lang_row,
                    text=val,
                    value=val,
                    variable=self.lang_mode_var,
                    command=lambda v=val: self._on_lang_change(v),
                ).pack(side="left", padx=6)

        # Arabic sub-panel (hidden when English is selected)
        self.arabic_panel = (
            Frame(mode_card, fg_color="transparent") if _CTK else Frame(mode_card)
        )

        ar_main_row = (
            Frame(self.arabic_panel, fg_color="transparent")
            if _CTK
            else Frame(self.arabic_panel)
        )
        ar_main_row.pack(fill="x", padx=12, pady=(2, 6))

        Label(ar_main_row, text="Arabic type:").pack(side="left", padx=(0, 10))
        self.btn_ar_std = Button(
            ar_main_row,
            text="Standard Arabic",
            width=150 if _CTK else 18,
            command=self._select_ar_standard,
        )
        self.btn_ar_std.pack(side="left", padx=(0, 8))

        self.btn_ar_adv = Button(
            ar_main_row,
            text="Advanced ▾",
            width=115 if _CTK else 14,
            command=self._toggle_advanced,
        )
        self.btn_ar_adv.pack(side="left")

        # Advanced Arabic sub-row (only visible when Advanced is expanded)
        self.adv_panel = (
            Frame(
                self.arabic_panel,
                corner_radius=8,
                fg_color=("#e8edf5", "#232933"),
            )
            if _CTK
            else Frame(self.arabic_panel, bd=1, relief="groove")
        )

        adv_btns = (
            Frame(self.adv_panel, fg_color="transparent")
            if _CTK
            else Frame(self.adv_panel)
        )
        adv_btns.pack(fill="x", padx=10, pady=(8, 6))

        self.btn_ar_mixed = Button(
            adv_btns,
            text="Arabic mixed with English",
            width=195 if _CTK else 24,
            command=self._select_ar_mixed,
        )
        self.btn_ar_mixed.pack(side="left", padx=(0, 8))

        self.btn_ar_islamic = Button(
            adv_btns,
            text="Islamic Heritage (Quran & ﷺ)",
            width=215 if _CTK else 26,
            command=self._select_ar_islamic,
        )
        self.btn_ar_islamic.pack(side="left")

        # Islamic Heritage specific options (ONLY visible for Islamic Heritage)
        self.islamic_opts = (
            Frame(self.adv_panel, fg_color="transparent")
            if _CTK
            else Frame(self.adv_panel)
        )
        Check(
            self.islamic_opts,
            text="Correct Quran verses (Uthmani)",
            variable=self.quran_var,
        ).pack(side="left", padx=(0, 16), pady=(2, 8))
        Check(
            self.islamic_opts,
            text="Fix symbols (ﷺ)",
            variable=self.sym_var,
        ).pack(side="left", pady=(2, 8))

        # 3) Card 3 — Engine, Footnotes & Page Range
        opts_card = Frame(self.root, corner_radius=10) if _CTK else Frame(self.root)
        opts_card.pack(fill="x", padx=16, pady=6)
        opts_card.columnconfigure(1, weight=1)

        # Row 0: OCR Engine + Use GPU + Reflow
        Label(opts_card, text="OCR engine:").grid(
            row=0, column=0, sticky="w", padx=(12, 8), pady=(10, 4)
        )
        eng_right = (
            Frame(opts_card, fg_color="transparent") if _CTK else Frame(opts_card)
        )
        eng_right.grid(row=0, column=1, sticky="ew", padx=(0, 12), pady=(10, 4))

        if _CTK:
            self.ocr_menu = ctk.CTkOptionMenu(
                eng_right,
                values=[lbl for _, lbl in _ARABIC_ENGINE_CHOICES],
                variable=self.ocr_label_var,
                command=self._on_engine_label,
                width=270,
            )
            self.ocr_menu.pack(side="left", padx=(0, 8))
        else:
            self.ocr_menu = tk.OptionMenu(
                eng_right,
                self.ocr_label_var,
                *[lbl for _, lbl in _ARABIC_ENGINE_CHOICES],
                command=self._on_engine_label,
            )
            self.ocr_menu.pack(side="left", padx=(0, 8))

        self._sec_btn(
            eng_right, "ⓘ", self._show_engine_info, width=32
        ).pack(side="left", padx=(0, 16))

        Check(eng_right, text="Use GPU (Faster)", variable=self.gpu_var).pack(
            side="left", padx=(0, 12)
        )
        Check(eng_right, text="Merge broken lines", variable=self.reflow_var).pack(
            side="left"
        )

        # Row 1: Engine 1-line description
        self.engine_hint = Label(
            opts_card,
            text=_ENGINE_HELP.get(self.ocr_var.get(), ""),
            text_color=("gray35", "gray68") if _CTK else "gray35",
            font=ctk.CTkFont(size=11) if _CTK else None,
        )
        self.engine_hint.grid(
            row=1, column=0, columnspan=2, sticky="w", padx=12, pady=(0, 6)
        )

        # Row 2: Arabic Vision Model (shown ONLY in Arabic mode + fast/arabic engine)
        self.model_row = (
            Frame(opts_card, fg_color="transparent") if _CTK else Frame(opts_card)
        )
        Label(self.model_row, text="Arabic model:").pack(side="left", padx=(0, 10))
        if _CTK:
            ctk.CTkOptionMenu(
                self.model_row,
                values=["katib", "qari"],
                variable=self.armodel_var,
                command=self._on_model,
                width=110,
            ).pack(side="left", padx=(0, 10))
        else:
            tk.OptionMenu(
                self.model_row, self.armodel_var, "katib", "qari",
                command=self._on_model,
            ).pack(side="left", padx=(0, 10))
        self.model_hint = Label(
            self.model_row,
            text=_MODEL_HELP[self.armodel_var.get()],
            text_color=("gray35", "gray68") if _CTK else "gray35",
            font=ctk.CTkFont(size=11) if _CTK else None,
        )
        self.model_hint.pack(side="left")

        # Row 3: Footnotes + Page Range (compact & aligned)
        bottom_opts = (
            Frame(opts_card, fg_color="transparent") if _CTK else Frame(opts_card)
        )
        bottom_opts.grid(
            row=3, column=0, columnspan=2, sticky="ew", padx=12, pady=(4, 10)
        )

        Label(bottom_opts, text="Footnotes:").pack(side="left", padx=(0, 8))
        fn_choices = list(_FOOTNOTE_MODES.keys())
        if _CTK:
            ctk.CTkOptionMenu(
                bottom_opts,
                values=fn_choices,
                variable=self.fn_mode_var,
                width=215,
            ).pack(side="left", padx=(0, 18))
        else:
            tk.OptionMenu(bottom_opts, self.fn_mode_var, *fn_choices).pack(
                side="left", padx=(0, 22)
            )

        Label(bottom_opts, text="Pages:").pack(side="left", padx=(0, 6))
        Entry(bottom_opts, textvariable=self.pfrom_var, width=54).pack(side="left")
        Label(bottom_opts, text="to").pack(side="left", padx=6)
        Entry(bottom_opts, textvariable=self.pto_var, width=54).pack(side="left")
        Label(
            bottom_opts,
            text="  (blank = all)",
            text_color=("gray40", "gray65") if _CTK else "gray40",
            font=ctk.CTkFont(size=11) if _CTK else None,
        ).pack(side="left")

        # 4) Action bar (Primary Start / Secondary Pause / Toggle Log)
        act = Frame(self.root, fg_color="transparent") if _CTK else Frame(self.root)
        act.pack(fill="x", padx=16, pady=(6, 4))

        if _CTK:
            self.start_btn = ctk.CTkButton(
                act,
                text="Start / Resume",
                command=self._start,
                width=170,
                height=36,
                font=ctk.CTkFont(size=13, weight="bold"),
                fg_color="#1f8b4c",
                hover_color="#18713d",
            )
            self.pause_btn = ctk.CTkButton(
                act,
                text="Pause",
                command=self._pause,
                width=100,
                height=36,
                fg_color=("#cbd2dc", "#3a424e"),
                hover_color=("#b7c0cc", "#4b5563"),
                text_color=("#1a1f29", "#eef2f7"),
            )
        else:
            self.start_btn = Button(act, text="Start / Resume", command=self._start)
            self.pause_btn = Button(act, text="Pause", command=self._pause)

        self.start_btn.pack(side="left", padx=(0, 8))
        self.pause_btn.pack(side="left")
        self.pause_btn.configure(state="disabled")

        self.log_btn = self._sec_btn(act, "Hide Log", self._toggle_log, width=86)
        self.log_btn.pack(side="right")

        # 5) Progress & Status
        prog = Frame(self.root, fg_color="transparent") if _CTK else Frame(self.root)
        prog.pack(fill="x", padx=16, pady=(4, 4))

        if _CTK:
            self.bar = ctk.CTkProgressBar(prog, height=10)
            self.bar.set(0.0)
            self.bar.pack(fill="x", pady=(0, 4))
        else:
            self.bar = ttk.Progressbar(prog, mode="determinate", maximum=100)
            self.bar.pack(fill="x", pady=(0, 4))

        self.status = Label(
            prog,
            text="Ready",
            font=ctk.CTkFont(size=12) if _CTK else None,
        )
        self.status.pack(anchor="w")

        # 6) Log area (themed in CTk)
        self.log_frame = (
            Frame(self.root, fg_color="transparent") if _CTK else Frame(self.root)
        )
        self.log_frame.pack(fill="both", expand=True, padx=16, pady=(2, 4))

        if _CTK:
            self.log = ctk.CTkTextbox(
                self.log_frame,
                height=140,
                wrap="word",
                font=ctk.CTkFont(family="Segoe UI", size=14),
            )
            self.log.pack(fill="both", expand=True)
        else:
            self.log = tk.Text(
                self.log_frame, height=12, wrap="word", font=("Segoe UI", 12)
            )
            self.log.pack(fill="both", expand=True)
        self._say(
            "Drag & drop a file or folder here (or use File / Folder above), then click 'Start / Resume'."
        )

        # 7) Footer
        foot = Frame(self.root, fg_color="transparent") if _CTK else Frame(self.root)
        foot.pack(fill="x", padx=16, pady=(2, 10))
        Label(
            foot,
            text=f"Made by {branding.AUTHOR} · ",
            font=ctk.CTkFont(size=11) if _CTK else None,
            text_color=("gray40", "gray65") if _CTK else None,
        ).pack(side="left")

        if _CTK:
            link = ctk.CTkLabel(
                foot,
                text=branding.SITE_LABEL,
                text_color=("#1a6fd4", "#58a6ff"),
                cursor="hand2",
                font=ctk.CTkFont(size=11, underline=True),
            )
            link.pack(side="left")
        else:
            link = tk.Label(
                foot, text=branding.SITE_LABEL, fg="#1a6fd4", cursor="hand2"
            )
            link.pack(side="left")
        link.bind("<Button-1>", lambda _e: branding.open_site())

    # ---- Mode & Progressive-Disclosure Logic --------------------------- #
    def _style_choice_btn(self, btn, active: bool):
        if not _CTK:
            btn.configure(relief="sunken" if active else "raised")
            return
        if active:
            btn.configure(
                fg_color=("#1f6aa5", "#1f6aa5"),
                hover_color=("#185687", "#185687"),
                text_color="#ffffff",
            )
        else:
            btn.configure(
                fg_color=("#d8dde6", "#2f3640"),
                hover_color=("#c4ccd8", "#3d4654"),
                text_color=("#1a1f29", "#eef2f7"),
            )

    def _on_lang_change(self, _val=None):
        self._sync_ui_state(apply_defaults=True)

    def _select_ar_standard(self):
        self.arabic_profile_var.set("standard")
        self._adv_open = False
        self._sync_ui_state(apply_defaults=True)

    def _toggle_advanced(self):
        self._adv_open = not self._adv_open
        if self._adv_open and self.arabic_profile_var.get() == "standard":
            self.arabic_profile_var.set("mixed")
        self._sync_ui_state(apply_defaults=True)

    def _select_ar_mixed(self):
        self.arabic_profile_var.set("mixed")
        self._adv_open = True
        self._sync_ui_state(apply_defaults=True)

    def _select_ar_islamic(self):
        self.arabic_profile_var.set("islamic")
        self._adv_open = True
        self._sync_ui_state(apply_defaults=True)

    def _sync_ui_state(self, apply_defaults: bool = False):
        is_arabic = self.lang_mode_var.get() == "Arabic"
        profile = self.arabic_profile_var.get()

        # 1) Show/hide Arabic panel and Advanced / Islamic sub-panels
        if is_arabic:
            self.arabic_panel.pack(fill="x", pady=(0, 8))
            self._style_choice_btn(self.btn_ar_std, profile == "standard")
            self._style_choice_btn(
                self.btn_ar_adv, self._adv_open or profile in ("mixed", "islamic")
            )
            self.btn_ar_adv.configure(
                text="Advanced ▴" if self._adv_open else "Advanced ▾"
            )

            if self._adv_open:
                self.adv_panel.pack(fill="x", padx=12, pady=(2, 4))
                self._style_choice_btn(self.btn_ar_mixed, profile == "mixed")
                self._style_choice_btn(self.btn_ar_islamic, profile == "islamic")
                if profile == "islamic":
                    self.islamic_opts.pack(fill="x", padx=10, pady=(0, 4))
                else:
                    self.islamic_opts.pack_forget()
            else:
                self.adv_panel.pack_forget()
        else:
            self.arabic_panel.pack_forget()

        # 2) Apply smart profile defaults when the user clicks a mode
        if apply_defaults:
            if not is_arabic:
                self.quran_var.set(False)
                self.sym_var.set(False)
                if self.ocr_var.get() == "arabic":
                    self.ocr_var.set("fast")
            elif profile == "standard":
                self.quran_var.set(False)
                self.sym_var.set(False)
                self.ocr_var.set("fast")
            elif profile == "mixed":
                self.quran_var.set(False)
                self.sym_var.set(False)
                self.ocr_var.set("fast")
            elif profile == "islamic":
                self.sym_var.set(True)
                self.quran_var.set(True)
                self.armodel_var.set("qari")
                if self.ocr_var.get() not in ("fast", "arabic"):
                    self.ocr_var.set("arabic")

        # 3) Update OCR engine dropdown choices per language (Fastest -> Highest Quality)
        choices = _ARABIC_ENGINE_CHOICES if is_arabic else _ENGLISH_ENGINE_CHOICES
        self._engine_to_label = {k: lbl for k, lbl in choices}
        self._label_to_engine = {lbl: k for k, lbl in choices}
        allowed_keys = [k for k, _ in choices]
        if self.ocr_var.get() not in allowed_keys:
            self.ocr_var.set("fast" if "fast" in allowed_keys else allowed_keys[0])
        cur_label = self._engine_to_label[self.ocr_var.get()]
        self.ocr_label_var.set(cur_label)

        labels = [lbl for _, lbl in choices]
        if _CTK:
            self.ocr_menu.configure(values=labels)
        else:
            menu = self.ocr_menu["menu"]
            menu.delete(0, "end")
            for lbl in labels:
                menu.add_command(
                    label=lbl,
                    command=lambda v=lbl: (
                        self.ocr_label_var.set(v),
                        self._on_engine_label(v),
                    ),
                )

        # 4) Show Arabic vision model row ONLY when Arabic + (fast or arabic)
        show_model = is_arabic and self.ocr_var.get() in ("fast", "arabic")
        if show_model:
            self.model_row.grid(
                row=2, column=0, columnspan=2, sticky="w", padx=12, pady=(2, 6)
            )
        else:
            self.model_row.grid_forget()

        self._on_engine()
        self._on_model()

    def _init_drag_drop(self):
        self._dnd_proc = _enable_windows_drag_drop(self.root, self._on_drop)

    def _on_drop(self, path_str: str):
        p = Path(path_str.strip())
        if not p.exists():
            return
        if p.is_file() and p.suffix.lower() not in SUPPORTED_EXTENSIONS:
            self._say(f"! Unsupported file type dropped: {p.name}")
            return
        self.in_var.set(str(p))
        kind = "folder" if p.is_dir() else "file"
        self._say(f"Dropped {kind}: {p.name} — ready. Click 'Start / Resume'.")
        self.status.configure(text=f"Ready: {p.name}")

    def _on_engine_label(self, label: str):
        eng = self._label_to_engine.get(label)
        if eng:
            self.ocr_var.set(eng)
        self._on_engine()

    def _show_engine_info(self):
        lang = self.lang_mode_var.get()
        rows = _ENGINE_INFO_ROWS.get(lang, _ENGINE_INFO_ROWS["Arabic"])
        lines = [
            f"OCR Engines for {lang} (ordered Fastest → Highest Quality):",
            "",
        ]
        for label, key, speed, quality, res, best in rows:
            lines.append(f"{label}  [{key}]")
            lines.append(f"  Speed: {speed}  |  Quality: {quality}  |  Resources: {res}")
            lines.append(f"  Best for: {best}")
            lines.append("")
        lines.append("─" * 44)
        lines.append("Quick Options Guide:")
        lines.append("• Use GPU (Faster): Uses your NVIDIA graphics card to speed up AI OCR.")
        lines.append("• Merge broken lines: Joins hard line breaks into smooth paragraphs.")
        lines.append("• Footnotes:")
        lines.append("   - Obsidian footnotes (clickable): turns (1) into clickable [^1] links.")
        lines.append("   - Remove footnotes: deletes footnotes & reference numbers cleanly.")
        lines.append("   - Keep as-is (no change): leaves footnotes untouched as plain text.")
        messagebox.showinfo(
            f"OCR Engines & Options Guide ({lang})",
            "\n".join(lines).strip(),
            parent=self.root,
        )

    def _toggle_log(self):
        self._log_visible = not self._log_visible
        if self._log_visible:
            self.log_frame.pack(fill="both", expand=True, padx=16, pady=(2, 4))
            self.log_btn.configure(text="Hide Log")
        else:
            self.log_frame.pack_forget()
            self.log_btn.configure(text="Show Log")

    # ---- File pickers -------------------------------------------------- #
    def _pick_file(self):
        p = filedialog.askopenfilename(filetypes=[
            ("All supported", "*.pdf *.docx *.pptx *.xlsx *.html *.htm *.epub"),
            ("PDF", "*.pdf"),
            ("Office & Web", "*.docx *.pptx *.xlsx *.html *.htm *.epub"),
        ])
        if p:
            self.in_var.set(p)

    def _pick_dir(self):
        p = filedialog.askdirectory()
        if p:
            self.in_var.set(p)

    def _pick_out(self):
        p = filedialog.askdirectory()
        if p:
            self.out_var.set(p)

    def _open_out(self):
        _open_folder(Path(self.out_var.get().strip() or "output_md"))

    def _say(self, msg: str):
        self.log.insert("end", msg + "\n")
        self.log.see("end")

    # ---- Engine callbacks & Run ---------------------------------------- #
    def _collect(self, target: Path) -> list[Path]:
        if target.is_file() and target.suffix.lower() in SUPPORTED_EXTENSIONS:
            return [target]
        if target.is_dir():
            return sorted(
                p for p in target.rglob("*")
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            )
        return []

    def _on_model(self, *_):
        try:
            self.model_hint.configure(
                text=_MODEL_HELP.get(self.armodel_var.get(), "")
            )
        except Exception:
            pass

    def _on_engine(self, *_):
        try:
            self.engine_hint.configure(
                text=_ENGINE_HELP.get(self.ocr_var.get(), "")
            )
            is_arabic = self.lang_mode_var.get() == "Arabic"
            if is_arabic and self.ocr_var.get() in ("fast", "arabic"):
                self.model_row.grid(
                    row=2, column=0, columnspan=2, sticky="w", padx=12, pady=(2, 6)
                )
            else:
                self.model_row.grid_forget()
        except Exception:
            pass

    def _pause(self):
        self.stop.set()
        self.pause_btn.configure(state="disabled")
        self.status.configure(text="Pausing after current page...")

    def _set_progress(self, frac: float):
        frac = max(0.0, min(1.0, frac))
        if _CTK:
            self.bar.set(frac)
        else:
            self.bar["value"] = frac * 100.0

    def _build_engine_config(self) -> EngineConfig:
        is_arabic = self.lang_mode_var.get() == "Arabic"
        profile = self.arabic_profile_var.get()
        if not is_arabic:
            langs = ["en"]
            fix_bidi = False
            correct_quran = False
            fix_symbols = False
        elif profile == "standard":
            langs = ["ar"]
            fix_bidi = True
            correct_quran = False
            fix_symbols = False
        elif profile == "mixed":
            langs = ["ar", "en"]
            fix_bidi = True
            correct_quran = False
            fix_symbols = False
        else:  # "islamic"
            langs = ["ar"]
            fix_bidi = True
            correct_quran = self.quran_var.get()
            fix_symbols = self.sym_var.get()

        fix_fn, strip_fn = _FOOTNOTE_MODES.get(
            self.fn_mode_var.get(), (True, False)
        )
        return EngineConfig(
            languages=langs,
            use_gpu=self.gpu_var.get(),
            ocr_backend=self.ocr_var.get(),
            arabic_model=self.armodel_var.get(),
            page_start=_as_int(self.pfrom_var.get()),
            page_end=_as_int(self.pto_var.get()),
            correct_quran=correct_quran,
            reflow_lines=self.reflow_var.get(),
            fix_symbols=fix_symbols,
            fix_arabic_bidi=fix_bidi,
            fix_footnotes=fix_fn,
            strip_footnotes=strip_fn,
        )

    def _start(self):
        if self.worker and self.worker.is_alive():
            return
        src = Path(self.in_var.get().strip())
        pdfs = self._collect(src)
        if not pdfs:
            self._say("! No supported files found.")
            return

        self.stop.clear()
        self.start_btn.configure(state="disabled")
        self.pause_btn.configure(state="normal")
        self._set_progress(0.0)
        self._persist_cfg()

        cfg = self._build_engine_config()
        out_dir = Path(self.out_var.get().strip() or "output_md")
        self.worker = threading.Thread(
            target=self._run, args=(pdfs, out_dir, cfg), daemon=True
        )
        self.worker.start()

    def _run(self, pdfs, out_dir, cfg):
        from engine import PauseRequested

        def cb(i, total, stage):
            self.q.put(("progress", i, total, stage))

        try:
            engine = PdfToMarkdownEngine(cfg)
            self.q.put(("log", f"Device: {engine.device} | Files: {len(pdfs)} | Engine: {cfg.ocr_backend}"))
            for idx, pdf in enumerate(pdfs, 1):
                if cfg.resume and (out_dir / (pdf.stem + ".md")).exists():
                    self.q.put(("log", f"[{idx}/{len(pdfs)}] {pdf.name} - already done"))
                    continue
                self.q.put(("log", f"[{idx}/{len(pdfs)}] {pdf.name} ..."))
                try:
                    res = engine.convert(
                        pdf, out_dir, progress_cb=cb, stop_event=self.stop
                    )
                except PauseRequested as pr:
                    self.q.put(("paused", str(pr)))
                    return
                self.q.put((
                    "log",
                    f"    OK  {res.output.name} | {res.engine_used} "
                    f"| {res.pages} pages | {res.seconds}s",
                ))
            self.q.put(("done", str(out_dir)))
        except Exception as exc:
            self.q.put(("error", str(exc)))

    # ---- Update UI from main thread ------------------------------------ #
    def _poll(self):
        try:
            while True:
                item = self.q.get_nowait()
                kind = item[0]
                if kind == "progress":
                    _, i, total, stage = item
                    if total:
                        frac = i / total
                        self._set_progress(frac)
                        pct = int(round(frac * 100))
                        self.status.configure(text=f"{stage}  ·  {i}/{total} ({pct}%)")
                    else:
                        self.status.configure(text=stage)
                elif kind == "log":
                    self._say(item[1])
                elif kind == "done":
                    self._set_progress(1.0)
                    self.status.configure(text="Done ✓")
                    self._say(f"Saved to: {item[1]}")
                    self.start_btn.configure(state="normal")
                    self.pause_btn.configure(state="disabled")
                elif kind == "paused":
                    self.status.configure(text="Paused — progress saved")
                    self._say(f"Paused: {item[1]}  (click Start / Resume to continue)")
                    self.start_btn.configure(state="normal")
                    self.pause_btn.configure(state="disabled")
                elif kind == "error":
                    self.status.configure(text="Error")
                    self._say(f"! Error: {item[1]}")
                    self.start_btn.configure(state="normal")
                    self.pause_btn.configure(state="disabled")
        except queue.Empty:
            pass
        self.root.after(120, self._poll)

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    App().run()
