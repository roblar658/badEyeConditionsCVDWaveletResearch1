"""Ryddig, DPI-bevisst Tkinter GUI for CVD-Tilpasset Wavelet vs. DCT Pipeline med CVD-MAC."""

import os
import sys
import threading
from typing import Dict, List, Optional
import numpy as np
from PIL import Image

from src.models import TransformResult, BDRateResult
from src.cvd import CVD_PROFILES, CVD_PIPELINE_CONFIG
from src.transforms import TRANSFORM_NAMES, WAVELET_INFO
from src.pipeline import (
    generate_synthetic_test_image,
    list_asset_images,
    evaluate_all_transforms,
    run_full_wavelet_benchmark,
    run_rd_and_bdrate_analysis,
    export_transform_results_csv,
    export_bdrate_csv,
)
from src.visualization import (
    plot_image_and_wavelet,
    plot_transforms_comparison,
    plot_cvd_matrix,
    plot_rd_curves,
)

BG_APP = "#EEF2F6"
BG_CARD = "#FFFFFF"
BG_HEADER = "#0F172A"
BG_TABBAR = "#E2E8F0"
BORDER_COLOR = "#CBD5E1"
TEXT_PRIMARY = "#0F172A"
TEXT_SECONDARY = "#475569"
TEXT_MUTED = "#64748B"
ACCENT_BLUE = "#2563EB"
ACCENT_BLUE_HOVER = "#1D4ED8"
ACCENT_TEAL = "#0F766E"
ACCENT_TEAL_HOVER = "#115E59"
ACCENT_PURPLE = "#6D28D9"
ACCENT_PURPLE_HOVER = "#5B21B6"
ACCENT_GREEN = "#059669"
ACCENT_RED = "#DC2626"


def _enable_windows_dpi_awareness() -> None:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass


def launch_gui() -> None:
    _enable_windows_dpi_awareness()

    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox, font as tkfont
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    class CVDWaveletApp(tk.Tk):
        def __init__(self) -> None:
            super().__init__()
            self.title("CVD-Tilpasset Wavelet vs. DCT Pipeline (CVD-MAC)")
            self.configure(bg=BG_APP)

            try:
                self._dpi_scale = max(1.0, min(2.25, float(self.winfo_fpixels("1i")) / 96.0))
            except Exception:
                self._dpi_scale = 1.0

            sw = self.winfo_screenwidth()
            sh = self.winfo_screenheight()
            win_w = min(int(round(1280 * self._dpi_scale)), int(sw * 0.94))
            win_h = min(int(round(790 * self._dpi_scale)), int(sh * 0.88))
            min_w = min(int(round(940 * self._dpi_scale)), int(sw * 0.85))
            min_h = min(int(round(600 * self._dpi_scale)), int(sh * 0.80))
            self.geometry(f"{win_w}x{win_h}+{max(0, (sw - win_w) // 2)}+{max(0, (sh - win_h) // 2 - 12)}")
            self.minsize(min_w, min_h)
            self._sidebar_width = min(int(round(330 * self._dpi_scale)), max(285, int(win_w * 0.34)))

            self.assets_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "assets", "bilder"))
            self.asset_list = list_asset_images(self.assets_dir)
            default_item = next(
                (a for a in self.asset_list if a[0].startswith("ai_")),
                self.asset_list[0] if self.asset_list else None,
            )
            if default_item:
                im0 = Image.open(default_item[1]).convert("RGB")
                im0.thumbnail((384, 384), Image.LANCZOS)
                self.rgb_image = np.array(im0, dtype=np.uint8)
                self.image_source_name = f"{default_item[0]} ({im0.width}×{im0.height})"
                self._default_asset_name = default_item[0]
            else:
                self.rgb_image = generate_synthetic_test_image(256, 256)
                self.image_source_name = "Innebygd testbilde (256×256)"
                self._default_asset_name = ""

            self.current_outputs: Dict[str, Dict] = {}
            self.current_results: List[TransformResult] = []
            self.all_outputs: Dict[str, Dict[str, Dict]] = {}
            self.all_results: List[TransformResult] = []
            self.rd_results: List[TransformResult] = []
            self.bd_results: List[BDRateResult] = []
            self._busy = False
            self._active_tab = 0
            self._wrap_widgets: List[tk.Widget] = []
            self._sort_reverse: Dict[str, bool] = {}

            self._setup_styles()
            self._build_layout()
            self._select_tab(0)
            self._run_single_async()

        def _setup_styles(self) -> None:
            style = ttk.Style(self)
            try:
                style.theme_use("clam")
            except Exception:
                pass
            style.configure(
                "TCombobox",
                fieldbackground="#FFFFFF",
                background="#F1F5F9",
                foreground=TEXT_PRIMARY,
                selectbackground=ACCENT_BLUE,
                selectforeground="#FFFFFF",
                padding=4,
            )
            style.map("TCombobox", fieldbackground=[("readonly", "#FFFFFF")], foreground=[("readonly", TEXT_PRIMARY)])
            style.configure(
                "Horizontal.TProgressbar",
                troughcolor="#E2E8F0",
                background=ACCENT_BLUE,
                bordercolor="#CBD5E1",
                lightcolor=ACCENT_BLUE,
                darkcolor=ACCENT_BLUE,
                thickness=8,
            )
            base_font = tkfont.Font(family="Segoe UI", size=9)
            row_h = max(int(round(26 * self._dpi_scale)), base_font.metrics("linespace") + 10)
            style.configure(
                "Clean.Treeview",
                background="#FFFFFF",
                fieldbackground="#FFFFFF",
                foreground=TEXT_PRIMARY,
                rowheight=row_h,
                font=("Segoe UI", 9),
                borderwidth=0,
            )
            style.configure(
                "Clean.Treeview.Heading",
                background="#E2E8F0",
                foreground=TEXT_PRIMARY,
                font=("Segoe UI", 9, "bold"),
                relief="flat",
                padding=(6, 6),
            )
            style.map("Clean.Treeview", background=[("selected", "#DBEAFE")], foreground=[("selected", TEXT_PRIMARY)])
            style.map("Clean.Treeview.Heading", background=[("active", "#CBD5E1")])

        def _make_card(self, parent: tk.Widget, title: str) -> tk.Frame:
            card = tk.Frame(parent, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
            card.pack(fill="x", padx=2, pady=(0, 8))
            tk.Label(
                card, text=title, bg="#F8FAFC", fg=TEXT_PRIMARY,
                font=("Segoe UI", 9, "bold"), anchor="w", padx=10, pady=5,
            ).pack(fill="x")
            tk.Frame(card, bg="#E2E8F0", height=1).pack(fill="x")
            body = tk.Frame(card, bg=BG_CARD, padx=10, pady=8)
            body.pack(fill="x")
            return body

        def _make_flat_button(
            self, parent: tk.Widget, text: str, command,
            bg: str = "#F1F5F9", fg: str = TEXT_PRIMARY, hover_bg: str = "#E2E8F0",
            bold: bool = False, pady: int = 5,
        ) -> tk.Button:
            btn = tk.Button(
                parent, text=text, command=command, bg=bg, fg=fg,
                activebackground=hover_bg, activeforeground=fg,
                font=("Segoe UI", 9, "bold" if bold else "normal"),
                relief="flat", bd=0, cursor="hand2", padx=8, pady=pady,
                highlightbackground=BORDER_COLOR if bg.startswith("#F") else bg,
                highlightthickness=1,
            )
            btn.bind("<Enter>", lambda _e: btn.configure(bg=hover_bg))
            btn.bind("<Leave>", lambda _e: btn.configure(bg=bg))
            return btn

        def _build_layout(self) -> None:
            # Topp-banner (dynamisk høyde, klipper aldri på HiDPI)
            header = tk.Frame(self, bg=BG_HEADER, padx=16, pady=10)
            header.pack(fill="x", side="top")

            hdr_left = tk.Frame(header, bg=BG_HEADER)
            hdr_left.pack(side="left", fill="x", expand=True)
            tk.Label(
                hdr_left, text="CVD-Tilpasset Wavelet vs. DCT Pipeline",
                bg=BG_HEADER, fg="#FFFFFF", font=("Segoe UI", 12, "bold"), anchor="w",
            ).pack(anchor="w", pady=(0, 2))
            tk.Label(
                hdr_left, text="7 ulike multi-level wavelets mot 8×8 DCT med vinnerkoderen CVD-MAC på tvers av 5 synsprofiler",
                bg=BG_HEADER, fg="#CBD5E1", font=("Segoe UI", 9), anchor="w",
            ).pack(anchor="w")

            self.lbl_hdr_badge = tk.Label(
                header, text="Klar", bg="#1E293B", fg="#E2E8F0",
                font=("Segoe UI", 9, "bold"), padx=12, pady=5,
            )
            self.lbl_hdr_badge.pack(side="right", anchor="center", padx=(12, 0))

            # Hovedområde
            main = tk.Frame(self, bg=BG_APP)
            main.pack(fill="both", expand=True, padx=10, pady=10)

            # Venstre kontrollpanel (rullbart + fast bunnlinje)
            sidebar = tk.Frame(main, bg=BG_APP, width=self._sidebar_width)
            sidebar.pack(side="left", fill="y", padx=(0, 10))
            sidebar.pack_propagate(False)

            footer = tk.Frame(sidebar, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=8, pady=8)
            footer.pack(side="bottom", fill="x", pady=(6, 0))
            self._make_flat_button(footer, "Eksporter CSV", self._export_csv, pady=5).pack(side="left", expand=True, fill="x", padx=(0, 4))
            self._make_flat_button(footer, "Lagre figur (PNG)", self._save_current_fig, pady=5).pack(side="left", expand=True, fill="x", padx=(4, 0))

            scroll_wrap = tk.Frame(sidebar, bg=BG_APP)
            scroll_wrap.pack(side="top", fill="both", expand=True)

            self.side_canvas = tk.Canvas(scroll_wrap, bg=BG_APP, highlightthickness=0, bd=0)
            side_vsb = ttk.Scrollbar(scroll_wrap, orient="vertical", command=self.side_canvas.yview)
            self.side_canvas.configure(yscrollcommand=side_vsb.set)
            side_vsb.pack(side="right", fill="y")
            self.side_canvas.pack(side="left", fill="both", expand=True)

            self.ctrl_inner = tk.Frame(self.side_canvas, bg=BG_APP, pady=2)
            self._side_win = self.side_canvas.create_window((0, 0), window=self.ctrl_inner, anchor="nw")
            self.ctrl_inner.bind("<Configure>", lambda _e: self.side_canvas.configure(scrollregion=self.side_canvas.bbox("all")))
            self.side_canvas.bind("<Configure>", self._on_side_canvas_configure)
            self.side_canvas.bind("<Enter>", self._bind_mousewheel)
            self.side_canvas.bind("<Leave>", self._unbind_mousewheel)

            self._build_sidebar_cards(self.ctrl_inner)

            # Høyre panel med egendefinert fanefelt (alltid tydelig tekst)
            right_panel = tk.Frame(main, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
            right_panel.pack(side="right", fill="both", expand=True)

            self.tab_bar = tk.Frame(right_panel, bg=BG_TABBAR)
            self.tab_bar.pack(side="top", fill="x")

            tab_defs = [
                ("1. Bilde & Subbånd", 0),
                ("2. Wavelets vs DCT", 1),
                ("3. CVD-Matrise / BD-Rate", 2),
                ("4. RD-Kurver", 3),
                ("5. Resultattabell", 4),
            ]
            self._tab_buttons: List[tk.Button] = []
            self._tab_indicators: List[tk.Frame] = []
            for label, idx in tab_defs:
                slot = tk.Frame(self.tab_bar, bg=BG_TABBAR)
                slot.pack(side="left", fill="x", expand=True, padx=(0, 1))
                btn = tk.Button(
                    slot, text=label, command=lambda i=idx: self._select_tab(i),
                    font=("Segoe UI", 9, "bold"), fg=TEXT_SECONDARY, bg=BG_TABBAR,
                    activebackground="#F1F5F9", activeforeground=TEXT_PRIMARY,
                    relief="flat", bd=0, cursor="hand2", padx=6, pady=9,
                )
                btn.pack(fill="x")
                ind = tk.Frame(slot, bg=BG_TABBAR, height=3)
                ind.pack(fill="x")
                self._tab_buttons.append(btn)
                self._tab_indicators.append(ind)

            tk.Frame(right_panel, bg=BORDER_COLOR, height=1).pack(side="top", fill="x")

            self.page_stack = tk.Frame(right_panel, bg=BG_CARD)
            self.page_stack.pack(side="top", fill="both", expand=True)
            self.page_stack.grid_rowconfigure(0, weight=1)
            self.page_stack.grid_columnconfigure(0, weight=1)

            self.pages: List[tk.Frame] = []
            for _ in range(5):
                p = tk.Frame(self.page_stack, bg=BG_CARD)
                p.grid(row=0, column=0, sticky="nsew")
                self.pages.append(p)

            self.fig_img, self.canvas_img = self._embed_figure(self.pages[0])
            self.fig_cmp, self.canvas_cmp = self._embed_figure(self.pages[1])
            self.fig_mat, self.canvas_mat = self._embed_figure(self.pages[2])
            self.fig_rd, self.canvas_rd = self._embed_figure(self.pages[3])
            self._build_table_tab(self.pages[4])

            for idx in range(5):
                self.bind(f"<Control-Key-{idx + 1}>", lambda _e, i=idx: self._select_tab(i))

        def _build_sidebar_cards(self, parent: tk.Frame) -> None:
            # 1. Bildekilde
            c1 = self._make_card(parent, "1. Bildekilde")
            self.var_asset = tk.StringVar(value=self._default_asset_name)
            self.cb_asset = ttk.Combobox(c1, textvariable=self.var_asset, values=[a[0] for a in self.asset_list], state="readonly")
            self.cb_asset.pack(fill="x", pady=(0, 6))
            self.cb_asset.bind("<<ComboboxSelected>>", self._on_asset_selected)

            row1 = tk.Frame(c1, bg=BG_CARD)
            row1.pack(fill="x", pady=(0, 6))
            self._make_flat_button(row1, "Last inn bilde...", self._load_image, pady=4).pack(side="left", expand=True, fill="x", padx=(0, 4))
            self._make_flat_button(row1, "Oppdater", self._refresh_assets, pady=4).pack(side="left", expand=True, fill="x", padx=(4, 0))

            self.lbl_img_info = tk.Label(c1, text=self.image_source_name, bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 8), anchor="w", justify="left", wraplength=255)
            self.lbl_img_info.pack(fill="x")
            self._wrap_widgets.append(self.lbl_img_info)

            # 2. Fargeblindhet (CVD)
            c2 = self._make_card(parent, "2. Fargeblindhet (CVD)")
            self.var_profile = tk.StringVar(value=CVD_PROFILES[1])
            cb_prof = ttk.Combobox(c2, textvariable=self.var_profile, values=CVD_PROFILES, state="readonly")
            cb_prof.pack(fill="x", pady=(0, 6))
            cb_prof.bind("<<ComboboxSelected>>", self._on_profile_changed)

            self.lbl_prof_desc = tk.Label(
                c2, text=CVD_PIPELINE_CONFIG[self.var_profile.get()]["desc"],
                bg=BG_CARD, fg=TEXT_SECONDARY, font=("Segoe UI", 8), anchor="w", justify="left", wraplength=255,
            )
            self.lbl_prof_desc.pack(fill="x", pady=(0, 6))
            self._wrap_widgets.append(self.lbl_prof_desc)

            self.var_adapt = tk.BooleanVar(value=True)
            chk = tk.Checkbutton(
                c2, text="Aktiver CVD-tilpasset farge & kvantisering", variable=self.var_adapt,
                bg=BG_CARD, fg=TEXT_PRIMARY, activebackground=BG_CARD, activeforeground=TEXT_PRIMARY,
                selectcolor="#FFFFFF", font=("Segoe UI", 8), anchor="w", justify="left", wraplength=240,
            )
            chk.pack(fill="x")
            self._wrap_widgets.append(chk)

            # 3. Wavelet-parametere & Kjøring
            c3 = self._make_card(parent, "3. Wavelet, Kvalitet & Kjøring")
            self.var_quality = tk.IntVar(value=75)
            q_row = tk.Frame(c3, bg=BG_CARD)
            q_row.pack(fill="x")
            tk.Label(q_row, text="Kvalitet (Q):", bg=BG_CARD, fg=TEXT_SECONDARY, font=("Segoe UI", 8)).pack(side="left")
            self.lbl_q = tk.Label(q_row, text="75", bg="#DBEAFE", fg=ACCENT_BLUE, font=("Segoe UI", 8, "bold"), padx=6, pady=1)
            self.lbl_q.pack(side="right")
            ttk.Scale(c3, from_=20, to=95, orient="horizontal", variable=self.var_quality,
                      command=lambda v: self.lbl_q.config(text=str(int(float(v))))).pack(fill="x", pady=(2, 6))

            self.var_levels = tk.IntVar(value=3)
            lv_row = tk.Frame(c3, bg=BG_CARD)
            lv_row.pack(fill="x")
            tk.Label(lv_row, text="Wavelet-nivåer (L):", bg=BG_CARD, fg=TEXT_SECONDARY, font=("Segoe UI", 8)).pack(side="left")
            self.lbl_lv = tk.Label(lv_row, text="3", bg="#CCFBF1", fg=ACCENT_TEAL, font=("Segoe UI", 8, "bold"), padx=6, pady=1)
            self.lbl_lv.pack(side="right")
            ttk.Scale(c3, from_=1, to=4, orient="horizontal", variable=self.var_levels,
                      command=lambda v: self.lbl_lv.config(text=str(int(round(float(v)))))).pack(fill="x", pady=(2, 8))

            tk.Label(c3, text="Fokusert transform (bildevisning):", bg=BG_CARD, fg=TEXT_SECONDARY, font=("Segoe UI", 8), anchor="w").pack(fill="x", pady=(0, 2))
            self.var_transform = tk.StringVar(value="Wavelet: CDF 9/7 (JPEG2000) + CVD-MAC")
            cb_tr = ttk.Combobox(c3, textvariable=self.var_transform, values=TRANSFORM_NAMES, state="readonly")
            cb_tr.pack(fill="x", pady=(0, 4))
            cb_tr.bind("<<ComboboxSelected>>", self._on_transform_selected)

            self.lbl_tr_desc = tk.Label(
                c3, text=WAVELET_INFO["CDF 9/7 (JPEG2000)"],
                bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 8), anchor="w", justify="left", wraplength=255,
            )
            self.lbl_tr_desc.pack(fill="x", pady=(0, 8))
            self._wrap_widgets.append(self.lbl_tr_desc)

            self.btn_run_single = self._make_flat_button(
                c3, "▶ Kjør valgt profil (9 transformer)", self._run_single_async,
                bg=ACCENT_BLUE, fg="#FFFFFF", hover_bg=ACCENT_BLUE_HOVER, bold=True, pady=6,
            )
            self.btn_run_single.pack(fill="x", pady=(0, 5))

            self.btn_run_full = self._make_flat_button(
                c3, "★ Full CVD-matrise (5 × 9 ved Q)", self._run_full_async,
                bg=ACCENT_TEAL, fg="#FFFFFF", hover_bg=ACCENT_TEAL_HOVER, bold=True, pady=6,
            )
            self.btn_run_full.pack(fill="x", pady=(0, 5))

            self.btn_run_rd = self._make_flat_button(
                c3, "◈ Full RD-sweep & BD-Rate (Q=35..90)", self._run_rd_async,
                bg=ACCENT_PURPLE, fg="#FFFFFF", hover_bg=ACCENT_PURPLE_HOVER, bold=True, pady=6,
            )
            self.btn_run_rd.pack(fill="x", pady=(0, 8))

            self.progress = ttk.Progressbar(c3, mode="determinate", maximum=100, style="Horizontal.TProgressbar")
            self.progress.pack(fill="x", pady=(0, 4))
            self.lbl_status = tk.Label(c3, text="Klar.", bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 8), anchor="w", justify="left", wraplength=255)
            self.lbl_status.pack(fill="x")
            self._wrap_widgets.append(self.lbl_status)

            # 4. Nøkkeltall
            c4 = self._make_card(parent, "4. Nøkkeltall (valgt transform)")
            self.lbl_metric_name = tk.Label(c4, text="Beregner...", bg=BG_CARD, fg=ACCENT_BLUE, font=("Segoe UI", 9, "bold"), anchor="w", justify="left", wraplength=255)
            self.lbl_metric_name.pack(fill="x", pady=(0, 6))
            self._wrap_widgets.append(self.lbl_metric_name)

            grid = tk.Frame(c4, bg=BG_CARD)
            grid.pack(fill="x")
            grid.grid_columnconfigure(0, weight=1)
            grid.grid_columnconfigure(1, weight=1)

            rows = [
                ("size", "Størrelse:"),
                ("bpp", "Bits / piksel:"),
                ("sav_std", "Sparing vs Std JPEG:"),
                ("sav_dct", "Sparing vs CVD-DCT:"),
                ("rgb_psnr", "RGB PSNR:"),
                ("cvd_psnr", "CVD-PSNR:"),
                ("time", "Kodetid:"),
            ]
            self._metric_vals: Dict[str, tk.Label] = {}
            for r_i, (key, title_txt) in enumerate(rows):
                tk.Label(grid, text=title_txt, bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 8), anchor="w").grid(row=r_i, column=0, sticky="w", pady=1)
                lbl = tk.Label(grid, text="—", bg=BG_CARD, fg=TEXT_PRIMARY, font=("Segoe UI", 8, "bold"), anchor="e")
                lbl.grid(row=r_i, column=1, sticky="e", pady=1)
                self._metric_vals[key] = lbl

            tk.Frame(c4, bg="#E2E8F0", height=1).pack(fill="x", pady=6)
            self.lbl_best = tk.Label(c4, text="Lavest BPP i profil: —", bg=BG_CARD, fg=ACCENT_GREEN, font=("Segoe UI", 8, "bold"), anchor="w", justify="left", wraplength=255)
            self.lbl_best.pack(fill="x")
            self._wrap_widgets.append(self.lbl_best)

        def _on_side_canvas_configure(self, event) -> None:
            self.side_canvas.itemconfigure(self._side_win, width=event.width)
            new_wrap = max(160, event.width - int(round(44 * self._dpi_scale)))
            for w in self._wrap_widgets:
                try:
                    w.configure(wraplength=new_wrap)
                except Exception:
                    pass

        def _bind_mousewheel(self, _e=None) -> None:
            self.side_canvas.bind_all("<MouseWheel>", lambda e: self.side_canvas.yview_scroll(-1 if e.delta > 0 else 1, "units"))
            self.side_canvas.bind_all("<Button-4>", lambda _e: self.side_canvas.yview_scroll(-1, "units"))
            self.side_canvas.bind_all("<Button-5>", lambda _e: self.side_canvas.yview_scroll(1, "units"))

        def _unbind_mousewheel(self, _e=None) -> None:
            self.side_canvas.unbind_all("<MouseWheel>")
            self.side_canvas.unbind_all("<Button-4>")
            self.side_canvas.unbind_all("<Button-5>")

        def _select_tab(self, idx: int) -> None:
            self._active_tab = idx
            for i, (btn, ind) in enumerate(zip(self._tab_buttons, self._tab_indicators)):
                if i == idx:
                    btn.configure(bg=BG_CARD, fg=TEXT_PRIMARY)
                    ind.configure(bg=ACCENT_BLUE)
                else:
                    btn.configure(bg=BG_TABBAR, fg=TEXT_SECONDARY)
                    ind.configure(bg=BG_TABBAR)
            self.pages[idx].tkraise()

        def _embed_figure(self, parent: tk.Frame):
            fig = Figure(figsize=(8.6, 5.6), dpi=100, facecolor=BG_CARD)
            canvas = FigureCanvasTkAgg(fig, master=parent)
            canvas.get_tk_widget().pack(side="top", fill="both", expand=True, padx=4, pady=(4, 0))
            tb_frame = tk.Frame(parent, bg="#F8FAFC", highlightbackground="#E2E8F0", highlightthickness=1)
            tb_frame.pack(side="bottom", fill="x")
            toolbar = NavigationToolbar2Tk(canvas, tb_frame, pack_toolbar=False)
            toolbar.update()
            toolbar.pack(side="left", fill="x", padx=4)
            return fig, canvas

        def _build_table_tab(self, parent: tk.Frame) -> None:
            top_strip = tk.Frame(parent, bg="#F8FAFC", padx=12, pady=8)
            top_strip.pack(side="top", fill="x")
            self.lbl_table_summary = tk.Label(top_strip, text="Klikk på en kolonneoverskrift for å sortere.", bg="#F8FAFC", fg=TEXT_SECONDARY, font=("Segoe UI", 9), anchor="w")
            self.lbl_table_summary.pack(side="left")
            tk.Frame(parent, bg="#E2E8F0", height=1).pack(side="top", fill="x")

            wrap = tk.Frame(parent, bg=BG_CARD)
            wrap.pack(side="top", fill="both", expand=True, padx=8, pady=8)

            cols = ("profile", "transform", "q", "bytes", "bpp", "sav_std", "sav_dct", "rgb_psnr", "cvd_psnr", "time")
            headers = ("CVD-Profil", "Transform", "Q", "Bytes", "BPP", "vs Std JPEG", "vs CVD-DCT", "RGB PSNR", "CVD-PSNR", "Tid (ms)")
            widths = tuple(int(round(w * self._dpi_scale)) for w in (145, 200, 42, 78, 66, 84, 84, 78, 78, 72))
            self.tree = ttk.Treeview(wrap, columns=cols, show="headings", style="Clean.Treeview")
            for c, h, w in zip(cols, headers, widths):
                self.tree.heading(c, text=h, command=lambda col=c: self._sort_table(col))
                self.tree.column(c, width=w, minwidth=int(round(42 * self._dpi_scale)), anchor="w" if c in ("profile", "transform") else "e", stretch=(c in ("profile", "transform")))

            self.tree.tag_configure("even", background="#FFFFFF")
            self.tree.tag_configure("odd", background="#F8FAFC")
            vsb = ttk.Scrollbar(wrap, orient="vertical", command=self.tree.yview)
            hsb = ttk.Scrollbar(wrap, orient="horizontal", command=self.tree.xview)
            self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
            self.tree.grid(row=0, column=0, sticky="nsew")
            vsb.grid(row=0, column=1, sticky="ns")
            hsb.grid(row=1, column=0, sticky="ew")
            wrap.grid_rowconfigure(0, weight=1)
            wrap.grid_columnconfigure(0, weight=1)

        def _sort_table(self, col: str) -> None:
            rev = self._sort_reverse.get(col, False)
            items = [(self.tree.set(k, col), k) for k in self.tree.get_children("")]
            def key_fn(pair):
                v = pair[0].replace(",", "").replace("%", "").replace("+", "").strip()
                try:
                    return (0, float(v))
                except ValueError:
                    return (1, v.lower())
            items.sort(key=key_fn, reverse=rev)
            for idx, (_, k) in enumerate(items):
                self.tree.move(k, "", idx)
                self.tree.item(k, tags=("even" if idx % 2 == 0 else "odd",))
            self._sort_reverse[col] = not rev

        def _on_profile_changed(self, _e=None) -> None:
            prof = self.var_profile.get()
            self.lbl_prof_desc.config(text=CVD_PIPELINE_CONFIG[prof]["desc"])
            if self.rd_results:
                plot_rd_curves(self.fig_rd, self.rd_results, prof)
                self.canvas_rd.draw()

        def _on_transform_selected(self, _e=None) -> None:
            tr = self.var_transform.get()
            if tr.startswith("Wavelet: "):
                wn = tr.replace("Wavelet: ", "").replace(" + CVD-MAC", "")
                self.lbl_tr_desc.config(text=WAVELET_INFO.get(wn, ""))
            elif "CVD-DCT" in tr:
                self.lbl_tr_desc.config(text="Forrige vinner: CVD-tilpasset 8×8 DCT med CVD-MAC entropikoding.")
            else:
                self.lbl_tr_desc.config(text="Standard BT.601 8×8 DCT med Annex K Huffman (referanse).")
            if self.current_results and self.current_outputs:
                self._update_metrics_card(self.current_results)
                if tr in self.current_outputs:
                    plot_image_and_wavelet(self.fig_img, self.rgb_image, self.current_outputs[tr], self.var_profile.get(), tr)
                    self.canvas_img.draw()

        def _load_image(self) -> None:
            path = filedialog.askopenfilename(title="Velg bilde", filetypes=[("Bilder", "*.png *.jpg *.jpeg *.bmp *.tiff *.webp"), ("Alle filer", "*.*")])
            if not path:
                return
            try:
                im = Image.open(path).convert("RGB")
                im.thumbnail((384, 384), Image.LANCZOS)
                self.rgb_image = np.array(im, dtype=np.uint8)
                self.image_source_name = f"{os.path.basename(path)} ({im.width}×{im.height})"
                self.lbl_img_info.config(text=self.image_source_name)
                self._run_single_async()
            except Exception as e:
                messagebox.showerror("Feil ved lasting", str(e))

        def _refresh_assets(self) -> None:
            self.asset_list = list_asset_images(self.assets_dir)
            self.cb_asset["values"] = [a[0] for a in self.asset_list]
            self.lbl_status.config(text=f"Fant {len(self.asset_list)} bilder i assets/bilder/.")

        def _on_asset_selected(self, _e=None) -> None:
            sel = self.var_asset.get()
            match = next((p for name, p in self.asset_list if name == sel), None)
            if not match:
                return
            try:
                im = Image.open(match).convert("RGB")
                im.thumbnail((384, 384), Image.LANCZOS)
                self.rgb_image = np.array(im, dtype=np.uint8)
                self.image_source_name = f"{sel} ({im.width}×{im.height})"
                self.lbl_img_info.config(text=self.image_source_name)
                self._run_single_async()
            except Exception as e:
                messagebox.showerror("Feil ved lasting", str(e))

        def _set_busy(self, busy: bool, txt: str) -> None:
            self._busy = busy
            st = "disabled" if busy else "normal"
            self.btn_run_single.configure(state=st)
            self.btn_run_full.configure(state=st)
            self.btn_run_rd.configure(state=st)
            self.lbl_status.configure(text=txt)
            self.lbl_hdr_badge.configure(text="Kjører..." if busy else "Klar")

        def _run_single_async(self) -> None:
            if self._busy:
                return
            prof = self.var_profile.get()
            q = int(self.var_quality.get())
            lv = int(round(float(self.var_levels.get())))
            adapt = bool(self.var_adapt.get())
            self.progress["value"] = 25
            self._set_busy(True, f"Kjører 7 wavelets + 2 DCT for {prof.split(' ')[0]} (Q={q}, L={lv})...")

            def worker() -> None:
                outs, res = evaluate_all_transforms(self.rgb_image, prof, quality=q, levels=lv, use_adaptation=adapt)
                self.after(0, lambda: self._on_single_done(outs, res))

            threading.Thread(target=worker, daemon=True).start()

        def _on_single_done(self, outs: Dict[str, Dict], res: List[TransformResult]) -> None:
            self.progress["value"] = 100
            self.current_outputs = outs
            self.current_results = res
            prof = self.var_profile.get()
            tr = self.var_transform.get()
            self._set_busy(False, f"Ferdig: 9 transformer analysert ({prof.split(' ')[0]}).")
            self._update_metrics_card(res)
            plot_image_and_wavelet(self.fig_img, self.rgb_image, outs[tr], prof, tr)
            self.canvas_img.draw()
            plot_transforms_comparison(self.fig_cmp, res, prof)
            self.canvas_cmp.draw()
            self._populate_table(res)

        def _run_full_async(self) -> None:
            if self._busy:
                return
            q = int(self.var_quality.get())
            lv = int(round(float(self.var_levels.get())))
            adapt = bool(self.var_adapt.get())
            self.progress["value"] = 5
            self._set_busy(True, f"Kjører full CVD-matrise (5 × 9 ved Q={q}, L={lv})...")

            def prog(frac: float, prof: str) -> None:
                self.after(0, lambda: (
                    self.progress.configure(value=int(frac * 100)),
                    self.lbl_status.configure(text=f"Ferdig med {prof.split(' ')[0]} ({int(frac * 100)}%)..."),
                ))

            def worker() -> None:
                all_outs, all_res = run_full_wavelet_benchmark(self.rgb_image, quality=q, levels=lv, use_adaptation=adapt, progress_cb=prog)
                self.after(0, lambda: self._on_full_done(all_outs, all_res))

            threading.Thread(target=worker, daemon=True).start()

        def _on_full_done(self, all_outs: Dict[str, Dict[str, Dict]], all_res: List[TransformResult]) -> None:
            self.progress["value"] = 100
            self.all_outputs = all_outs
            self.all_results = all_res
            prof = self.var_profile.get()
            tr = self.var_transform.get()
            sub = [r for r in all_res if r.profile == prof]
            self.current_outputs = all_outs[prof]
            self.current_results = sub
            self._set_busy(False, "Full 5×9 CVD-matrise ferdig!")
            self._update_metrics_card(sub)
            plot_image_and_wavelet(self.fig_img, self.rgb_image, all_outs[prof][tr], prof, tr)
            self.canvas_img.draw()
            plot_transforms_comparison(self.fig_cmp, sub, prof)
            self.canvas_cmp.draw()
            plot_cvd_matrix(self.fig_mat, all_res, bd_results=None)
            self.canvas_mat.draw()
            self._populate_table(all_res)
            self._select_tab(2)

        def _run_rd_async(self) -> None:
            if self._busy:
                return
            lv = int(round(float(self.var_levels.get())))
            adapt = bool(self.var_adapt.get())
            self.progress["value"] = 3
            self._set_busy(True, f"Kjører RD-sweep (Q=35,55,75,90 × 5 CVD × 9 transformer, L={lv})...")

            def prog(frac: float, msg: str) -> None:
                self.after(0, lambda: (
                    self.progress.configure(value=int(frac * 100)),
                    self.lbl_status.configure(text=f"RD-sweep: {msg} ({int(frac * 100)}%)..."),
                ))

            def worker() -> None:
                rd_res, bd_res = run_rd_and_bdrate_analysis(
                    self.rgb_image, qualities=(35, 55, 75, 90), levels=lv, use_adaptation=adapt, progress_cb=prog
                )
                self.after(0, lambda: self._on_rd_done(rd_res, bd_res))

            threading.Thread(target=worker, daemon=True).start()

        def _on_rd_done(self, rd_res: List[TransformResult], bd_res: List[BDRateResult]) -> None:
            self.progress["value"] = 100
            self.rd_results = rd_res
            self.bd_results = bd_res
            prof = self.var_profile.get()
            q75_all = [r for r in rd_res if r.quality == 75]
            self.all_results = q75_all
            self._set_busy(False, "Full RD-sweep & BD-Rate ferdig! Se fane 3 og 4.")
            plot_cvd_matrix(self.fig_mat, q75_all, bd_results=bd_res)
            self.canvas_mat.draw()
            plot_rd_curves(self.fig_rd, rd_res, prof)
            self.canvas_rd.draw()
            self._populate_table(rd_res)
            self._select_tab(2)

        def _update_metrics_card(self, results: List[TransformResult]) -> None:
            sel = self.var_transform.get()
            match = next((r for r in results if r.transform == sel), results[-1])
            best = min(results, key=lambda r: r.bpp)

            self.lbl_metric_name.configure(text=match.transform)
            self._metric_vals["size"].configure(text=f"{match.compressed_bytes:,} B")
            self._metric_vals["bpp"].configure(text=f"{match.bpp:.3f} BPP")
            self._metric_vals["sav_std"].configure(
                text=f"{match.saving_vs_std_jpeg_pct:+.1f} %",
                fg=ACCENT_GREEN if match.saving_vs_std_jpeg_pct >= 0 else ACCENT_RED,
            )
            self._metric_vals["sav_dct"].configure(
                text=f"{match.saving_vs_cvd_dct_pct:+.1f} %",
                fg=ACCENT_GREEN if match.saving_vs_cvd_dct_pct >= 0 else ACCENT_RED,
            )
            self._metric_vals["rgb_psnr"].configure(text=f"{match.rgb_psnr_db:.2f} dB")
            self._metric_vals["cvd_psnr"].configure(text=f"{match.cvd_psnr_db:.2f} dB", fg=ACCENT_GREEN)
            self._metric_vals["time"].configure(text=f"{match.encode_time_ms:.1f} ms")
            self.lbl_best.configure(text=f"Lavest BPP: {best.transform.replace('Wavelet: ', '')} ({best.bpp:.3f})")

        def _populate_table(self, results: List[TransformResult]) -> None:
            for item in self.tree.get_children():
                self.tree.delete(item)
            for idx, r in enumerate(results):
                self.tree.insert(
                    "", "end", tags=("even" if idx % 2 == 0 else "odd",),
                    values=(
                        r.profile, r.transform, r.quality, f"{r.compressed_bytes:,}",
                        f"{r.bpp:.3f}", f"{r.saving_vs_std_jpeg_pct:+.1f}%",
                        f"{r.saving_vs_cvd_dct_pct:+.1f}%", f"{r.rgb_psnr_db:.2f}",
                        f"{r.cvd_psnr_db:.2f}", f"{r.encode_time_ms:.1f}",
                    ),
                )
            self.lbl_table_summary.configure(text=f"Viser {len(results)} rader. Klikk på kolonneoverskrift for sortering.")

        def _export_csv(self) -> None:
            rows = self.rd_results or self.all_results or self.current_results
            if not rows:
                return
            path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
            if not path:
                return
            export_transform_results_csv(rows, path)
            msg = f"Lagret {len(rows)} rader til:\n{path}"
            if self.bd_results:
                bd_path = path[:-4] + "_bdrate.csv" if path.lower().endswith(".csv") else path + "_bdrate.csv"
                export_bdrate_csv(self.bd_results, bd_path)
                msg += f"\n\nLagret BD-Rate-tabell til:\n{bd_path}"
            messagebox.showinfo("Eksport fullført", msg)

        def _save_current_fig(self) -> None:
            figs = {0: self.fig_img, 1: self.fig_cmp, 2: self.fig_mat, 3: self.fig_rd}
            if self._active_tab not in figs:
                messagebox.showinfo("Info", "Velg en av visualiseringsfanene (1–4) for å lagre figur.")
                return
            path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
            if path:
                figs[self._active_tab].savefig(path, dpi=200, bbox_inches="tight")
                messagebox.showinfo("Lagret", f"Figur lagret til:\n{path}")

    app = CVDWaveletApp()
    app.mainloop()
