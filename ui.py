#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DualEyeTracker 现代化GUI界面
基于 CustomTkinter 深色主题，直接集成 Tracker 实时预览
左框 = 原始画面，右框 = 输出结果（标题随检测模式变化）
"""

import os
import sys
import cv2
import threading
import time
import traceback
import numpy as np
from pathlib import Path
from typing import Optional, Deque
from collections import deque

import tkinter as tk
import customtkinter as ctk
from tkinter import filedialog, messagebox, TclError
from PIL import Image, ImageTk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# ────────────────────────── 颜色常量 ──────────────────────────
COLOR_BG_DARK      = "#25254e"
COLOR_BG_SIDEBAR   = "#16213e"
COLOR_BG_CARD      = "#0f3460"
COLOR_ACCENT       = "#e94560"
COLOR_ACCENT_HOVER = "#ff6b81"
COLOR_TEXT          = "#eaeaea"
COLOR_TEXT_DIM      = "#8d99ae"
COLOR_BORDER       = "#2b2d42"
COLOR_ENTRY_BG     = "#22223b"
COLOR_GREEN        = "#00e676"
COLOR_CHART_L      = "#00b4d8"
COLOR_CHART_R      = "#e94560"
FONT_FAMILY        = "Segoe UI"

EYE_MODE_TITLES = {
    "dual":   "◉  输出 — 双眼检测",
    "left":   "◉  输出 — 仅左眼",
    "right":  "◉  输出 — 仅右眼",
    "single": "◉  输出 — 单眼近景",
}

IMAGE_EXTS = {'.jpg','.jpeg','.png','.bmp','.tiff','.tif','.webp'}

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


# ══════════════════════ 辅助组件 ══════════════════════

class SectionLabel(ctk.CTkLabel):
    def __init__(self, master, text, **kw):
        super().__init__(master, text=text,
                         font=ctk.CTkFont(family=FONT_FAMILY, size=13, weight="bold"),
                         text_color=COLOR_ACCENT, anchor="w", **kw)


class VideoDisplay(ctk.CTkFrame):
    """带标题的图像/视频显示卡片"""
    def __init__(self, master, title="", **kw):
        super().__init__(master, corner_radius=12, fg_color=COLOR_BG_CARD, **kw)
        self.title_label = ctk.CTkLabel(self, text=title,
            font=ctk.CTkFont(family=FONT_FAMILY, size=14, weight="bold"),
            text_color=COLOR_TEXT)
        self.title_label.pack(pady=(8, 2))
        self.image_container = ctk.CTkFrame(self, fg_color=COLOR_BG_DARK, corner_radius=8)
        self.image_container.pack(fill="both", expand=True, padx=10, pady=(2, 10))

        self.image_label = tk.Label(
            self.image_container,
            text="暂无画面",
            bg=COLOR_BG_DARK,
            fg=COLOR_TEXT_DIM,
            font=(FONT_FAMILY, 13),
            bd=0,
            highlightthickness=0,
            compound="center"
        )
        self.image_label.pack(fill="both", expand=True)
        self._photo = None

    def set_title(self, t):
        self.title_label.configure(text=t)

    def update_image(self, bgr):
        if bgr is None:
            return
        if not self.winfo_exists() or not self.image_label.winfo_exists():
            return
        try:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            lw = self.image_label.winfo_width()
            lh = self.image_label.winfo_height()
            if lw > 1 and lh > 1:
                pil.thumbnail((lw, lh), Image.LANCZOS)
            self._photo = ImageTk.PhotoImage(pil)
            self.image_label.configure(image=self._photo, text="")
            self.image_label.image = self._photo
        except TclError:
            self._photo = None
            self.image_label.image = None

    def clear(self):
        if not self.winfo_exists() or not self.image_label.winfo_exists():
            return
        try:
            self.image_label.configure(image=None, text="暂无画面")
            self._photo = None
            self.image_label.image = None
        except TclError:
            self._photo = None
            self.image_label.image = None


class LogTextBox(ctk.CTkTextbox):
    def __init__(self, master, **kw):
        super().__init__(master, corner_radius=10,
            font=ctk.CTkFont(family="Consolas", size=12),
            fg_color=COLOR_ENTRY_BG, text_color=COLOR_TEXT_DIM,
            border_color=COLOR_BORDER, border_width=1,
            wrap="word", state="disabled", **kw)

    def append(self, msg):
        self.configure(state="normal")
        self.insert("end", msg + "\n")
        self.see("end")
        self.configure(state="disabled")

    def clear(self):
        self.configure(state="normal")
        self.delete("1.0", "end")
        self.configure(state="disabled")


class SmoothChart(ctk.CTkFrame):
    MAX_PTS = 200
    def __init__(self, master, **kw):
        super().__init__(master, corner_radius=12, fg_color=COLOR_BG_CARD, **kw)
        self.ld = deque(maxlen=self.MAX_PTS)
        self.rd = deque(maxlen=self.MAX_PTS)
        self.fig = Figure(figsize=(5, 1.6), dpi=100, facecolor=COLOR_BG_CARD)
        self.ax = self.fig.add_subplot(111)
        self._style()
        self.ll, = self.ax.plot([], [], color=COLOR_CHART_L, lw=1.5, label="Left Pupil R")
        self.rl, = self.ax.plot([], [], color=COLOR_CHART_R, lw=1.5, label="Right Pupil R")
        self.ax.legend(fontsize=8, loc="upper right", framealpha=.4,
                       labelcolor=COLOR_TEXT_DIM, facecolor=COLOR_BG_CARD, edgecolor=COLOR_BORDER)
        self.cv = FigureCanvasTkAgg(self.fig, master=self)
        self.cv.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)

    def _style(self):
        self.ax.set_facecolor(COLOR_BG_DARK)
        self.ax.tick_params(colors=COLOR_TEXT_DIM, labelsize=7)
        for s in self.ax.spines.values(): s.set_color(COLOR_BORDER)
        self.ax.set_ylabel("Radius (px)", fontsize=8, color=COLOR_TEXT_DIM)
        self.ax.set_xlabel("Frame", fontsize=8, color=COLOR_TEXT_DIM)
        self.fig.tight_layout(pad=1.0)

    def push(self, lv, rv):
        self.ld.append(lv); self.rd.append(rv)

    def refresh(self):
        xl = list(range(len(self.ld))); xr = list(range(len(self.rd)))
        self.ll.set_data(xl, list(self.ld)); self.rl.set_data(xr, list(self.rd))
        n = max(len(self.ld), len(self.rd), 1)
        self.ax.set_xlim(0, n)
        av = list(self.ld) + list(self.rd)
        if av: self.ax.set_ylim(max(0, min(av)-5), max(av)+5)
        self.cv.draw_idle()

    def reset(self):
        self.ld.clear(); self.rd.clear()
        self.ll.set_data([], []); self.rl.set_data([], [])
        self.cv.draw_idle()


# ══════════════════════ 主窗口 ══════════════════════

class DualEyeTrackerGUI(ctk.CTk):
    TITLE = "DualEyeTracker — 双眼追踪系统"

    def __init__(self):
        super().__init__()
        self.title(self.TITLE)
        self.geometry("1220x780")
        self.minsize(1100, 700)
        self.configure(fg_color=COLOR_BG_DARK)

        # Tk 变量
        self.input_source_var = ctk.StringVar(value="单张图片")
        self.input_path_var   = ctk.StringVar()
        self.camera_id_var    = ctk.StringVar(value="0")
        self.enhance_var      = ctk.StringVar(value="combined")
        self.eye_mode_var     = ctk.StringVar(value="dual")
        self.display_mode_var = ctk.StringVar(value="overlay")
        self.smooth_var       = ctk.BooleanVar(value=False)
        self.smooth_alpha_var = ctk.DoubleVar(value=0.8)
        self.weights_var      = ctk.StringVar(value="weights/checkpoint2.pt")
        self.output_dir_var   = ctk.StringVar(value="./output")
        self.save_video_var   = ctk.BooleanVar(value=True)
        self.save_data_var    = ctk.BooleanVar(value=True)

        self.is_running = False
        self._tracker = None
        self._worker = None
        self._frame_count = 0

        self.eye_mode_var.trace_add("write", self._on_eye_mode_changed)

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ──────────── 布局 ────────────
    def _build_ui(self):
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        self._build_sidebar()
        self._build_main()
        self._build_statusbar()

    def _build_sidebar(self):
        sb = ctk.CTkScrollableFrame(self, width=280, corner_radius=0,
                                    fg_color=COLOR_BG_SIDEBAR, border_width=0)
        sb.grid(row=0, column=0, sticky="nswe")
        sb.grid_columnconfigure(0, weight=1)
        r = 0

        # 标题
        ctk.CTkLabel(sb, text="👁  DualEyeTracker",
            font=ctk.CTkFont(family=FONT_FAMILY, size=20, weight="bold"),
            text_color=COLOR_TEXT).grid(row=r, column=0, padx=16, pady=(18,4), sticky="w"); r+=1
        ctk.CTkLabel(sb, text="双眼追踪系统 v2.0",
            font=ctk.CTkFont(family=FONT_FAMILY, size=11),
            text_color=COLOR_TEXT_DIM).grid(row=r, column=0, padx=16, pady=(0,12), sticky="w"); r+=1

        # 输入源
        SectionLabel(sb, text="📂  输入源").grid(row=r, column=0, padx=16, pady=(10,4), sticky="w"); r+=1
        ctk.CTkOptionMenu(sb, values=["单张图片","视频文件","图片目录","摄像头"],
            variable=self.input_source_var, command=self._on_source_changed,
            corner_radius=8, fg_color=COLOR_BG_CARD,
            button_color=COLOR_ACCENT, button_hover_color=COLOR_ACCENT_HOVER,
            dropdown_fg_color=COLOR_BG_CARD, dropdown_hover_color=COLOR_ACCENT,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12),
        ).grid(row=r, column=0, padx=16, pady=4, sticky="ew"); r+=1

        # 路径
        self.path_frame = ctk.CTkFrame(sb, fg_color="transparent")
        self.path_frame.grid(row=r, column=0, padx=16, pady=4, sticky="ew"); r+=1
        self.path_frame.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(self.path_frame, textvariable=self.input_path_var,
            placeholder_text="选择文件路径…", corner_radius=8,
            fg_color=COLOR_ENTRY_BG, border_color=COLOR_BORDER,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12)).grid(row=0, column=0, sticky="ew")
        ctk.CTkButton(self.path_frame, text="浏览", width=60, corner_radius=8,
            fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12),
            command=self._browse_input).grid(row=0, column=1, padx=(6,0))

        # 摄像头
        self.cam_frame = ctk.CTkFrame(sb, fg_color="transparent")
        ctk.CTkLabel(self.cam_frame, text="摄像头 ID:",
            font=ctk.CTkFont(family=FONT_FAMILY, size=12),
            text_color=COLOR_TEXT_DIM).grid(row=0, column=0, sticky="w")
        ctk.CTkEntry(self.cam_frame, textvariable=self.camera_id_var, width=60,
            corner_radius=8, fg_color=COLOR_ENTRY_BG, border_color=COLOR_BORDER,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12)).grid(row=0, column=1, padx=(6,0))
        self._cam_row = r; r+=1

        # 增强
        SectionLabel(sb, text="🔧  图像增强").grid(row=r, column=0, padx=16, pady=(14,4), sticky="w"); r+=1
        for t, v in [("CLAHE","clahe"),("Adaptive","adaptive"),("Gamma","gamma"),
                     ("Combined","combined"),("IR Optimized","ir_optimized")]:
            ctk.CTkRadioButton(sb, text=t, variable=self.enhance_var, value=v,
                corner_radius=20, fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER,
                border_color=COLOR_BORDER, font=ctk.CTkFont(family=FONT_FAMILY, size=12),
                text_color=COLOR_TEXT).grid(row=r, column=0, padx=24, pady=2, sticky="w"); r+=1

        # 检测模式
        SectionLabel(sb, text="👀  检测模式").grid(row=r, column=0, padx=16, pady=(14,4), sticky="w"); r+=1
        for t, v in [("双眼","dual"),("仅左眼","left"),("仅右眼","right"),("单眼近景","single")]:
            ctk.CTkRadioButton(sb, text=t, variable=self.eye_mode_var, value=v,
                corner_radius=20, fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER,
                border_color=COLOR_BORDER, font=ctk.CTkFont(family=FONT_FAMILY, size=12),
                text_color=COLOR_TEXT).grid(row=r, column=0, padx=24, pady=2, sticky="w"); r+=1

        # 显示模式
        SectionLabel(sb, text="🖥  显示模式").grid(row=r, column=0, padx=16, pady=(14,4), sticky="w"); r+=1
        for t, v in [("叠加 Overlay","overlay"),("仪表板 Dashboard","dashboard")]:
            ctk.CTkRadioButton(sb, text=t, variable=self.display_mode_var, value=v,
                corner_radius=20, fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER,
                border_color=COLOR_BORDER, font=ctk.CTkFont(family=FONT_FAMILY, size=12),
                text_color=COLOR_TEXT).grid(row=r, column=0, padx=24, pady=2, sticky="w"); r+=1

        # 平滑
        SectionLabel(sb, text="〰  平滑").grid(row=r, column=0, padx=16, pady=(14,4), sticky="w"); r+=1
        ctk.CTkSwitch(sb, text="启用椭圆平滑", variable=self.smooth_var,
            fg_color=COLOR_BORDER, progress_color=COLOR_ACCENT,
            button_color=COLOR_TEXT, button_hover_color=COLOR_ACCENT_HOVER,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12), text_color=COLOR_TEXT,
            command=self._on_smooth_toggle).grid(row=r, column=0, padx=24, pady=4, sticky="w"); r+=1
        self.alpha_slider = ctk.CTkSlider(sb, from_=0.1, to=1.0, number_of_steps=18,
            variable=self.smooth_alpha_var, fg_color=COLOR_BORDER, progress_color=COLOR_ACCENT,
            button_color=COLOR_TEXT, button_hover_color=COLOR_ACCENT_HOVER,
            command=self._on_alpha_changed)
        self.alpha_slider.grid(row=r, column=0, padx=24, pady=(0,2), sticky="ew"); r+=1
        self.alpha_label = ctk.CTkLabel(sb, text="α = 0.80",
            font=ctk.CTkFont(family=FONT_FAMILY, size=11), text_color=COLOR_TEXT_DIM)
        self.alpha_label.grid(row=r, column=0, padx=24, pady=(0,6), sticky="w"); r+=1

        # 权重 / 输出
        SectionLabel(sb, text="⚙  权重 / 输出").grid(row=r, column=0, padx=16, pady=(14,4), sticky="w"); r+=1
        wf = ctk.CTkFrame(sb, fg_color="transparent"); wf.grid(row=r, column=0, padx=16, pady=4, sticky="ew"); r+=1
        wf.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(wf, textvariable=self.weights_var, placeholder_text="权重路径",
            corner_radius=8, fg_color=COLOR_ENTRY_BG, border_color=COLOR_BORDER,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12)).grid(row=0, column=0, sticky="ew")
        ctk.CTkButton(wf, text="…", width=36, corner_radius=8,
            fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER,
            command=self._browse_weights).grid(row=0, column=1, padx=(4,0))

        of = ctk.CTkFrame(sb, fg_color="transparent"); of.grid(row=r, column=0, padx=16, pady=4, sticky="ew"); r+=1
        of.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(of, textvariable=self.output_dir_var, placeholder_text="输出目录",
            corner_radius=8, fg_color=COLOR_ENTRY_BG, border_color=COLOR_BORDER,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12)).grid(row=0, column=0, sticky="ew")
        ctk.CTkButton(of, text="…", width=36, corner_radius=8,
            fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER,
            command=self._browse_output).grid(row=0, column=1, padx=(4,0))

        for t, v in [("保存视频", self.save_video_var), ("保存追踪数据", self.save_data_var)]:
            ctk.CTkCheckBox(sb, text=t, variable=v, corner_radius=6,
                fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER,
                border_color=COLOR_BORDER, font=ctk.CTkFont(family=FONT_FAMILY, size=12),
                text_color=COLOR_TEXT).grid(row=r, column=0, padx=24, pady=2, sticky="w"); r+=1

        # 按钮
        ctk.CTkLabel(sb, text="").grid(row=r, column=0, pady=4); r+=1
        self.start_btn = ctk.CTkButton(sb, text="▶  开始处理", height=42, corner_radius=10,
            fg_color=COLOR_GREEN, hover_color="#00c853", text_color="#1a1a2e",
            font=ctk.CTkFont(family=FONT_FAMILY, size=14, weight="bold"),
            command=self._start_processing)
        self.start_btn.grid(row=r, column=0, padx=16, pady=(4,4), sticky="ew"); r+=1

        self.stop_btn = ctk.CTkButton(sb, text="■  停止", height=38, corner_radius=10,
            fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER,
            font=ctk.CTkFont(family=FONT_FAMILY, size=13, weight="bold"),
            command=self._stop_processing, state="disabled")
        self.stop_btn.grid(row=r, column=0, padx=16, pady=(0,4), sticky="ew"); r+=1

        ctk.CTkButton(sb, text="↺  重置配置", height=34, corner_radius=10,
            fg_color=COLOR_BG_CARD, hover_color=COLOR_BORDER,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12), text_color=COLOR_TEXT_DIM,
            command=self._reset_config).grid(row=r, column=0, padx=16, pady=(0,16), sticky="ew"); r+=1

        self._on_source_changed(self.input_source_var.get())
        self._on_smooth_toggle()

    def _build_main(self):
        main = ctk.CTkFrame(self, fg_color=COLOR_BG_DARK, corner_radius=0)
        main.grid(row=0, column=1, sticky="nswe", padx=(2,0))
        main.grid_rowconfigure(0, weight=3)
        main.grid_rowconfigure(1, weight=2)
        main.grid_columnconfigure(0, weight=1)

        # 上半: 原始 + 输出
        vf = ctk.CTkFrame(main, fg_color="transparent")
        vf.grid(row=0, column=0, sticky="nswe", padx=10, pady=(10,5))
        vf.grid_rowconfigure(0, weight=1)
        vf.grid_columnconfigure(0, weight=1)
        vf.grid_columnconfigure(1, weight=1)

        self.disp_orig = VideoDisplay(vf, title="◉  原始画面")
        self.disp_orig.grid(row=0, column=0, sticky="nswe", padx=(0,5))

        self.disp_out = VideoDisplay(vf, title=EYE_MODE_TITLES[self.eye_mode_var.get()])
        self.disp_out.grid(row=0, column=1, sticky="nswe", padx=(5,0))

        # 下半: 日志 + 图表
        bf = ctk.CTkFrame(main, fg_color="transparent")
        bf.grid(row=1, column=0, sticky="nswe", padx=10, pady=(5,10))
        bf.grid_rowconfigure(0, weight=1)
        bf.grid_columnconfigure(0, weight=1)
        bf.grid_columnconfigure(1, weight=1)

        lw = ctk.CTkFrame(bf, fg_color=COLOR_BG_CARD, corner_radius=12)
        lw.grid(row=0, column=0, sticky="nswe", padx=(0,5))
        lw.grid_rowconfigure(1, weight=1); lw.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(lw, text="📋  日志输出",
            font=ctk.CTkFont(family=FONT_FAMILY, size=13, weight="bold"),
            text_color=COLOR_TEXT).grid(row=0, column=0, padx=12, pady=(8,2), sticky="w")
        self.log_box = LogTextBox(lw)
        self.log_box.grid(row=1, column=0, sticky="nswe", padx=8, pady=(2,8))

        self.chart = SmoothChart(bf)
        self.chart.grid(row=0, column=1, sticky="nswe", padx=(5,0))

    def _build_statusbar(self):
        bar = ctk.CTkFrame(self, height=32, corner_radius=0, fg_color=COLOR_BG_SIDEBAR)
        bar.grid(row=1, column=0, columnspan=2, sticky="ew")
        bar.grid_columnconfigure(1, weight=1)
        self.fps_lbl = ctk.CTkLabel(bar, text="FPS: --",
            font=ctk.CTkFont(family="Consolas", size=12), text_color=COLOR_GREEN, anchor="w")
        self.fps_lbl.grid(row=0, column=0, padx=(16,30), pady=4)
        self.status_lbl = ctk.CTkLabel(bar, text="就绪",
            font=ctk.CTkFont(family=FONT_FAMILY, size=12), text_color=COLOR_TEXT_DIM, anchor="w")
        self.status_lbl.grid(row=0, column=1, padx=4, pady=4, sticky="w")
        self.path_lbl = ctk.CTkLabel(bar, text=f"保存路径: {self.output_dir_var.get()}",
            font=ctk.CTkFont(family=FONT_FAMILY, size=12), text_color=COLOR_TEXT_DIM, anchor="e")
        self.path_lbl.grid(row=0, column=2, padx=(4,16), pady=4, sticky="e")

    # ──────────── 回调 ────────────
    def _on_source_changed(self, choice):
        if choice == "摄像头":
            self.path_frame.grid_remove()
            self.cam_frame.grid(row=self._cam_row, column=0, padx=16, pady=4, sticky="ew")
        else:
            self.cam_frame.grid_remove()
            self.path_frame.grid()

    def _on_eye_mode_changed(self, *_):
        t = EYE_MODE_TITLES.get(self.eye_mode_var.get(), "◉  输出")
        self.disp_out.set_title(t)

    def _on_smooth_toggle(self):
        self.alpha_slider.configure(state="normal" if self.smooth_var.get() else "disabled")

    def _on_alpha_changed(self, v):
        self.alpha_label.configure(text=f"α = {v:.2f}")

    def _browse_input(self):
        s = self.input_source_var.get()
        if s == "单张图片":
            p = filedialog.askopenfilename(title="选择图片",
                filetypes=[("图像", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif *.webp"),("All","*.*")])
        elif s == "视频文件":
            p = filedialog.askopenfilename(title="选择视频",
                filetypes=[("视频", "*.mp4 *.avi *.mov *.mkv *.wmv"),("All","*.*")])
        elif s == "图片目录":
            p = filedialog.askdirectory(title="选择图片目录")
        else:
            return
        if p:
            self.input_path_var.set(p)
            self._set_status(f"已选择: {Path(p).name}")

    def _browse_weights(self):
        p = filedialog.askopenfilename(title="选择权重", filetypes=[("PyTorch","*.pt *.pth"),("All","*.*")])
        if p: self.weights_var.set(p)

    def _browse_output(self):
        p = filedialog.askdirectory(title="选择输出目录")
        if p:
            self.output_dir_var.set(p)
            self.path_lbl.configure(text=f"保存路径: {p}")

    def _set_status(self, t):
        self.status_lbl.configure(text=t)

    def _show_images_on_ui(self, original=None, output=None):
        """仅在主线程中调用：刷新左右图像显示。"""
        if not self.winfo_exists():
            return
        if original is not None:
            self.disp_orig.update_image(original)
        if output is not None:
            self.disp_out.update_image(output)
        self.update_idletasks()

    # ──────────── Tracker 初始化 ────────────
    def _init_tracker(self):
        """延迟导入项目模块并创建 Tracker 实例"""
        from config import Config
        from main import DualEyeTracker

        cfg = Config()
        cfg.enhance_mode = self.enhance_var.get()
        cfg.output_dir = self.output_dir_var.get()
        cfg.smooth_enabled = self.smooth_var.get()
        cfg.smooth_alpha = self.smooth_alpha_var.get()

        w = self.weights_var.get().strip() or None
        tracker = DualEyeTracker(cfg, w)
        return tracker, cfg

    # ──────────── 提取瞳孔半径用于曲线 ────────────
    @staticmethod
    def _pupil_radius(result):
        """从 SegmentationResult 中提取瞳孔等效半径"""
        if result is None:
            return 0.0
        e = result.pupil_ellipse
        if e is None or e.axis_a <= 0 or e.axis_b <= 0:
            return 0.0
        return float((e.axis_a + e.axis_b) / 2.0)

    # ──────────── 处理流程 ────────────
    def _start_processing(self):
        src = self.input_source_var.get()
        if src != "摄像头":
            p = self.input_path_var.get().strip()
            if not p:
                messagebox.showerror("参数错误", "请先选择输入文件或目录")
                return
            if not os.path.exists(p):
                messagebox.showerror("参数错误", f"路径不存在: {p}")
                return

        w = self.weights_var.get().strip()
        if w and not os.path.exists(w):
            messagebox.showwarning("警告", f"权重文件不存在: {w}")

        self.is_running = True
        self._frame_count = 0
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.chart.reset()
        self._set_status("初始化模型…")
        self.log_box.append("[INFO] 开始初始化 Tracker …")

        self._worker = threading.Thread(target=self._worker_run, daemon=True)
        self._worker.start()

    def _worker_run(self):
        """后台线程：初始化 tracker 并逐帧处理"""
        try:
            tracker, cfg = self._init_tracker()
            self._tracker = tracker
            self.after(0, lambda: self.log_box.append("[INFO] Tracker 初始化完成"))
        except Exception as e:
            err_msg = f"初始化失败: {e}\n{traceback.format_exc()}"
            self.after(0, lambda msg=err_msg: self._on_error(msg))
            return

        src = self.input_source_var.get()
        eye_mode = self.eye_mode_var.get()
        overlay = self.display_mode_var.get() == "overlay"
        output_dir = self.output_dir_var.get()
        os.makedirs(output_dir, exist_ok=True)

        try:
            if src == "单张图片":
                self._process_image(tracker, self.input_path_var.get(), eye_mode, overlay, output_dir)
            elif src == "视频文件":
                self._process_video(tracker, self.input_path_var.get(), eye_mode, overlay, output_dir)
            elif src == "图片目录":
                self._process_directory(tracker, self.input_path_var.get(), eye_mode, overlay, output_dir)
            elif src == "摄像头":
                self._process_camera(tracker, int(self.camera_id_var.get()), eye_mode, overlay, output_dir)
        except Exception as e:
            err_msg = f"处理出错: {e}\n{traceback.format_exc()}"
            self.after(0, lambda msg=err_msg: self._on_error(msg))
            return
        finally:
            try:
                tracker.close()
            except Exception:
                pass
            self._tracker = None

        self.after(0, self._on_complete)

    # ---- 单张图片 ----
    def _process_image(self, tracker, path, eye_mode, overlay, output_dir):
        self.after(0, lambda: self._set_status("处理单张图片…"))
        self.after(0, lambda: self.log_box.append(f"[INFO] 处理图片: {path}"))

        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            self.after(0, lambda: self.log_box.append(f"[ERROR] 无法读取图片: {path}"))
            return

        self.after(0, lambda img_copy=img.copy(): self._show_images_on_ui(original=img_copy))

        out, lr, rr = tracker.process_frame(img, eye_mode, overlay)

        # 如果当前模式未检测到结果，自动回退到 single 模式重试
        if lr is None and rr is None and eye_mode != "single":
            self.after(0, lambda: self.log_box.append(
                "[WARN] 当前模式未检测到眼睛，已自动回退到“单眼近景”模式重试"))
            fallback_mode = "single"
            self.after(0, lambda: self.disp_out.set_title(EYE_MODE_TITLES[fallback_mode]))
            out, lr, rr = tracker.process_frame(img, fallback_mode, overlay)

        out_copy = out.copy() if out is not None else None
        self.after(0, lambda output_img=out_copy: self._show_images_on_ui(output=output_img))
        lr_v = self._pupil_radius(lr)
        rr_v = self._pupil_radius(rr)
        self.after(0, lambda: (self.chart.push(lr_v, rr_v), self.chart.refresh()))

        conf_l = getattr(lr, "confidence", 0.0) if lr is not None else 0.0
        conf_r = getattr(rr, "confidence", 0.0) if rr is not None else 0.0
        self.after(0, lambda: self.log_box.append(
            f"[RESULT] left_r={lr_v:.1f}  right_r={rr_v:.1f}  conf_l={conf_l:.3f}  conf_r={conf_r:.3f}"))

        if lr is None and rr is None:
            self.after(0, lambda: self.log_box.append(
                "[WARN] 仍未得到有效分割结果，请尝试切换为“单眼近景”模式、调整增强模式或更换更清晰图像"))

        # 保存
        stem = Path(path).stem
        out_path = os.path.join(output_dir, f"{stem}_output.jpg")
        cv2.imencode('.jpg', out)[1].tofile(out_path)
        self.after(0, lambda: self.log_box.append(f"[INFO] 输出已保存: {out_path}"))

    # ---- 视频 ----
    def _process_video(self, tracker, path, eye_mode, overlay, output_dir):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            self.after(0, lambda: self.log_box.append(f"[ERROR] 无法打开视频: {path}"))
            return

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        self.after(0, lambda: self.log_box.append(f"[INFO] 视频帧数={total}  FPS={fps:.1f}"))
        self.after(0, lambda: self._set_status("处理视频…"))

        from utils import VideoWriter as VW, DataRecorder, EyeTrackingData
        vw = None
        if self.save_video_var.get():
            vw = VW(os.path.join(output_dir, "output.mp4"), int(fps))
        dr = DataRecorder(output_dir) if self.save_data_var.get() else None

        fid = 0
        t0 = time.time()
        while self.is_running:
            ret, frame = cap.read()
            if not ret:
                break
            out, lr, rr = tracker.process_frame(frame, eye_mode, overlay)

            # 每帧/每 2 帧更新显示（降低 GUI 刷新开销）
            if fid % 2 == 0:
                f_copy = frame.copy()
                o_copy = out.copy()
                self.after(0, lambda f=f_copy: self.disp_orig.update_image(f))
                self.after(0, lambda o=o_copy: self.disp_out.update_image(o))

            lr_v = self._pupil_radius(lr)
            rr_v = self._pupil_radius(rr)
            if fid % 4 == 0:
                self.after(0, lambda lv=lr_v, rv=rr_v: (self.chart.push(lv, rv), self.chart.refresh()))

            # FPS
            elapsed = time.time() - t0
            if elapsed > 0:
                cur_fps = (fid + 1) / elapsed
                if fid % 5 == 0:
                    self.after(0, lambda f=cur_fps: self.fps_lbl.configure(text=f"FPS: {f:.1f}"))

            if vw:
                vw.write(out)
            if dr:
                td = EyeTrackingData(frame_id=fid, timestamp=fid/fps,
                    left_eye=tracker._result_to_dict(lr) if lr else None,
                    right_eye=tracker._result_to_dict(rr) if rr else None)
                dr.add_frame(td)

            fid += 1

        cap.release()
        if vw: vw.release()
        if dr: dr.save_json(); dr.save_numpy()
        self.after(0, lambda: self.log_box.append(f"[INFO] 视频处理完成，共 {fid} 帧"))

    # ---- 图片目录 ----
    def _process_directory(self, tracker, dir_path, eye_mode, overlay, output_dir):
        files = sorted([str(f) for ext in IMAGE_EXTS
                        for f in Path(dir_path).glob(f"*{ext}")] +
                       [str(f) for ext in IMAGE_EXTS
                        for f in Path(dir_path).glob(f"*{ext.upper()}")])
        if not files:
            self.after(0, lambda: self.log_box.append("[WARN] 目录中没有图像文件"))
            return

        self.after(0, lambda: self.log_box.append(f"[INFO] 找到 {len(files)} 张图像"))
        self.after(0, lambda: self._set_status(f"批量处理 {len(files)} 张…"))

        for i, fp in enumerate(files):
            if not self.is_running:
                break
            img = cv2.imdecode(np.fromfile(fp, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            out, lr, rr = tracker.process_frame(img, eye_mode, overlay)

            f_c, o_c = img.copy(), out.copy()
            self.after(0, lambda f=f_c: self.disp_orig.update_image(f))
            self.after(0, lambda o=o_c: self.disp_out.update_image(o))

            lr_v = self._pupil_radius(lr)
            rr_v = self._pupil_radius(rr)
            self.after(0, lambda lv=lr_v, rv=rr_v: (self.chart.push(lv, rv), self.chart.refresh()))

            stem = Path(fp).stem
            op = os.path.join(output_dir, f"{stem}_output.jpg")
            cv2.imencode('.jpg', out)[1].tofile(op)

            if i % 5 == 0:
                self.after(0, lambda ii=i: self._set_status(f"已处理 {ii+1}/{len(files)}"))

        self.after(0, lambda: self.log_box.append(f"[INFO] 批量处理完成"))

    # ---- 摄像头 ----
    def _process_camera(self, tracker, cam_id, eye_mode, overlay, output_dir):
        cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(cam_id)
        if not cap.isOpened():
            self.after(0, lambda: self.log_box.append(f"[ERROR] 无法打开摄像头 {cam_id}"))
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.after(0, lambda: self.log_box.append("[INFO] 摄像头已打开"))
        self.after(0, lambda: self._set_status("摄像头实时处理中…"))

        from utils import VideoWriter as VW, DataRecorder, EyeTrackingData
        vw = None
        if self.save_video_var.get():
            vw = VW(os.path.join(output_dir, "camera_output.mp4"), 30)
        dr = DataRecorder(output_dir) if self.save_data_var.get() else None

        fid = 0
        t0 = time.time()
        while self.is_running:
            ret, frame = cap.read()
            if not ret:
                break
            # 运行时可动态切换模式
            cur_eye = self.eye_mode_var.get()
            cur_overlay = self.display_mode_var.get() == "overlay"

            out, lr, rr = tracker.process_frame(frame, cur_eye, cur_overlay)

            if fid % 2 == 0:
                f_c, o_c = frame.copy(), out.copy()
                self.after(0, lambda f=f_c: self.disp_orig.update_image(f))
                self.after(0, lambda o=o_c: self.disp_out.update_image(o))

            lr_v = self._pupil_radius(lr)
            rr_v = self._pupil_radius(rr)
            if fid % 4 == 0:
                self.after(0, lambda lv=lr_v, rv=rr_v: (self.chart.push(lv, rv), self.chart.refresh()))

            elapsed = time.time() - t0
            if elapsed > 0 and fid % 5 == 0:
                cur_fps = (fid + 1) / elapsed
                self.after(0, lambda f=cur_fps: self.fps_lbl.configure(text=f"FPS: {f:.1f}"))

            if vw: vw.write(out)
            if dr:
                td = EyeTrackingData(frame_id=fid, timestamp=fid/30.0,
                    left_eye=tracker._result_to_dict(lr) if lr else None,
                    right_eye=tracker._result_to_dict(rr) if rr else None)
                dr.add_frame(td)

            fid += 1

        cap.release()
        if vw: vw.release()
        if dr: dr.save_json(); dr.save_numpy()
        self.after(0, lambda: self.log_box.append(f"[INFO] 摄像头停止，共 {fid} 帧"))

    # ──────────── 停止 / 完成 / 错误 ────────────
    def _stop_processing(self):
        self.is_running = False
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self._set_status("已停止")
        self.log_box.append("[INFO] 用户手动停止")

    def _on_complete(self):
        self.is_running = False
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self._set_status("处理完成 ✔")
        self.log_box.append("[INFO] 全部处理完成")

    def _on_error(self, msg):
        self.is_running = False
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self._set_status("出错")
        self.log_box.append(f"[ERROR] {msg}")
        messagebox.showerror("错误", msg)

    def _reset_config(self):
        self.input_source_var.set("单张图片")
        self.input_path_var.set("")
        self.camera_id_var.set("0")
        self.enhance_var.set("combined")
        self.eye_mode_var.set("dual")
        self.display_mode_var.set("overlay")
        self.smooth_var.set(False)
        self.smooth_alpha_var.set(0.8)
        self.weights_var.set("weights/checkpoint2.pt")
        self.output_dir_var.set("./output")
        self.save_video_var.set(True)
        self.save_data_var.set(True)
        self._on_source_changed("单张图片")
        self._on_smooth_toggle()
        self._on_alpha_changed(0.8)
        self.path_lbl.configure(text="保存路径: ./output")
        self.disp_orig.clear()
        self.disp_out.clear()
        self.chart.reset()
        self.log_box.clear()
        self._set_status("配置已重置")

    def _on_close(self):
        self.is_running = False
        if self._tracker:
            try: self._tracker.close()
            except: pass
        self.destroy()


# ══════════════════════ 入口 ══════════════════════

def main():
    app = DualEyeTrackerGUI()
    app.mainloop()

if __name__ == "__main__":
    main()
