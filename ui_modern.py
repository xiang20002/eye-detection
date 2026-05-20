#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DualEyeTracker 现代化GUI界面
使用 CustomTkinter 实现深色主题、圆角设计
"""

import os
import sys
import time
import threading
import queue
from pathlib import Path
from typing import Optional, Tuple, Callable
from dataclasses import dataclass
from collections import deque

import customtkinter as ctk
from PIL import Image, ImageTk
import cv2
import numpy as np

# 可选：matplotlib 用于曲线图
try:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


# ============================================================================
# 配置常量
# ============================================================================
@dataclass
class UIConfig:
    """UI配置"""
    # 窗口
    WINDOW_WIDTH: int = 1400
    WINDOW_HEIGHT: int = 900
    MIN_WIDTH: int = 1200
    MIN_HEIGHT: int = 700

    # 颜色主题
    BG_DARK: str = "#1a1a2e"
    BG_SECONDARY: str = "#16213e"
    BG_CARD: str = "#0f3460"
    ACCENT: str = "#e94560"
    ACCENT_HOVER: str = "#ff6b6b"
    TEXT_PRIMARY: str = "#ffffff"
    TEXT_SECONDARY: str = "#a0a0a0"
    SUCCESS: str = "#00d26a"
    WARNING: str = "#ffc107"

    # 侧边栏
    SIDEBAR_WIDTH: int = 280

    # 视频显示
    VIDEO_DISPLAY_HEIGHT: int = 300


# ============================================================================
# 自定义组件
# ============================================================================
class VideoDisplayWidget(ctk.CTkFrame):
    """视频显示组件"""

    def __init__(self, master, title: str = "Video", **kwargs):
        super().__init__(master, **kwargs)

        self.configure(
            fg_color=UIConfig.BG_CARD,
            corner_radius=15
        )

        # 标题
        self.title_label = ctk.CTkLabel(
            self,
            text=title,
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=UIConfig.TEXT_PRIMARY
        )
        self.title_label.pack(pady=(10, 5))

        # 视频显示区域
        self.video_label = ctk.CTkLabel(
            self,
            text="等待视频输入...",
            font=ctk.CTkFont(size=12),
            text_color=UIConfig.TEXT_SECONDARY,
            fg_color=UIConfig.BG_DARK,
            corner_radius=10,
            width=320,
            height=240
        )
        self.video_label.pack(padx=10, pady=(5, 10), fill="both", expand=True)

        # 当前图像
        self._current_image = None

    def update_frame(self, frame: np.ndarray):
        """更新视频帧"""
        if frame is None:
            return

        try:
            # BGR to RGB
            if len(frame.shape) == 3 and frame.shape[2] == 3:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                frame_rgb = frame

            # 获取显示区域大小
            label_width = self.video_label.winfo_width()
            label_height = self.video_label.winfo_height()

            if label_width > 1 and label_height > 1:
                # 计算缩放比例保持宽高比
                h, w = frame_rgb.shape[:2]
                scale = min(label_width / w, label_height / h)
                new_w = int(w * scale)
                new_h = int(h * scale)

                if new_w > 0 and new_h > 0:
                    frame_rgb = cv2.resize(frame_rgb, (new_w, new_h))

            # 转换为PIL Image
            image = Image.fromarray(frame_rgb)
            self._current_image = ctk.CTkImage(
                light_image=image,
                dark_image=image,
                size=(image.width, image.height)
            )

            self.video_label.configure(image=self._current_image, text="")

        except Exception as e:
            print(f"更新视频帧出错: {e}")

    def clear(self):
        """清除显示"""
        self.video_label.configure(
            image=None,
            text="等待视频输入..."
        )
        self._current_image = None


class LogWidget(ctk.CTkFrame):
    """日志输出组件"""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)

        self.configure(
            fg_color=UIConfig.BG_CARD,
            corner_radius=15
        )

        # 标题栏
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=10, pady=(10, 5))

        ctk.CTkLabel(
            header,
            text="系统日志",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=UIConfig.TEXT_PRIMARY
        ).pack(side="left")

        ctk.CTkButton(
            header,
            text="清除",
            width=60,
            height=25,
            font=ctk.CTkFont(size=11),
            fg_color=UIConfig.BG_SECONDARY,
            hover_color=UIConfig.ACCENT,
            command=self.clear
        ).pack(side="right")

        # 日志文本框
        self.textbox = ctk.CTkTextbox(
            self,
            font=ctk.CTkFont(family="Consolas", size=11),
            fg_color=UIConfig.BG_DARK,
            text_color=UIConfig.TEXT_PRIMARY,
            corner_radius=10,
            wrap="word"
        )
        self.textbox.pack(padx=10, pady=(5, 10), fill="both", expand=True)

    def log(self, message: str, level: str = "INFO"):
        """添加日志"""
        timestamp = time.strftime("%H:%M:%S")

        # 根据级别设置颜色标签
        color_map = {
            "INFO": UIConfig.TEXT_PRIMARY,
            "SUCCESS": UIConfig.SUCCESS,
            "WARNING": UIConfig.WARNING,
            "ERROR": UIConfig.ACCENT
        }

        log_line = f"[{timestamp}] [{level}] {message}\n"

        self.textbox.configure(state="normal")
        self.textbox.insert("end", log_line)
        self.textbox.see("end")
        self.textbox.configure(state="disabled")

    def clear(self):
        """清除日志"""
        self.textbox.configure(state="normal")
        self.textbox.delete("1.0", "end")
        self.textbox.configure(state="disabled")


class ChartWidget(ctk.CTkFrame):
    """参数曲线图组件"""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)

        self.configure(
            fg_color=UIConfig.BG_CARD,
            corner_radius=15
        )

        # 标题
        ctk.CTkLabel(
            self,
            text="参数曲线",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=UIConfig.TEXT_PRIMARY
        ).pack(pady=(10, 5))

        # 数据缓存
        self.max_points = 100
        self.data_left_x = deque(maxlen=self.max_points)
        self.data_left_y = deque(maxlen=self.max_points)
        self.data_right_x = deque(maxlen=self.max_points)
        self.data_right_y = deque(maxlen=self.max_points)
        self.time_data = deque(maxlen=self.max_points)

        if MATPLOTLIB_AVAILABLE:
            self._create_matplotlib_chart()
        else:
            self._create_placeholder()

    def _create_matplotlib_chart(self):
        """创建matplotlib图表"""
        # 设置深色主题
        plt.style.use('dark_background')

        self.fig = Figure(figsize=(6, 2.5), dpi=100, facecolor=UIConfig.BG_CARD)
        self.ax = self.fig.add_subplot(111)

        self.ax.set_facecolor(UIConfig.BG_DARK)
        self.ax.set_xlabel('Time (frames)', color=UIConfig.TEXT_SECONDARY, fontsize=9)
        self.ax.set_ylabel('Pupil Position', color=UIConfig.TEXT_SECONDARY, fontsize=9)
        self.ax.tick_params(colors=UIConfig.TEXT_SECONDARY, labelsize=8)

        for spine in self.ax.spines.values():
            spine.set_color(UIConfig.TEXT_SECONDARY)
            spine.set_alpha(0.3)

        self.ax.grid(True, alpha=0.2, color=UIConfig.TEXT_SECONDARY)

        # 初始化线条
        self.line_left_x, = self.ax.plot([], [], '-', color='#00d26a', label='Left X', linewidth=1.5)
        self.line_left_y, = self.ax.plot([], [], '--', color='#00d26a', label='Left Y', linewidth=1.5)
        self.line_right_x, = self.ax.plot([], [], '-', color='#e94560', label='Right X', linewidth=1.5)
        self.line_right_y, = self.ax.plot([], [], '--', color='#e94560', label='Right Y', linewidth=1.5)

        self.ax.legend(loc='upper right', fontsize=8, framealpha=0.5)

        self.fig.tight_layout(pad=1.0)

        # 嵌入到tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, self)
        self.canvas.get_tk_widget().pack(padx=10, pady=(5, 10), fill="both", expand=True)

    def _create_placeholder(self):
        """matplotlib不可用时的占位符"""
        ctk.CTkLabel(
            self,
            text="请安装 matplotlib 以显示曲线图\npip install matplotlib",
            font=ctk.CTkFont(size=12),
            text_color=UIConfig.TEXT_SECONDARY
        ).pack(expand=True)

    def update_data(self, frame_idx: int, left_pos: Tuple[float, float] = None,
                    right_pos: Tuple[float, float] = None):
        """更新曲线数据"""
        if not MATPLOTLIB_AVAILABLE:
            return

        self.time_data.append(frame_idx)

        if left_pos:
            self.data_left_x.append(left_pos[0])
            self.data_left_y.append(left_pos[1])
        else:
            self.data_left_x.append(np.nan)
            self.data_left_y.append(np.nan)

        if right_pos:
            self.data_right_x.append(right_pos[0])
            self.data_right_y.append(right_pos[1])
        else:
            self.data_right_x.append(np.nan)
            self.data_right_y.append(np.nan)

        # 更新线条数据
        time_list = list(self.time_data)
        self.line_left_x.set_data(time_list, list(self.data_left_x))
        self.line_left_y.set_data(time_list, list(self.data_left_y))
        self.line_right_x.set_data(time_list, list(self.data_right_x))
        self.line_right_y.set_data(time_list, list(self.data_right_y))

        # 调整坐标轴范围
        if len(time_list) > 0:
            self.ax.set_xlim(max(0, time_list[-1] - self.max_points), time_list[-1] + 5)

            all_y = list(self.data_left_x) + list(self.data_left_y) + \
                    list(self.data_right_x) + list(self.data_right_y)
            all_y = [y for y in all_y if not np.isnan(y)]
            if all_y:
                y_min, y_max = min(all_y), max(all_y)
                margin = (y_max - y_min) * 0.1 + 1
                self.ax.set_ylim(y_min - margin, y_max + margin)

        self.canvas.draw_idle()

    def clear(self):
        """清除数据"""
        self.data_left_x.clear()
        self.data_left_y.clear()
        self.data_right_x.clear()
        self.data_right_y.clear()
        self.time_data.clear()

        if MATPLOTLIB_AVAILABLE:
            self.line_left_x.set_data([], [])
            self.line_left_y.set_data([], [])
            self.line_right_x.set_data([], [])
            self.line_right_y.set_data([], [])
            self.canvas.draw_idle()


class StatusBar(ctk.CTkFrame):
    """底部状态栏"""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)

        self.configure(
            fg_color=UIConfig.BG_SECONDARY,
            corner_radius=0,
            height=35
        )

        # FPS 显示
        self.fps_label = ctk.CTkLabel(
            self,
            text="FPS: --",
            font=ctk.CTkFont(size=12),
            text_color=UIConfig.SUCCESS
        )
        self.fps_label.pack(side="left", padx=20)

        # 分隔符
        ctk.CTkLabel(
            self,
            text="|",
            text_color=UIConfig.TEXT_SECONDARY
        ).pack(side="left", padx=10)

        # 状态
        self.status_label = ctk.CTkLabel(
            self,
            text="状态: 就绪",
            font=ctk.CTkFont(size=12),
            text_color=UIConfig.TEXT_SECONDARY
        )
        self.status_label.pack(side="left", padx=10)

        # 保存路径
        self.path_label = ctk.CTkLabel(
            self,
            text="保存路径: ./output",
            font=ctk.CTkFont(size=12),
            text_color=UIConfig.TEXT_SECONDARY
        )
        self.path_label.pack(side="right", padx=20)

    def update_fps(self, fps: float):
        """更新FPS显示"""
        color = UIConfig.SUCCESS if fps >= 25 else (UIConfig.WARNING if fps >= 15 else UIConfig.ACCENT)
        self.fps_label.configure(text=f"FPS: {fps:.1f}", text_color=color)

    def update_status(self, status: str, color: str = None):
        """更新状态"""
        self.status_label.configure(
            text=f"状态: {status}",
            text_color=color or UIConfig.TEXT_SECONDARY
        )

    def update_path(self, path: str):
        """更新保存路径"""
        if len(path) > 40:
            path = "..." + path[-37:]
        self.path_label.configure(text=f"保存路径: {path}")


# ============================================================================
# 侧边栏
# ============================================================================
class Sidebar(ctk.CTkFrame):
    """左侧控制侧边栏"""

    def __init__(self, master, app: 'DualEyeTrackerApp', **kwargs):
        super().__init__(master, **kwargs)

        self.app = app

        self.configure(
            fg_color=UIConfig.BG_SECONDARY,
            corner_radius=0,
            width=UIConfig.SIDEBAR_WIDTH
        )

        # 防止自动调整大小
        self.pack_propagate(False)

        self._create_widgets()

    def _create_widgets(self):
        """创建侧边栏组件"""
        # Logo / 标题
        title_frame = ctk.CTkFrame(self, fg_color="transparent")
        title_frame.pack(fill="x", padx=15, pady=(20, 10))

        ctk.CTkLabel(
            title_frame,
            text="DualEyeTracker",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color=UIConfig.ACCENT
        ).pack(anchor="w")

        ctk.CTkLabel(
            title_frame,
            text="双眼追踪系统 v2.0",
            font=ctk.CTkFont(size=11),
            text_color=UIConfig.TEXT_SECONDARY
        ).pack(anchor="w")

        # 分隔线
        self._add_separator()

        # ========== 输入源配置 ==========
        self._create_section_header("输入源配置")

        # 输入类型
        self.input_type_var = ctk.StringVar(value="图片")
        ctk.CTkLabel(
            self,
            text="输入类型",
            font=ctk.CTkFont(size=12),
            text_color=UIConfig.TEXT_SECONDARY
        ).pack(anchor="w", padx=20, pady=(5, 2))

        self.input_type_menu = ctk.CTkOptionMenu(
            self,
            variable=self.input_type_var,
            values=["图片", "视频", "摄像头", "图片目录"],
            fg_color=UIConfig.BG_CARD,
            button_color=UIConfig.BG_CARD,
            button_hover_color=UIConfig.ACCENT,
            dropdown_fg_color=UIConfig.BG_CARD,
            dropdown_hover_color=UIConfig.ACCENT,
            width=240,
            command=self._on_input_type_change
        )
        self.input_type_menu.pack(padx=20, pady=5)

        # 文件选择按钮
        self.file_btn = ctk.CTkButton(
            self,
            text="选择文件...",
            fg_color=UIConfig.BG_CARD,
            hover_color=UIConfig.ACCENT,
            width=240,
            command=self._select_file
        )
        self.file_btn.pack(padx=20, pady=5)

        # 已选文件显示
        self.selected_file_label = ctk.CTkLabel(
            self,
            text="未选择文件",
            font=ctk.CTkFont(size=10),
            text_color=UIConfig.TEXT_SECONDARY,
            wraplength=230
        )
        self.selected_file_label.pack(anchor="w", padx=20, pady=(0, 5))

        # 摄像头ID（默认隐藏）
        self.camera_frame = ctk.CTkFrame(self, fg_color="transparent")

        ctk.CTkLabel(
            self.camera_frame,
            text="摄像头ID",
            font=ctk.CTkFont(size=12),
            text_color=UIConfig.TEXT_SECONDARY
        ).pack(side="left")

        self.camera_id_var = ctk.StringVar(value="0")
        ctk.CTkEntry(
            self.camera_frame,
            textvariable=self.camera_id_var,
            width=60,
            fg_color=UIConfig.BG_CARD,
            border_color=UIConfig.BG_CARD
        ).pack(side="right")

        # 分隔线
        self._add_separator()

        # ========== 眼睛检测模式 ==========
        self._create_section_header("眼睛检测模式")

        self.eye_mode_var = ctk.StringVar(value="dual")
        eye_modes = [
            ("dual", "双眼模式"),
            ("left", "仅左眼"),
            ("right", "仅右眼"),
            ("single", "单眼近景")
        ]

        for value, text in eye_modes:
            ctk.CTkRadioButton(
                self,
                text=text,
                variable=self.eye_mode_var,
                value=value,
                fg_color=UIConfig.ACCENT,
                hover_color=UIConfig.ACCENT_HOVER,
                border_color=UIConfig.TEXT_SECONDARY
            ).pack(anchor="w", padx=25, pady=3)

        # 分隔线
        self._add_separator()

        # ========== 图像增强模式 ==========
        self._create_section_header("图像增强模式")

        self.enhance_mode_var = ctk.StringVar(value="combined")
        enhance_modes = [
            ("combined", "组合增强"),
            ("clahe", "CLAHE"),
            ("gamma", "Gamma校正"),
            ("adaptive", "自适应"),
            ("ir_optimized", "红外优化")
        ]

        for value, text in enhance_modes:
            ctk.CTkRadioButton(
                self,
                text=text,
                variable=self.enhance_mode_var,
                value=value,
                fg_color=UIConfig.ACCENT,
                hover_color=UIConfig.ACCENT_HOVER,
                border_color=UIConfig.TEXT_SECONDARY
            ).pack(anchor="w", padx=25, pady=3)

        # 分隔线
        self._add_separator()

        # ========== 权重文件 ==========
        self._create_section_header("模型配置")

        self.weights_path_var = ctk.StringVar(value="weights/checkpoint2.pt")

        ctk.CTkButton(
            self,
            text="选择权重文件...",
            fg_color=UIConfig.BG_CARD,
            hover_color=UIConfig.ACCENT,
            width=240,
            command=self._select_weights
        ).pack(padx=20, pady=5)

        self.weights_label = ctk.CTkLabel(
            self,
            text="checkpoint2.pt",
            font=ctk.CTkFont(size=10),
            text_color=UIConfig.TEXT_SECONDARY,
            wraplength=230
        )
        self.weights_label.pack(anchor="w", padx=20, pady=(0, 5))

        # ========== 其他选项 ==========
        self._add_separator()
        self._create_section_header("其他选项")

        self.smooth_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            self,
            text="启用平滑",
            variable=self.smooth_var,
            fg_color=UIConfig.ACCENT,
            hover_color=UIConfig.ACCENT_HOVER,
            border_color=UIConfig.TEXT_SECONDARY
        ).pack(anchor="w", padx=25, pady=3)

        self.save_video_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            self,
            text="保存视频",
            variable=self.save_video_var,
            fg_color=UIConfig.ACCENT,
            hover_color=UIConfig.ACCENT_HOVER,
            border_color=UIConfig.TEXT_SECONDARY
        ).pack(anchor="w", padx=25, pady=3)

        self.save_data_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            self,
            text="保存追踪数据",
            variable=self.save_data_var,
            fg_color=UIConfig.ACCENT,
            hover_color=UIConfig.ACCENT_HOVER,
            border_color=UIConfig.TEXT_SECONDARY
        ).pack(anchor="w", padx=25, pady=3)

        # ========== 控制按钮 ==========
        # 弹性空间
        spacer = ctk.CTkFrame(self, fg_color="transparent")
        spacer.pack(fill="both", expand=True)

        # 按钮区
        btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        btn_frame.pack(fill="x", padx=15, pady=15)

        self.start_btn = ctk.CTkButton(
            btn_frame,
            text="▶ 开始处理",
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color=UIConfig.SUCCESS,
            hover_color="#00b359",
            height=45,
            command=self.app.start_processing
        )
        self.start_btn.pack(fill="x", pady=5)

        self.stop_btn = ctk.CTkButton(
            btn_frame,
            text="■ 停止",
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color=UIConfig.ACCENT,
            hover_color=UIConfig.ACCENT_HOVER,
            height=45,
            state="disabled",
            command=self.app.stop_processing
        )
        self.stop_btn.pack(fill="x", pady=5)

    def _create_section_header(self, text: str):
        """创建分区标题"""
        ctk.CTkLabel(
            self,
            text=text,
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=UIConfig.TEXT_PRIMARY
        ).pack(anchor="w", padx=15, pady=(10, 5))

    def _add_separator(self):
        """添加分隔线"""
        sep = ctk.CTkFrame(
            self,
            fg_color=UIConfig.TEXT_SECONDARY,
            height=1
        )
        sep.pack(fill="x", padx=15, pady=10)

    def _on_input_type_change(self, value: str):
        """输入类型改变"""
        if value == "摄像头":
            self.file_btn.pack_forget()
            self.selected_file_label.pack_forget()
            self.camera_frame.pack(padx=20, pady=5, fill="x")
        else:
            self.camera_frame.pack_forget()
            self.file_btn.pack(padx=20, pady=5)
            self.selected_file_label.pack(anchor="w", padx=20, pady=(0, 5))

            if value == "图片":
                self.file_btn.configure(text="选择图片...")
            elif value == "视频":
                self.file_btn.configure(text="选择视频...")
            elif value == "图片目录":
                self.file_btn.configure(text="选择目录...")

    def _select_file(self):
        """选择文件"""
        input_type = self.input_type_var.get()

        if input_type == "图片":
            path = ctk.filedialog.askopenfilename(
                title="选择图片",
                filetypes=[("图像文件", "*.jpg *.jpeg *.png *.bmp *.tiff *.webp")]
            )
        elif input_type == "视频":
            path = ctk.filedialog.askopenfilename(
                title="选择视频",
                filetypes=[("视频文件", "*.mp4 *.avi *.mov *.mkv *.wmv")]
            )
        elif input_type == "图片目录":
            path = ctk.filedialog.askdirectory(title="选择图片目录")
        else:
            return

        if path:
            self.app.input_path = path
            filename = Path(path).name
            if len(filename) > 30:
                filename = filename[:27] + "..."
            self.selected_file_label.configure(text=filename)
            self.app.log_widget.log(f"已选择: {path}", "INFO")

    def _select_weights(self):
        """选择权重文件"""
        path = ctk.filedialog.askopenfilename(
            title="选择权重文件",
            filetypes=[("PyTorch模型", "*.pt *.pth")]
        )
        if path:
            self.weights_path_var.set(path)
            filename = Path(path).name
            self.weights_label.configure(text=filename)
            self.app.log_widget.log(f"已选择权重: {filename}", "INFO")

    def set_running_state(self, running: bool):
        """设置运行状态"""
        if running:
            self.start_btn.configure(state="disabled")
            self.stop_btn.configure(state="normal")
        else:
            self.start_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")


# ============================================================================
# 主应用
# ============================================================================
class DualEyeTrackerApp(ctk.CTk):
    """双眼追踪系统主应用"""

    def __init__(self):
        super().__init__()

        # 窗口配置
        self.title("DualEyeTracker - 双眼追踪系统")
        self.geometry(f"{UIConfig.WINDOW_WIDTH}x{UIConfig.WINDOW_HEIGHT}")
        self.minsize(UIConfig.MIN_WIDTH, UIConfig.MIN_HEIGHT)

        # 设置深色主题
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # 设置背景色
        self.configure(fg_color=UIConfig.BG_DARK)

        # 状态变量
        self.input_path: Optional[str] = None
        self.is_running = False
        self.processing_thread: Optional[threading.Thread] = None
        self.frame_queue = queue.Queue(maxsize=5)
        self.stop_event = threading.Event()

        # FPS计算
        self.fps_counter = deque(maxlen=30)
        self.frame_idx = 0

        # 创建界面
        self._create_layout()

        # 绑定关闭事件
        self.protocol("WM_DELETE_WINDOW", self._on_closing)

        # 启动UI更新循环
        self._update_ui()

    def _create_layout(self):
        """创建布局"""
        # 主容器
        self.main_container = ctk.CTkFrame(self, fg_color="transparent")
        self.main_container.pack(fill="both", expand=True)

        # 侧边栏
        self.sidebar = Sidebar(self.main_container, app=self)
        self.sidebar.pack(side="left", fill="y")

        # 右侧内容区
        content_frame = ctk.CTkFrame(self.main_container, fg_color="transparent")
        content_frame.pack(side="right", fill="both", expand=True, padx=10, pady=10)

        # 上部：视频显示区
        video_frame = ctk.CTkFrame(content_frame, fg_color="transparent")
        video_frame.pack(fill="x", pady=(0, 10))

        # 配置列权重，使两个视频组件平分空间
        video_frame.columnconfigure(0, weight=1)
        video_frame.columnconfigure(1, weight=1)

        self.left_eye_widget = VideoDisplayWidget(
            video_frame,
            title="Left Eye 左眼"
        )
        self.left_eye_widget.grid(row=0, column=0, sticky="nsew", padx=(0, 5))

        self.right_eye_widget = VideoDisplayWidget(
            video_frame,
            title="Right Eye 右眼"
        )
        self.right_eye_widget.grid(row=0, column=1, sticky="nsew", padx=(5, 0))

        # 下部：日志和曲线图
        bottom_frame = ctk.CTkFrame(content_frame, fg_color="transparent")
        bottom_frame.pack(fill="both", expand=True)

        # 配置列权重
        bottom_frame.columnconfigure(0, weight=1)
        bottom_frame.columnconfigure(1, weight=1)
        bottom_frame.rowconfigure(0, weight=1)

        self.log_widget = LogWidget(bottom_frame)
        self.log_widget.grid(row=0, column=0, sticky="nsew", padx=(0, 5))

        self.chart_widget = ChartWidget(bottom_frame)
        self.chart_widget.grid(row=0, column=1, sticky="nsew", padx=(5, 0))

        # 状态栏
        self.status_bar = StatusBar(self)
        self.status_bar.pack(side="bottom", fill="x")

        # 初始日志
        self.log_widget.log("系统初始化完成", "SUCCESS")
        self.log_widget.log("请选择输入源并点击开始处理", "INFO")

    def start_processing(self):
        """开始处理"""
        input_type = self.sidebar.input_type_var.get()

        # 验证输入
        if input_type == "摄像头":
            try:
                camera_id = int(self.sidebar.camera_id_var.get())
            except ValueError:
                self.log_widget.log("摄像头ID无效", "ERROR")
                return
            self.input_path = camera_id
        elif not self.input_path:
            self.log_widget.log("请先选择输入文件", "ERROR")
            return

        # 检查权重文件
        weights_path = self.sidebar.weights_path_var.get()
        if not os.path.exists(weights_path):
            self.log_widget.log(f"权重文件不存在: {weights_path}", "WARNING")

        self.is_running = True
        self.stop_event.clear()
        self.frame_idx = 0
        self.fps_counter.clear()

        self.sidebar.set_running_state(True)
        self.status_bar.update_status("运行中", UIConfig.SUCCESS)
        self.log_widget.log("开始处理...", "SUCCESS")

        # 启动处理线程
        self.processing_thread = threading.Thread(
            target=self._processing_loop,
            daemon=True
        )
        self.processing_thread.start()

    def stop_processing(self):
        """停止处理"""
        self.is_running = False
        self.stop_event.set()

        self.sidebar.set_running_state(False)
        self.status_bar.update_status("已停止", UIConfig.WARNING)
        self.log_widget.log("处理已停止", "WARNING")

        # 清空队列
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break

    def _processing_loop(self):
        """处理循环（在子线程中运行）"""
        input_type = self.sidebar.input_type_var.get()
        eye_mode = self.sidebar.eye_mode_var.get()
        enhance_mode = self.sidebar.enhance_mode_var.get()

        cap = None

        try:
            # 尝试导入处理模块
            try:
                from config import Config
                from eye_detector import DualEyeDetector, SingleEyeDetector
                from image_enhancer import ImageEnhancer
                from ellipse_segmentor import EllipseSegmentor, visualize_result

                # 初始化组件
                config = Config()
                config.enhance_mode = enhance_mode
                config.smooth_enabled = self.sidebar.smooth_var.get()

                weights_path = self.sidebar.weights_path_var.get()
                if os.path.exists(weights_path):
                    config.weights_path = weights_path

                segmentor = EllipseSegmentor(config)
                enhancer = ImageEnhancer(config)

                if eye_mode == "single":
                    detector = SingleEyeDetector()
                else:
                    detector = DualEyeDetector(config)

                use_real_processing = True
                self._log_safe("模型加载完成", "SUCCESS")

            except ImportError as e:
                use_real_processing = False
                self._log_safe(f"处理模块未找到，使用演示模式: {e}", "WARNING")

            # 打开视频源
            if input_type == "摄像头":
                cap = cv2.VideoCapture(int(self.input_path))
                self._log_safe(f"打开摄像头 {self.input_path}", "INFO")
            elif input_type == "视频":
                cap = cv2.VideoCapture(self.input_path)
                self._log_safe(f"打开视频: {Path(self.input_path).name}", "INFO")
            elif input_type == "图片":
                # 单张图片处理
                frame = cv2.imdecode(
                    np.fromfile(self.input_path, dtype=np.uint8),
                    cv2.IMREAD_COLOR
                )
                if frame is not None:
                    self._process_single_frame(
                        frame, eye_mode,
                        locals().get('detector'),
                        locals().get('enhancer'),
                        locals().get('segmentor'),
                        use_real_processing if 'use_real_processing' in dir() else False
                    )
                    self._log_safe("图片处理完成", "SUCCESS")
                else:
                    self._log_safe("无法读取图片", "ERROR")
                return
            elif input_type == "图片目录":
                self._process_image_directory(
                    self.input_path, eye_mode,
                    locals().get('detector'),
                    locals().get('enhancer'),
                    locals().get('segmentor'),
                    use_real_processing if 'use_real_processing' in dir() else False
                )
                return

            if cap is None or not cap.isOpened():
                self._log_safe("无法打开视频源", "ERROR")
                return

            # 视频处理循环
            while not self.stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    if input_type != "摄像头":
                        self._log_safe("视频处理完成", "SUCCESS")
                    break

                start_time = time.time()

                # 处理帧
                if use_real_processing:
                    self._process_frame_with_model(
                        frame, eye_mode, detector, enhancer, segmentor
                    )
                else:
                    self._process_frame_demo(frame, eye_mode)

                # 计算FPS
                elapsed = time.time() - start_time
                if elapsed > 0:
                    self.fps_counter.append(1.0 / elapsed)

                self.frame_idx += 1

                # 控制帧率
                time.sleep(max(0, 1/30 - elapsed))

        except Exception as e:
            import traceback
            self._log_safe(f"处理出错: {e}\n{traceback.format_exc()}", "ERROR")

        finally:
            if cap is not None:
                cap.release()

            self.after(0, self._on_processing_done)

    def _process_frame_with_model(self, frame, eye_mode, detector, enhancer, segmentor):
        """使用模型处理帧"""
        try:
            from ellipse_segmentor import visualize_result

            # 检测眼睛
            if eye_mode == "single":
                eye_region = detector.detect(frame)
                if eye_region:
                    eye_img = enhancer.enhance(eye_region.image)
                    result = segmentor.segment(eye_img)
                    vis = visualize_result(eye_img, result)

                    # 放入队列
                    self.frame_queue.put(("left", vis))

                    if result and result.pupil_ellipse:
                        center = result.pupil_ellipse.center
                        self.after(0, lambda: self.chart_widget.update_data(
                            self.frame_idx, center, None
                        ))
            else:
                eyes = detector.detect(frame)

                for eye in eyes:
                    eye_img = enhancer.enhance(eye.image)
                    result = segmentor.segment(eye_img)
                    vis = visualize_result(eye_img, result)

                    if eye.is_left:
                        self.frame_queue.put(("left", vis))
                        if result and result.pupil_ellipse:
                            left_pos = result.pupil_ellipse.center
                        else:
                            left_pos = None
                    else:
                        self.frame_queue.put(("right", vis))
                        if result and result.pupil_ellipse:
                            right_pos = result.pupil_ellipse.center
                        else:
                            right_pos = None

                # 更新曲线
                if 'left_pos' in dir() or 'right_pos' in dir():
                    self.after(0, lambda: self.chart_widget.update_data(
                        self.frame_idx,
                        left_pos if 'left_pos' in dir() else None,
                        right_pos if 'right_pos' in dir() else None
                    ))

        except Exception as e:
            self._log_safe(f"帧处理出错: {e}", "ERROR")

    def _process_frame_demo(self, frame, eye_mode):
        """演示模式处理帧"""
        h, w = frame.shape[:2]

        # 简单的眼睛区域模拟
        left_region = frame[h//4:3*h//4, w//8:w//2-w//8]
        right_region = frame[h//4:3*h//4, w//2+w//8:7*w//8]

        if left_region.size > 0:
            self.frame_queue.put(("left", left_region))
        if right_region.size > 0:
            self.frame_queue.put(("right", right_region))

        # 模拟曲线数据
        import random
        left_pos = (160 + random.gauss(0, 5), 120 + random.gauss(0, 5))
        right_pos = (160 + random.gauss(0, 5), 120 + random.gauss(0, 5))

        self.after(0, lambda: self.chart_widget.update_data(
            self.frame_idx, left_pos, right_pos
        ))

    def _process_single_frame(self, frame, eye_mode, detector, enhancer, segmentor, use_real):
        """处理单张图片"""
        if use_real and detector and enhancer and segmentor:
            self._process_frame_with_model(frame, eye_mode, detector, enhancer, segmentor)
        else:
            self._process_frame_demo(frame, eye_mode)

    def _process_image_directory(self, dir_path, eye_mode, detector, enhancer, segmentor, use_real):
        """处理图片目录"""
        from pathlib import Path

        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        image_files = [
            f for f in Path(dir_path).iterdir()
            if f.suffix.lower() in image_extensions
        ]

        self._log_safe(f"找到 {len(image_files)} 张图片", "INFO")

        for i, img_path in enumerate(image_files):
            if self.stop_event.is_set():
                break

            frame = cv2.imdecode(
                np.fromfile(str(img_path), dtype=np.uint8),
                cv2.IMREAD_COLOR
            )

            if frame is not None:
                self._process_single_frame(frame, eye_mode, detector, enhancer, segmentor, use_real)
                self._log_safe(f"处理 [{i+1}/{len(image_files)}]: {img_path.name}", "INFO")
                self.frame_idx += 1
                time.sleep(0.1)  # 留时间显示

        self._log_safe("目录处理完成", "SUCCESS")

    def _log_safe(self, message: str, level: str = "INFO"):
        """线程安全的日志输出"""
        self.after(0, lambda: self.log_widget.log(message, level))

    def _on_processing_done(self):
        """处理完成回调"""
        self.is_running = False
        self.sidebar.set_running_state(False)
        self.status_bar.update_status("完成", UIConfig.SUCCESS)

    def _update_ui(self):
        """UI更新循环"""
        # 更新视频显示
        try:
            while True:
                eye_type, frame = self.frame_queue.get_nowait()
                if eye_type == "left":
                    self.left_eye_widget.update_frame(frame)
                else:
                    self.right_eye_widget.update_frame(frame)
        except queue.Empty:
            pass

        # 更新FPS
        if self.fps_counter:
            avg_fps = sum(self.fps_counter) / len(self.fps_counter)
            self.status_bar.update_fps(avg_fps)

        # 继续循环
        self.after(33, self._update_ui)  # ~30fps

    def _on_closing(self):
        """关闭窗口"""
        self.stop_processing()
        self.destroy()


# ============================================================================
# 入口
# ============================================================================
def main():
    """主函数"""
    # 设置DPI感知（Windows）
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except:
        pass

    app = DualEyeTrackerApp()
    app.mainloop()


if __name__ == "__main__":
    main()
