#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工具函数模块
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional, Dict, Union
from dataclasses import dataclass
import json
import os


@dataclass
class EyeTrackingData:
    """单帧眼睛追踪数据"""
    frame_id: int
    timestamp: float
    left_eye: Optional[Dict] = None
    right_eye: Optional[Dict] = None
    
    def to_dict(self) -> Dict:
        return {
            'frame_id': self.frame_id,
            'timestamp': self.timestamp,
            'left_eye': self.left_eye,
            'right_eye': self.right_eye
        }


class DataRecorder:
    """数据记录器"""
    
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.data: List[EyeTrackingData] = []
    
    def add_frame(self, data: EyeTrackingData):
        """添加一帧数据"""
        self.data.append(data)
    
    def save_json(self, filename: str = 'tracking_data.json'):
        """保存为JSON格式"""
        filepath = os.path.join(self.output_dir, filename)
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump([d.to_dict() for d in self.data], f, indent=2)
            print(f"数据已保存到: {filepath}")
        except Exception as e:
            print(f"保存JSON失败: {e}")
    
    def save_numpy(self, filename: str = 'tracking_data.npy'):
        """保存为NumPy格式"""
        filepath = os.path.join(self.output_dir, filename)
        try:
            np.save(filepath, [d.to_dict() for d in self.data], allow_pickle=True)
            print(f"数据已保存到: {filepath}")
        except Exception as e:
            print(f"保存NumPy失败: {e}")


class VideoWriter:
    """视频写入器"""
    
    def __init__(self, output_path: str, fps: int = 30, frame_size: Tuple[int, int] = None):
        self.output_path = output_path
        self.fps = fps
        self.frame_size = frame_size
        self.writer = None
    
    def write(self, frame: np.ndarray):
        """写入一帧"""
        if frame is None or frame.size == 0:
            return
        
        if self.writer is None:
            h, w = frame.shape[:2]
            self.frame_size = (w, h)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.writer = cv2.VideoWriter(self.output_path, fourcc, self.fps, self.frame_size)
        
        if len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        
        self.writer.write(frame)
    
    def release(self):
        """释放资源"""
        if self.writer is not None:
            self.writer.release()
            print(f"视频已保存到: {self.output_path}")


class AdaptiveSmoother:
    """
    自适应平滑器 - 根据运动速度自动调整平滑强度
    快速运动时减少平滑以保持响应，慢速运动时增加平滑以减少抖动
    """
    
    def __init__(self, 
                 min_alpha: float = 0.3,      # 最小alpha（最平滑）
                 max_alpha: float = 0.95,     # 最大alpha（最快响应）
                 velocity_threshold: float = 5.0,  # 速度阈值
                 jitter_threshold: float = 2.0):   # 抖动阈值
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        self.velocity_threshold = velocity_threshold
        self.jitter_threshold = jitter_threshold
        self.history = []
        self.max_history = 5
    
    def smooth(self, current: np.ndarray, previous: np.ndarray) -> np.ndarray:
        """
        自适应平滑
        
        Args:
            current: 当前帧参数
            previous: 上一帧参数
            
        Returns:
            平滑后的参数
        """
        if previous is None or np.any(previous[:4] == -1):
            self.history = [current.copy()]
            return current
        
        if current is None or np.any(current[:4] == -1):
            return previous
        
        # 计算中心点的移动距离
        velocity = np.sqrt((current[0] - previous[0])**2 + (current[1] - previous[1])**2)
        
        # 更新历史
        self.history.append(current.copy())
        if len(self.history) > self.max_history:
            self.history.pop(0)
        
        # 计算抖动（历史数据的标准差）
        if len(self.history) >= 3:
            history_array = np.array(self.history)
            jitter = np.mean(np.std(history_array[:, :2], axis=0))
        else:
            jitter = 0
        
        # 根据速度和抖动自适应调整alpha
        if velocity > self.velocity_threshold:
            # 快速运动：使用高alpha（快速响应）
            alpha = self.max_alpha
        elif jitter < self.jitter_threshold:
            # 低抖动：使用中等alpha
            alpha = (self.min_alpha + self.max_alpha) / 2
        else:
            # 高抖动：使用低alpha（更平滑）
            alpha = self.min_alpha
        
        # 执行平滑
        smoothed = alpha * current + (1 - alpha) * previous
        
        return smoothed


class OneEuroFilter:
    """
    1€ 滤波器 - 专为实时交互设计的低延迟平滑滤波器
    在低速时提供强平滑，在高速时减少延迟
    """
    
    def __init__(self, 
                 min_cutoff: float = 1.0,    # 最小截止频率（越小越平滑）
                 beta: float = 0.007,         # 速度系数（越大对速度越敏感）
                 d_cutoff: float = 1.0):      # 导数截止频率
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None
    
    def _smoothing_factor(self, t_e: float, cutoff: float) -> float:
        """计算平滑因子"""
        r = 2 * np.pi * cutoff * t_e
        return r / (r + 1)
    
    def _exponential_smoothing(self, a: float, x: np.ndarray, x_prev: np.ndarray) -> np.ndarray:
        """指数平滑"""
        return a * x + (1 - a) * x_prev
    
    def filter(self, x: np.ndarray, t: float = None) -> np.ndarray:
        """
        滤波
        
        Args:
            x: 当前值
            t: 当前时间戳（可选，默认使用固定时间间隔）
            
        Returns:
            滤波后的值
        """
        import time
        if t is None:
            t = time.time()
        
        if self.x_prev is None:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            self.t_prev = t
            return x
        
        # 计算时间间隔
        t_e = t - self.t_prev
        if t_e <= 0:
            t_e = 1.0 / 30.0  # 默认30fps
        
        # 计算导数
        dx = (x - self.x_prev) / t_e
        
        # 平滑导数
        a_d = self._smoothing_factor(t_e, self.d_cutoff)
        dx_hat = self._exponential_smoothing(a_d, dx, self.dx_prev)
        
        # 计算自适应截止频率
        speed = np.abs(dx_hat)
        cutoff = self.min_cutoff + self.beta * speed
        
        # 平滑信号
        a = self._smoothing_factor(t_e, np.mean(cutoff))
        x_hat = self._exponential_smoothing(a, x, self.x_prev)
        
        # 更新状态
        self.x_prev = x_hat.copy()
        self.dx_prev = dx_hat.copy()
        self.t_prev = t
        
        return x_hat


def create_side_by_side_view(
    left_eye_img: Optional[np.ndarray],
    right_eye_img: Optional[np.ndarray],
    target_height: int = 200
) -> np.ndarray:
    """创建左右眼并排视图"""
    
    def resize_to_height(img, height):
        if img is None or img.size == 0:
            return np.zeros((height, int(height * 1.5), 3), dtype=np.uint8)
        h, w = img.shape[:2]
        if h == 0:
            return np.zeros((height, int(height * 1.5), 3), dtype=np.uint8)
        scale = height / h
        new_w = max(int(w * scale), 1)
        resized = cv2.resize(img, (new_w, height))
        if len(resized.shape) == 2:
            resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        return resized
    
    left = resize_to_height(left_eye_img, target_height)
    right = resize_to_height(right_eye_img, target_height)
    
    # 添加标签
    cv2.putText(left, "LEFT", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(right, "RIGHT", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    
    # 水平拼接
    combined = np.hstack([left, right])
    
    return combined


def create_dashboard(
    original_frame: np.ndarray,
    left_eye_result: Optional[np.ndarray],
    right_eye_result: Optional[np.ndarray],
    info_text: List[str] = None
) -> np.ndarray:
    """创建仪表板视图"""
    
    if original_frame is None or original_frame.size == 0:
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    # 调整原始帧大小
    h, w = original_frame.shape[:2]
    max_width = 640
    if w > max_width:
        scale = max_width / w
        original_frame = cv2.resize(original_frame, (max_width, int(h * scale)))
    
    if len(original_frame.shape) == 2:
        original_frame = cv2.cvtColor(original_frame, cv2.COLOR_GRAY2BGR)
    
    # 创建眼睛视图
    eye_view = create_side_by_side_view(left_eye_result, right_eye_result, 150)
    
    # 调整宽度匹配
    eye_w = eye_view.shape[1]
    orig_w = original_frame.shape[1]
    
    if eye_w < orig_w:
        pad = (orig_w - eye_w) // 2
        eye_view = cv2.copyMakeBorder(eye_view, 0, 0, pad, orig_w - eye_w - pad, 
                                       cv2.BORDER_CONSTANT, value=(0, 0, 0))
    elif eye_w > orig_w:
        eye_view = cv2.resize(eye_view, (orig_w, eye_view.shape[0]))
    
    # 垂直拼接
    dashboard = np.vstack([original_frame, eye_view])
    
    # 添加信息文本
    if info_text:
        y_offset = dashboard.shape[0] - 10
        for i, text in enumerate(reversed(info_text)):
            cv2.putText(dashboard, text, (10, y_offset - i * 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return dashboard


def draw_ellipse_on_image(
    image: np.ndarray,
    center: Tuple[float, float],
    axes: Tuple[float, float],
    angle: float,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2
) -> np.ndarray:
    """在图像上绘制椭圆"""
    output = image.copy()
    if len(output.shape) == 2:
        output = cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)
    
    try:
        cv2.ellipse(
            output,
            (int(center[0]), int(center[1])),
            (int(max(axes[0], 1)), int(max(axes[1], 1))),
            np.rad2deg(angle),
            0, 360,
            color, thickness
        )
    except:
        pass
    
    return output


def compute_gaze_direction(
    pupil_center: Tuple[float, float],
    iris_center: Tuple[float, float],
    eye_bbox: Tuple[int, int, int, int]
) -> Tuple[float, float]:
    """计算注视方向"""
    x, y, w, h = eye_bbox
    offset_x = pupil_center[0] - iris_center[0]
    offset_y = pupil_center[1] - iris_center[1]
    gaze_x = np.clip(offset_x / (w * 0.1 + 1e-6), -1, 1)
    gaze_y = np.clip(offset_y / (h * 0.1 + 1e-6), -1, 1)
    return gaze_x, gaze_y


def smooth_ellipse_params(
    current: Union[np.ndarray, None],
    previous: Union[np.ndarray, None],
    alpha: float = 0.7
) -> np.ndarray:
    """
    平滑椭圆参数（指数移动平均）
    
    Args:
        current: 当前帧参数
        previous: 上一帧参数
        alpha: 平滑系数 (0-1)，越大响应越快
    """
    if current is None:
        if previous is None:
            return np.array([-1, -1, -1, -1, 0], dtype=np.float32)
        return np.array(previous, dtype=np.float32)
    
    current = np.array(current, dtype=np.float32)
    
    if previous is None:
        return current
    
    previous = np.array(previous, dtype=np.float32)
    
    current_invalid = len(current) < 5 or np.any(current[:4] == -1) or np.any(np.isnan(current))
    previous_invalid = len(previous) < 5 or np.any(previous[:4] == -1) or np.any(np.isnan(previous))
    
    if current_invalid and previous_invalid:
        return np.array([-1, -1, -1, -1, 0], dtype=np.float32)
    elif current_invalid:
        return previous
    elif previous_invalid:
        return current
    
    # 自适应alpha：根据移动距离调整
    velocity = np.sqrt((current[0] - previous[0])**2 + (current[1] - previous[1])**2)
    
    # 快速移动时使用更高的alpha（更快响应）
    if velocity > 10:
        adaptive_alpha = min(0.95, alpha + 0.2)
    elif velocity > 5:
        adaptive_alpha = alpha
    else:
        # 慢速移动时使用更低的alpha（更平滑）
        adaptive_alpha = max(0.4, alpha - 0.2)
    
    smoothed = adaptive_alpha * current + (1 - adaptive_alpha) * previous
    return smoothed


class FrameRateCounter:
    """帧率计数器"""
    
    def __init__(self, window_size: int = 30):
        self.window_size = window_size
        self.timestamps = []
    
    def tick(self) -> float:
        """记录一帧并返回当前帧率"""
        import time
        current_time = time.time()
        self.timestamps.append(current_time)
        
        if len(self.timestamps) > self.window_size:
            self.timestamps.pop(0)
        
        if len(self.timestamps) < 2:
            return 0.0
        
        elapsed = self.timestamps[-1] - self.timestamps[0]
        if elapsed > 0:
            return (len(self.timestamps) - 1) / elapsed
        return 0.0


def normalize_image(image: np.ndarray) -> np.ndarray:
    """标准化图像到0-255范围"""
    if image is None or image.size == 0:
        return image
    
    if image.dtype == np.float32 or image.dtype == np.float64:
        min_val = image.min()
        max_val = image.max()
        if max_val - min_val > 0:
            normalized = (image - min_val) / (max_val - min_val) * 255
        else:
            normalized = np.zeros_like(image)
        return normalized.astype(np.uint8)
    return image


def resize_with_aspect_ratio(
    image: np.ndarray,
    target_size: Tuple[int, int],
    pad_color: int = 0
) -> Tuple[np.ndarray, Tuple[float, int, int]]:
    """保持宽高比调整图像大小"""
    if image is None or image.size == 0:
        return np.zeros((target_size[0], target_size[1]), dtype=np.uint8), (1.0, 0, 0)
    
    target_h, target_w = target_size
    h, w = image.shape[:2]
    
    if h == 0 or w == 0:
        return np.zeros((target_h, target_w), dtype=np.uint8), (1.0, 0, 0)
    
    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    resized = cv2.resize(image, (new_w, new_h))
    
    pad_top = (target_h - new_h) // 2
    pad_bottom = target_h - new_h - pad_top
    pad_left = (target_w - new_w) // 2
    pad_right = target_w - new_w - pad_left
    
    if len(resized.shape) == 2:
        padded = cv2.copyMakeBorder(resized, pad_top, pad_bottom, pad_left, pad_right,
                                     cv2.BORDER_CONSTANT, value=pad_color)
    else:
        padded = cv2.copyMakeBorder(resized, pad_top, pad_bottom, pad_left, pad_right,
                                     cv2.BORDER_CONSTANT, value=(pad_color, pad_color, pad_color))
    
    return padded, (scale, pad_top, pad_left)


def get_eye_aspect_ratio(landmarks: np.ndarray) -> float:
    """计算眼睛纵横比（EAR）"""
    if landmarks is None or len(landmarks) < 6:
        return 0.0
    
    try:
        v1 = np.linalg.norm(landmarks[1] - landmarks[5])
        v2 = np.linalg.norm(landmarks[2] - landmarks[4])
        h = np.linalg.norm(landmarks[0] - landmarks[3])
        
        if h == 0:
            return 0.0
        
        ear = (v1 + v2) / (2.0 * h)
        return ear
    except:
        return 0.0


def is_blink(ear: float, threshold: float = 0.2) -> bool:
    """检测是否眨眼"""
    return ear < threshold