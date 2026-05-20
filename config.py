#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DualEyeTracker配置文件
"""

import os
from dataclasses import dataclass
from typing import Tuple, Optional

@dataclass
class Config:
    """全局配置类"""
    
    # 模型配置
    model_input_size: Tuple[int, int] = (240, 320)  # H, W
    num_classes: int = 3  # 背景、虹膜、瞳孔
    
    # 眼睛检测配置 (MediaPipe)
    max_num_faces: int = 1
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    eye_padding: float = 0.3  # 眼睛区域扩展比例
    
    # 图像增强配置
    enhance_mode: str = 'combined '  # clahe, adaptive, gamma, combined
    clahe_clip_limit: float = 3.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    gamma_value: float = 2.2
    
    # 低亮度检测阈值
    dark_threshold: int = 20  # 像素平均值低于此值视为过暗
    brightness_boost: float = 2.0  # 亮度增强倍数
    
    # 分割配置
    temperature: float = 4.0  # softmax温度
    
    # RANSAC配置
    ransac_min_samples: int = 15
    ransac_max_trials: int = 40
    ransac_threshold: float = 5e-3
    ransac_min_inliers: int = 15
    
    # 平滑参数
    smooth_enabled: bool = False  # 是否启用平滑（禁用以提高响应速度）
    smooth_alpha: float = 0.8    # 平滑系数 (0-1)，越大响应越快
    
    # 输出配置
    save_video: bool = True
    save_data: bool = True
    show_preview: bool = True
    video_fps: int = 30
    
    # 路径配置

    weights_path: str = 'D:\\study\\program\\iris\\Framework\\DualEyeTracker\\weights\\checkpoint2.pt'
    output_dir: str = './output'
    
    def __post_init__(self):
        """创建输出目录"""
        os.makedirs(self.output_dir, exist_ok=True)


# 默认配置实例
default_config = Config()


# MediaPipe眼睛关键点索引
# 左眼关键点
LEFT_EYE_INDICES = [
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398
]

# 右眼关键点
RIGHT_EYE_INDICES = [
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246
]

# 左眼虹膜关键点
LEFT_IRIS_INDICES = [474, 475, 476, 477]

# 右眼虹膜关键点
RIGHT_IRIS_INDICES = [469, 470, 471, 472]