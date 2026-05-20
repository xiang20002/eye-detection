#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
椭圆分割模块 - 使用神经网络进行瞳孔和虹膜分割
使用回归模块(regressionModule)输出的椭圆参数
"""

import cv2
import torch
import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass

from config import Config, default_config
from models.densenet import DenseNet2D, load_pretrained_weights


@dataclass
class EllipseParams:
    """椭圆参数数据类"""
    center_x: float
    center_y: float
    axis_a: float
    axis_b: float
    angle: float
    
    def to_array(self) -> np.ndarray:
        return np.array([self.center_x, self.center_y, self.axis_a, self.axis_b, self.angle])
    
    @classmethod
    def from_array(cls, arr: np.ndarray) -> 'EllipseParams':
        if arr is None or len(arr) < 5:
            return cls(-1, -1, -1, -1, 0)
        return cls(float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]), float(arr[4]))
    
    def is_valid(self) -> bool:
        return not np.any(np.array([self.center_x, self.center_y, self.axis_a, self.axis_b]) == -1)


@dataclass
class SegmentationResult:
    """分割结果数据类"""
    seg_map: np.ndarray
    pupil_ellipse: EllipseParams
    iris_ellipse: EllipseParams
    confidence: float = 0.0


class EllipseSegmentor:
    """椭圆分割器 - 优先根据分割掩码拟合椭圆"""
    
    def __init__(self, config: Config = default_config, weights_path: Optional[str] = None, force_cpu: bool = False):
        self.config = config
        
        if force_cpu:
            self.device = torch.device('cpu')
        elif torch.cuda.is_available():
            self.device = torch.device('cuda')
            print(f"使用GPU: {torch.cuda.get_device_name(0)}")
        else:
            self.device = torch.device('cpu')
            print("使用CPU")
        
        self.model = DenseNet2D()
        weights_path = weights_path or config.weights_path
        if weights_path:
            try:
                self.model = load_pretrained_weights(self.model, weights_path)
                print(f"加载权重: {weights_path}")
            except Exception as e:
                print(f"加载权重失败: {e}")
        
        self.model.to(self.device)
        self.model.eval()
        self.input_size = config.model_input_size  # (H, W) = (240, 320)
    
    def segment(self, image: np.ndarray) -> SegmentationResult:
        """分割图像并根据分割掩码拟合椭圆参数"""
        try:
            if image is None or image.size == 0:
                return self._empty_result((100, 100))
            
            orig_shape = image.shape[:2]
            tensor, scale_shift = self._preprocess(image)
            
            with torch.no_grad():
                seg_out, el_out, latent = self.model(tensor.to(self.device))
            
            # 获取分割图
            seg_map = torch.argmax(seg_out, dim=1).squeeze().cpu().numpy().astype(np.uint8)
            seg_map = self._rescale_segmap(seg_map, scale_shift, orig_shape)
            
            # 回归结果作为回退：掩码无法拟合时使用
            reg_pupil_el, reg_iris_el = self._decode_ellipse_params(el_out, orig_shape, scale_shift)
            pupil_el, iris_el = self._fit_ellipses_from_segmap(seg_map, reg_pupil_el, reg_iris_el)
            
            confidence = self._compute_confidence(seg_map)
            
            return SegmentationResult(
                seg_map=seg_map,
                pupil_ellipse=EllipseParams.from_array(pupil_el),
                iris_ellipse=EllipseParams.from_array(iris_el),
                confidence=confidence
            )
        except Exception as e:
            print(f"分割失败: {e}")
            import traceback
            traceback.print_exc()
            return self._empty_result(image.shape[:2] if image is not None else (100, 100))
    
    def _decode_ellipse_params(self, el_out: torch.Tensor, orig_shape: Tuple[int, int], 
                                scale_shift: Tuple[float, int]) -> Tuple[np.ndarray, np.ndarray]:
        """
        解码回归模块输出的椭圆参数
        
        回归模块输出格式 (10个参数):
        - [0:2]: 瞳孔中心 (tanh激活, 范围[-1,1])
        - [2:4]: 瞳孔轴长 (sigmoid激活, 范围[0,1])
        - [4]: 瞳孔角度
        - [5:7]: 虹膜中心 (tanh激活, 范围[-1,1])
        - [7:9]: 虹膜轴长 (sigmoid激活, 范围[0,1])
        - [9]: 虹膜角度
        """
        el = el_out.squeeze().cpu().numpy()
        
        orig_h, orig_w = orig_shape
        scale, shift = scale_shift
        
        # 模型输入尺寸
        model_h, model_w = self.input_size
        
        # 瞳孔参数
        # 中心点: 从归一化坐标[-1,1]转换到图像坐标
        pup_cx_norm = el[0]  # x方向 [-1, 1]
        pup_cy_norm = el[1]  # y方向 [-1, 1]
        pup_cx = (pup_cx_norm + 1) / 2 * model_w  # 转换到模型输入尺寸
        pup_cy = (pup_cy_norm + 1) / 2 * model_h
        
        # 轴长: 从归一化[0,1]转换到像素
        # 假设最大轴长为图像宽度的一半
        pup_a = el[2] * model_w / 2  # 长轴
        pup_b = el[3] * model_h / 2  # 短轴
        pup_angle = el[4]  # 角度（弧度）
        
        # 虹膜参数
        iri_cx_norm = el[5]
        iri_cy_norm = el[6]
        iri_cx = (iri_cx_norm + 1) / 2 * model_w
        iri_cy = (iri_cy_norm + 1) / 2 * model_h
        
        iri_a = el[7] * model_w / 2
        iri_b = el[8] * model_h / 2
        iri_angle = el[9]
        
        # 转换到原始图像坐标
        # 先处理shift（填充或裁剪）
        if shift > 0:
            # 有填充，需要减去填充
            pup_cy -= shift // 2
            iri_cy -= shift // 2
        elif shift < 0:
            # 有裁剪，需要加上裁剪
            pup_cy += (-shift) // 2
            iri_cy += (-shift) // 2
        
        # 再处理scale
        pup_cx /= scale
        pup_cy /= scale
        pup_a /= scale
        pup_b /= scale
        
        iri_cx /= scale
        iri_cy /= scale
        iri_a /= scale
        iri_b /= scale
        
        pupil_ellipse = np.array([pup_cx, pup_cy, pup_a, pup_b, pup_angle])
        iris_ellipse = np.array([iri_cx, iri_cy, iri_a, iri_b, iri_angle])
        
        return pupil_ellipse, iris_ellipse

    def _fit_ellipses_from_segmap(
        self,
        seg_map: np.ndarray,
        fallback_pupil: np.ndarray,
        fallback_iris: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """根据分割掩码拟合瞳孔/虹膜椭圆，失败时回退到回归结果。"""
        pupil_el = self._fit_single_ellipse(seg_map == 2, fallback_pupil)
        iris_el = self._fit_single_ellipse(seg_map == 1, fallback_iris)
        return pupil_el, iris_el

    def _fit_single_ellipse(self, mask: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        """对单个类别掩码拟合椭圆，返回 [cx, cy, a, b, angle(rad)]。"""
        bin_mask = (mask.astype(np.uint8) * 255)

        contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return fallback

        largest = max(contours, key=cv2.contourArea)
        if len(largest) < 5:
            return fallback

        try:
            (cx, cy), (major_len, minor_len), angle_deg = cv2.fitEllipse(largest)
            axis_a = max(float(major_len) / 2.0, 1.0)
            axis_b = max(float(minor_len) / 2.0, 1.0)
            angle_rad = np.deg2rad(angle_deg)
            return np.array([float(cx), float(cy), axis_a, axis_b, angle_rad], dtype=np.float32)
        except Exception:
            return fallback
    
    def _empty_result(self, shape):
        return SegmentationResult(np.zeros(shape, np.uint8), EllipseParams(-1,-1,-1,-1,0), EllipseParams(-1,-1,-1,-1,0), 0.0)
    
    def _preprocess(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
        h, w = gray.shape
        th, tw = self.input_size
        
        scale = tw / w
        gray = cv2.resize(gray, (tw, int(h * scale)))
        nh = gray.shape[0]
        
        if th > nh:
            pad = th - nh
            gray = np.pad(gray, ((pad//2, pad - pad//2), (0, 0)), 'constant')
            shift = pad
        elif th < nh:
            crop = nh - th
            gray = gray[crop//2:crop//2 + th, :]
            shift = -crop
        else:
            shift = 0
        
        if gray.shape != (th, tw):
            gray = cv2.resize(gray, (tw, th))
        
        gray = gray.astype(np.float32)
        std = gray.std() if gray.std() > 1e-6 else 1.0
        gray = (gray - gray.mean()) / std
        
        return torch.from_numpy(gray).unsqueeze(0).unsqueeze(0).float(), (scale, shift)
    
    def _rescale_segmap(self, seg_map, scale_shift, orig_shape):
        scale, shift = scale_shift
        oh, ow = orig_shape
        
        if shift > 0:
            s = shift // 2
            seg_map = seg_map[s:seg_map.shape[0]-(shift-s), :]
        elif shift < 0:
            s = (-shift) // 2
            seg_map = np.pad(seg_map, ((s, -shift-s), (0, 0)), 'constant')
        
        return cv2.resize(seg_map, (ow, oh), interpolation=cv2.INTER_NEAREST) if seg_map.size > 0 else np.zeros((oh, ow), np.uint8)
    
    def _compute_confidence(self, seg_map):
        if seg_map.size == 0:
            return 0.0
        total = seg_map.size
        pupil = np.sum(seg_map == 2) / total
        iris = np.sum(seg_map == 1) / total
        if 0.001 < pupil < 0.5 and 0.01 < iris < 0.8:
            return 0.8 + 0.2 * min(pupil / 0.1, 1.0)
        elif pupil > 0.001 or iris > 0.01:
            return 0.5
        return 0.2


def visualize_result(image: np.ndarray, result: SegmentationResult, show_segmap: bool = True) -> np.ndarray:
    """可视化结果"""
    output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if len(image.shape) == 2 else image.copy()
    seg_map = cv2.resize(result.seg_map, (output.shape[1], output.shape[0]), cv2.INTER_NEAREST) if result.seg_map.shape[:2] != output.shape[:2] else result.seg_map
    
    if show_segmap and seg_map.size > 0:
        overlay = output.astype(np.float32)
        overlay[seg_map == 1] = overlay[seg_map == 1] * 0.5 + np.array([0, 100, 0]) * 0.5
        overlay[seg_map == 2] = overlay[seg_map == 2] * 0.5 + np.array([0, 100, 100]) * 0.5
        output = overlay.astype(np.uint8)
    
    h, w = output.shape[:2]
    
    # 绘制虹膜椭圆 - 蓝色
    if result.iris_ellipse.is_valid():
        e = result.iris_ellipse
        cx, cy = int(e.center_x), int(e.center_y)
        a, b = int(max(e.axis_a, 1)), int(max(e.axis_b, 1))
        angle_deg = np.rad2deg(e.angle)
        if 0 <= cx < w and 0 <= cy < h and a > 0 and b > 0:
            cv2.ellipse(output, (cx, cy), (a, b), angle_deg, 0, 360, (255, 0, 0), 2)
    
    # 绘制瞳孔椭圆 - 红色
    if result.pupil_ellipse.is_valid():
        e = result.pupil_ellipse
        cx, cy = int(e.center_x), int(e.center_y)
        a, b = int(max(e.axis_a, 1)), int(max(e.axis_b, 1))
        angle_deg = np.rad2deg(e.angle)
        if 0 <= cx < w and 0 <= cy < h and a > 0 and b > 0:
            cv2.ellipse(output, (cx, cy), (a, b), angle_deg, 0, 360, (0, 0, 255), 2)
            cv2.circle(output, (cx, cy), 3, (0, 0, 255), -1)
    
    return output
