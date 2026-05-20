#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DualEyeTracker - 双眼追踪系统主程序
支持双眼检测和低质量视频增强
支持图像、视频和摄像头输入
"""

import os
import sys
import cv2
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import Optional, Tuple, List
import traceback

from config import Config, default_config
from eye_detector import DualEyeDetector, SingleEyeDetector, EyeRegion
from image_enhancer import ImageEnhancer
from ellipse_segmentor import EllipseSegmentor, SegmentationResult, visualize_result, EllipseParams
from utils import (
    DataRecorder, VideoWriter, EyeTrackingData,
    create_dashboard, create_side_by_side_view,
    FrameRateCounter, smooth_ellipse_params, OneEuroFilter
)

# 支持的图像格式
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}


def read_image_compat(image_path: str) -> Optional[np.ndarray]:
    """读取图像（兼容 Windows 中文路径）。"""
    try:
        data = np.fromfile(image_path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def write_image_compat(image_path: str, image: np.ndarray) -> bool:
    """写入图像（兼容 Windows 中文路径）。"""
    try:
        if image is None or image.size == 0:
            return False

        ext = Path(image_path).suffix.lower()
        if not ext:
            ext = '.jpg'
            image_path = f"{image_path}{ext}"

        ok, encoded = cv2.imencode(ext, image)
        if not ok:
            return False

        encoded.tofile(image_path)
        return True
    except Exception:
        return False


class DualEyeTracker:
    """双眼追踪器主类"""
    
    def __init__(self, config: Config = default_config, weights_path: Optional[str] = None):
        self.config = config
        
        # 初始化各模块
        print("初始化双眼检测器...")
        self.eye_detector = DualEyeDetector(config)
        
        print("初始化图像增强器...")
        self.enhancer = ImageEnhancer(config)
        
        print("初始化椭圆分割器...")
        self.segmentor = EllipseSegmentor(config, weights_path)
        
        # 状态变量
        self.prev_left_pupil = None
        self.prev_right_pupil = None
        self.prev_left_iris = None
        self.prev_right_iris = None
        
        # 1€滤波器（用于减少抖动同时保持响应速度）
        # min_cutoff: 越小越平滑，beta: 越大对速度越敏感
        self.left_pupil_filter = OneEuroFilter(min_cutoff=3.0, beta=0.02)
        self.left_iris_filter = OneEuroFilter(min_cutoff=3.0, beta=0.02)
        self.right_pupil_filter = OneEuroFilter(min_cutoff=3.0, beta=0.02)
        self.right_iris_filter = OneEuroFilter(min_cutoff=3.0, beta=0.02)
        
        # 调试模式
        self.debug = False
        
        print("初始化完成!")
    
    def process_frame(
        self,
        frame: np.ndarray,
        eye_mode: str = 'dual',
        overlay_mode: bool = True
    ) -> Tuple[np.ndarray, Optional[SegmentationResult], Optional[SegmentationResult]]:
        """
        处理单帧图像
        
        Args:
            frame: 输入帧（BGR格式）
            eye_mode: 眼睛检测模式
                - 'dual': 双眼检测（默认）
                - 'left': 只检测左眼
                - 'right': 只检测右眼
                - 'single': 单眼模式（整个图像作为眼睛区域，用于眼睛近景输入）
            overlay_mode: 是否使用叠加模式（将分割结果直接叠加到原图上）
            
        Returns:
            (output_frame, left_result, right_result)
        """
        output_frame, left_result, right_result, _, _ = self._process_frame_internal(
            frame=frame,
            eye_mode=eye_mode,
            overlay_mode=overlay_mode,
            return_eye_regions=False
        )

        return output_frame, left_result, right_result

    def _process_frame_internal(
        self,
        frame: np.ndarray,
        eye_mode: str = 'dual',
        overlay_mode: bool = True,
        return_eye_regions: bool = False
    ) -> Tuple[
        np.ndarray,
        Optional[SegmentationResult],
        Optional[SegmentationResult],
        Optional[EyeRegion],
        Optional[EyeRegion]
    ]:
        """内部帧处理函数，可选返回眼睛区域用于裁取保存。"""
        left_result = None
        right_result = None
        left_eye = None
        right_eye = None
        
        if frame is None or frame.size == 0:
            empty_frame = frame if frame is not None else np.zeros((480, 640, 3), dtype=np.uint8)
            return empty_frame, None, None, None, None
        
        if eye_mode == 'single':
            # 单眼模式 - 整个图像作为眼睛区域（用于眼睛近景输入）
            single_detector = SingleEyeDetector(self.config)
            left_eye = single_detector.detect(frame)
            left_result = self._process_single_eye(left_eye)
            
            # 可视化结果
            if left_result is not None:
                output_frame = visualize_result(frame, left_result)
            else:
                output_frame = frame.copy()
        else:
            # 使用人脸检测来定位眼睛
            try:
                left_eye, right_eye = self.eye_detector.detect(frame)
            except Exception as e:
                if self.debug:
                    print(f"眼睛检测失败: {e}")
                left_eye, right_eye = None, None
            
            # 根据模式处理眼睛
            if eye_mode == 'left':
                # 只处理左眼
                if left_eye is not None:
                    left_result = self._process_single_eye(left_eye)
                right_eye = None  # 不显示右眼
            elif eye_mode == 'right':
                # 只处理右眼
                if right_eye is not None:
                    right_result = self._process_single_eye(right_eye)
                left_eye = None  # 不显示左眼
            else:
                # 双眼模式
                if left_eye is not None:
                    left_result = self._process_single_eye(left_eye)
                if right_eye is not None:
                    right_result = self._process_single_eye(right_eye)
            
            # 创建输出帧
            output_frame = self._create_output_frame(
                frame, left_eye, right_eye, left_result, right_result, overlay_mode
            )

        if not return_eye_regions:
            return output_frame, left_result, right_result, None, None

        return output_frame, left_result, right_result, left_eye, right_eye

    def _extract_iris_crop(
        self,
        eye_region: Optional[EyeRegion],
        result: Optional[SegmentationResult]
    ) -> Optional[np.ndarray]:
        """从眼睛区域中裁取虹膜区域（掩码裁取）。"""
        if eye_region is None or result is None or eye_region.image is None:
            return None

        eye_image = eye_region.image
        if eye_image.size == 0:
            return None

        h, w = eye_image.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        seg_map = result.seg_map
        if seg_map is not None and seg_map.size > 0:
            if seg_map.shape[:2] != (h, w):
                seg_map = cv2.resize(seg_map, (w, h), interpolation=cv2.INTER_NEAREST)
            iris_pixels = (seg_map == 1).astype(np.uint8) * 255
            if np.any(iris_pixels):
                mask = np.maximum(mask, iris_pixels)

        # 使用椭圆作为兜底，避免分割掩码为空时无法裁取。
        if result.iris_ellipse.is_valid():
            e = result.iris_ellipse
            cx = int(np.clip(e.center_x, 0, w - 1))
            cy = int(np.clip(e.center_y, 0, h - 1))
            ax = int(max(1, min(e.axis_a, w // 2)))
            ay = int(max(1, min(e.axis_b, h // 2)))
            angle_deg = float(np.rad2deg(e.angle))
            cv2.ellipse(mask, (cx, cy), (ax, ay), angle_deg, 0, 360, 255, -1)

        if not np.any(mask):
            return None

        ys, xs = np.where(mask > 0)
        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())

        # 加一点边缘留白，避免裁得过紧。
        pad_x = max(2, int(0.05 * (x_max - x_min + 1)))
        pad_y = max(2, int(0.05 * (y_max - y_min + 1)))
        x_min = max(0, x_min - pad_x)
        y_min = max(0, y_min - pad_y)
        x_max = min(w - 1, x_max + pad_x)
        y_max = min(h - 1, y_max + pad_y)

        masked_eye = cv2.bitwise_and(eye_image, eye_image, mask=mask)
        crop = masked_eye[y_min:y_max + 1, x_min:x_max + 1]
        return crop if crop.size > 0 else None

    def _save_iris_crops(
        self,
        output_dir: str,
        input_name: str,
        left_eye: Optional[EyeRegion],
        right_eye: Optional[EyeRegion],
        left_result: Optional[SegmentationResult],
        right_result: Optional[SegmentationResult],
        eye_mode: str = 'dual'
    ):
        """保存左右眼/单眼虹膜裁取图到独立目录。"""
        iris_dir = os.path.join(output_dir, 'iris_crops')
        os.makedirs(iris_dir, exist_ok=True)

        if eye_mode == 'single':
            single_crop = self._extract_iris_crop(left_eye, left_result)
            if single_crop is not None:
                save_path = os.path.join(iris_dir, f'{input_name}_iris_crop.jpg')
                if write_image_compat(save_path, single_crop):
                    print(f"虹膜裁取图已保存: {save_path}")
            return

        left_crop = self._extract_iris_crop(left_eye, left_result)
        if left_crop is not None:
            left_path = os.path.join(iris_dir, f'{input_name}_left_iris_crop.jpg')
            if write_image_compat(left_path, left_crop):
                print(f"左眼虹膜裁取图已保存: {left_path}")

        right_crop = self._extract_iris_crop(right_eye, right_result)
        if right_crop is not None:
            right_path = os.path.join(iris_dir, f'{input_name}_right_iris_crop.jpg')
            if write_image_compat(right_path, right_crop):
                print(f"右眼虹膜裁取图已保存: {right_path}")
    
    def _process_single_eye(self, eye_region: EyeRegion) -> Optional[SegmentationResult]:
        """处理单个眼睛区域"""
        try:
            # 检查输入
            if eye_region is None or eye_region.image is None:
                return None
            
            if eye_region.image.size == 0:
                if self.debug:
                    print("眼睛图像为空")
                return None
            
            # 图像增强
            try:
                enhanced = self.enhancer.enhance(eye_region.image)
            except Exception as e:
                if self.debug:
                    print(f"图像增强失败: {e}")
                enhanced = eye_region.image
            
            # 分割
            try:
                result = self.segmentor.segment(enhanced)
            except Exception as e:
                if self.debug:
                    print(f"分割失败: {e}")
                    traceback.print_exc()
                return self._create_empty_result(eye_region.image.shape[:2])
            
            # 平滑处理
            try:
                result = self._apply_smoothing(result, eye_region.eye_side)
            except Exception as e:
                if self.debug:
                    print(f"平滑处理失败: {e}")
            
            return result
            
        except Exception as e:
            if self.debug:
                print(f"处理眼睛区域失败: {e}")
                traceback.print_exc()
            return None
    
    def _create_empty_result(self, shape: Tuple[int, int]) -> SegmentationResult:
        """创建空结果"""
        return SegmentationResult(
            seg_map=np.zeros(shape, dtype=np.uint8),
            pupil_ellipse=EllipseParams(-1, -1, -1, -1, 0),
            iris_ellipse=EllipseParams(-1, -1, -1, -1, 0),
            confidence=0.0
        )
    
    def _apply_smoothing(self, result: SegmentationResult, eye_side: str) -> SegmentationResult:
        """
        应用平滑处理 - 使用1€滤波器减少抖动同时保持响应速度
        """
        # 获取当前椭圆参数
        pupil_params = result.pupil_ellipse.to_array()
        iris_params = result.iris_ellipse.to_array()
        
        # 检查参数是否有效
        pupil_valid = not np.any(pupil_params[:4] == -1)
        iris_valid = not np.any(iris_params[:4] == -1)
        
        if eye_side == 'left':
            # 使用1€滤波器平滑
            if pupil_valid:
                smoothed_pupil = self.left_pupil_filter.filter(pupil_params)
                result.pupil_ellipse = EllipseParams.from_array(smoothed_pupil)
            
            if iris_valid:
                smoothed_iris = self.left_iris_filter.filter(iris_params)
                result.iris_ellipse = EllipseParams.from_array(smoothed_iris)
            
        elif eye_side == 'right':
            if pupil_valid:
                smoothed_pupil = self.right_pupil_filter.filter(pupil_params)
                result.pupil_ellipse = EllipseParams.from_array(smoothed_pupil)
            
            if iris_valid:
                smoothed_iris = self.right_iris_filter.filter(iris_params)
                result.iris_ellipse = EllipseParams.from_array(smoothed_iris)
        
        return result
    
    def _create_output_frame(
        self,
        frame: np.ndarray,
        left_eye: Optional[EyeRegion],
        right_eye: Optional[EyeRegion],
        left_result: Optional[SegmentationResult],
        right_result: Optional[SegmentationResult],
        overlay_mode: bool = True
    ) -> np.ndarray:
        """
        创建输出帧
        
        Args:
            frame: 原始帧
            left_eye: 左眼区域
            right_eye: 右眼区域
            left_result: 左眼分割结果
            right_result: 右眼分割结果
            overlay_mode: 是否使用叠加模式（将分割结果直接叠加到原图上）
        """
        output = frame.copy()
        
        if overlay_mode:
            # 叠加模式：将分割结果直接叠加到原图的眼睛位置
            output = self._overlay_segmentation_on_frame(
                output, left_eye, right_eye, left_result, right_result
            )
            
            # 添加信息文本
            info_y = 30
            if left_result and left_result.confidence > 0:
                cv2.putText(output, f"Left: conf={left_result.confidence:.2f}",
                           (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                info_y += 25
            if right_result and right_result.confidence > 0:
                cv2.putText(output, f"Right: conf={right_result.confidence:.2f}",
                           (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            
            return output
        else:
            # 仪表板模式：原有的显示方式
            # 在原图上绘制眼睛检测框
            try:
                output = self.eye_detector.draw_detections(output, left_eye, right_eye)
            except Exception as e:
                if self.debug:
                    print(f"绘制检测框失败: {e}")
            
            # 创建眼睛结果视图
            left_vis = None
            right_vis = None
            
            try:
                if left_eye is not None and left_result is not None:
                    left_vis = visualize_result(left_eye.image, left_result)
                elif left_eye is not None:
                    left_vis = left_eye.image.copy()
                    if len(left_vis.shape) == 2:
                        left_vis = cv2.cvtColor(left_vis, cv2.COLOR_GRAY2BGR)
            except Exception as e:
                if self.debug:
                    print(f"可视化左眼失败: {e}")
            
            try:
                if right_eye is not None and right_result is not None:
                    right_vis = visualize_result(right_eye.image, right_result)
                elif right_eye is not None:
                    right_vis = right_eye.image.copy()
                    if len(right_vis.shape) == 2:
                        right_vis = cv2.cvtColor(right_vis, cv2.COLOR_GRAY2BGR)
            except Exception as e:
                if self.debug:
                    print(f"可视化右眼失败: {e}")
            
            # 创建仪表板
            info_text = []
            if left_result:
                info_text.append(f"Left: conf={left_result.confidence:.2f}")
            if right_result:
                info_text.append(f"Right: conf={right_result.confidence:.2f}")
            
            try:
                dashboard = create_dashboard(output, left_vis, right_vis, info_text)
            except Exception as e:
                if self.debug:
                    print(f"创建仪表板失败: {e}")
                dashboard = output
            
            return dashboard
    
    def _overlay_segmentation_on_frame(
        self,
        frame: np.ndarray,
        left_eye: Optional[EyeRegion],
        right_eye: Optional[EyeRegion],
        left_result: Optional[SegmentationResult],
        right_result: Optional[SegmentationResult]
    ) -> np.ndarray:
        """
        将分割结果直接叠加到原图的眼睛位置
        
        Args:
            frame: 原始帧
            left_eye: 左眼区域
            right_eye: 右眼区域
            left_result: 左眼分割结果
            right_result: 右眼分割结果
            
        Returns:
            叠加后的图像
        """
        output = frame.copy()
        
        # 处理左眼
        if left_eye is not None and left_result is not None:
            try:
                output = self._overlay_single_eye(output, left_eye, left_result)
            except Exception as e:
                if self.debug:
                    print(f"叠加左眼分割结果失败: {e}")
        
        # 处理右眼
        if right_eye is not None and right_result is not None:
            try:
                output = self._overlay_single_eye(output, right_eye, right_result)
            except Exception as e:
                if self.debug:
                    print(f"叠加右眼分割结果失败: {e}")
        
        return output
    
    def _overlay_single_eye(
        self,
        frame: np.ndarray,
        eye_region: EyeRegion,
        result: SegmentationResult
    ) -> np.ndarray:
        """
        将单个眼睛的分割结果叠加到原图
        
        Args:
            frame: 原始帧
            eye_region: 眼睛区域
            result: 分割结果
            
        Returns:
            叠加后的图像
        """
        output = frame.copy()
        x, y, w, h = eye_region.bbox
        
        # 确保边界框在图像范围内
        frame_h, frame_w = frame.shape[:2]
        x = max(0, x)
        y = max(0, y)
        x_end = min(frame_w, x + w)
        y_end = min(frame_h, y + h)
        
        if x_end <= x or y_end <= y:
            return output
        
        # 获取眼睛区域的实际尺寸
        actual_w = x_end - x
        actual_h = y_end - y
        
        # 调整分割图到眼睛区域大小
        seg_map = result.seg_map
        if seg_map.shape[:2] != (actual_h, actual_w):
            seg_map = cv2.resize(seg_map, (actual_w, actual_h), interpolation=cv2.INTER_NEAREST)
        
        # 在原图的眼睛区域上叠加分割结果
        eye_roi = output[y:y_end, x:x_end].astype(np.float32)
        
        # 虹膜区域 - 绿色半透明
        iris_mask = (seg_map == 1)
        if np.any(iris_mask):
            eye_roi[iris_mask] = eye_roi[iris_mask] * 0.6 + np.array([0, 150, 0]) * 0.4
        
        # 瞳孔区域 - 黄色半透明
        pupil_mask = (seg_map == 2)
        if np.any(pupil_mask):
            eye_roi[pupil_mask] = eye_roi[pupil_mask] * 0.5 + np.array([0, 150, 150]) * 0.5
        
        output[y:y_end, x:x_end] = eye_roi.astype(np.uint8)
        
        # 绘制椭圆（转换到原图坐标）
        # 绘制虹膜椭圆 - 蓝色
        if result.iris_ellipse.is_valid():
            e = result.iris_ellipse
            # 将椭圆坐标从眼睛区域坐标转换到原图坐标
            cx = int(e.center_x * actual_w / eye_region.image.shape[1]) + x
            cy = int(e.center_y * actual_h / eye_region.image.shape[0]) + y
            ax = int(e.axis_a * actual_w / eye_region.image.shape[1])
            ay = int(e.axis_b * actual_h / eye_region.image.shape[0])
            angle_deg = np.rad2deg(e.angle)
            
            if 0 <= cx < frame_w and 0 <= cy < frame_h and ax > 0 and ay > 0:
                cv2.ellipse(output, (cx, cy), (ax, ay), angle_deg, 0, 360, (255, 0, 0), 2)
        
        # 绘制瞳孔椭圆 - 红色
        if result.pupil_ellipse.is_valid():
            e = result.pupil_ellipse
            cx = int(e.center_x * actual_w / eye_region.image.shape[1]) + x
            cy = int(e.center_y * actual_h / eye_region.image.shape[0]) + y
            ax = int(e.axis_a * actual_w / eye_region.image.shape[1])
            ay = int(e.axis_b * actual_h / eye_region.image.shape[0])
            angle_deg = np.rad2deg(e.angle)
            
            if 0 <= cx < frame_w and 0 <= cy < frame_h and ax > 0 and ay > 0:
                cv2.ellipse(output, (cx, cy), (ax, ay), angle_deg, 0, 360, (0, 0, 255), 2)
                cv2.circle(output, (cx, cy), 3, (0, 0, 255), -1)
        
        # 绘制眼睛边界框
        color = (0, 255, 0) if eye_region.eye_side == 'left' else (255, 0, 0)
        cv2.rectangle(output, (x, y), (x_end, y_end), color, 1)
        
        return output
    
    def process_image(
        self,
        input_path: str,
        output_dir: str,
        eye_mode: str = 'dual',
        overlay_mode: bool = True,
        save_data: bool = True
    ) -> Tuple[np.ndarray, Optional[SegmentationResult], Optional[SegmentationResult]]:
        """
        处理单张图像
        
        Args:
            input_path: 输入图像路径
            output_dir: 输出目录
            eye_mode: 眼睛检测模式 ('dual', 'left', 'right', 'single')
            overlay_mode: 是否使用叠加模式
            save_data: 是否保存数据
            
        Returns:
            (output_image, left_result, right_result)
        """
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 读取图像
        image = read_image_compat(input_path)
        if image is None:
            print(f"无法读取图像: {input_path}")
            return None, None, None
        
        print(f"图像信息: {image.shape[1]}x{image.shape[0]}")
        
        # 处理图像
        output_image, left_result, right_result, left_eye, right_eye = self._process_frame_internal(
            frame=image,
            eye_mode=eye_mode,
            overlay_mode=overlay_mode,
            return_eye_regions=True
        )
        
        # 保存输出图像
        input_name = Path(input_path).stem
        output_image_path = os.path.join(output_dir, f'{input_name}_output.jpg')
        if write_image_compat(output_image_path, output_image):
            print(f"输出图像已保存到: {output_image_path}")
        else:
            print(f"输出图像保存失败: {output_image_path}")

        # 保存虹膜裁取图到独立目录
        self._save_iris_crops(
            output_dir=output_dir,
            input_name=input_name,
            left_eye=left_eye,
            right_eye=right_eye,
            left_result=left_result,
            right_result=right_result,
            eye_mode=eye_mode
        )
        
        # 保存数据
        if save_data:
            data_recorder = DataRecorder(output_dir)
            tracking_data = EyeTrackingData(
                frame_id=0,
                timestamp=0.0,
                left_eye=self._result_to_dict(left_result) if left_result else None,
                right_eye=self._result_to_dict(right_result) if right_result else None
            )
            data_recorder.add_frame(tracking_data)
            data_recorder.save_json(f'{input_name}_tracking_data.json')
        
        print("图像处理完成!")
        return output_image, left_result, right_result
    
    def process_images_batch(
        self,
        input_paths: List[str],
        output_dir: str,
        eye_mode: str = 'dual',
        overlay_mode: bool = True,
        save_data: bool = True
    ):
        """
        批量处理多张图像
        
        Args:
            input_paths: 输入图像路径列表
            output_dir: 输出目录
            eye_mode: 眼睛检测模式 ('dual', 'left', 'right', 'single')
            overlay_mode: 是否使用叠加模式
            save_data: 是否保存数据
        """
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"开始批量处理 {len(input_paths)} 张图像...")
        
        all_tracking_data = []
        
        for i, input_path in enumerate(tqdm(input_paths, desc="处理图像")):
            try:
                image = read_image_compat(input_path)
                if image is None:
                    print(f"无法读取图像: {input_path}")
                    continue
                
                output_image, left_result, right_result, left_eye, right_eye = self._process_frame_internal(
                    frame=image,
                    eye_mode=eye_mode,
                    overlay_mode=overlay_mode,
                    return_eye_regions=True
                )
                
                # 保存输出图像
                input_name = Path(input_path).stem
                output_image_path = os.path.join(output_dir, f'{input_name}_output.jpg')
                if not write_image_compat(output_image_path, output_image):
                    print(f"输出图像保存失败: {output_image_path}")

                self._save_iris_crops(
                    output_dir=output_dir,
                    input_name=input_name,
                    left_eye=left_eye,
                    right_eye=right_eye,
                    left_result=left_result,
                    right_result=right_result,
                    eye_mode=eye_mode
                )
                
                # 记录数据
                if save_data:
                    tracking_data = EyeTrackingData(
                        frame_id=i,
                        timestamp=float(i),
                        left_eye=self._result_to_dict(left_result) if left_result else None,
                        right_eye=self._result_to_dict(right_result) if right_result else None
                    )
                    all_tracking_data.append(tracking_data)
                    
            except Exception as e:
                print(f"处理图像 {input_path} 失败: {e}")
        
        # 保存所有数据
        if save_data and all_tracking_data:
            data_recorder = DataRecorder(output_dir)
            for data in all_tracking_data:
                data_recorder.add_frame(data)
            data_recorder.save_json('batch_tracking_data.json')
            data_recorder.save_numpy('batch_tracking_data.npy')
        
        print(f"批量处理完成! 共处理 {len(input_paths)} 张图像")
    
    def process_video(
        self,
        input_path: str,
        output_dir: str,
        eye_mode: str = 'dual',
        overlay_mode: bool = True,
        show_preview: bool = False,
        save_video: bool = True,
        save_data: bool = True
    ):
        """
        处理视频文件
        
        Args:
            input_path: 输入视频路径
            output_dir: 输出目录
            eye_mode: 眼睛检测模式 ('dual', 'left', 'right', 'single')
            overlay_mode: 是否使用叠加模式
            show_preview: 是否显示预览
            save_video: 是否保存视频
            save_data: 是否保存数据
        """
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 打开视频
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print(f"无法打开视频: {input_path}")
            return
        
        # 获取视频信息
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"视频信息: {width}x{height}, {fps}fps, {total_frames}帧")
        
        # 初始化输出
        video_writer = None
        if save_video:
            output_video_path = os.path.join(output_dir, 'output.mp4')
            video_writer = VideoWriter(output_video_path, int(fps))
        
        data_recorder = None
        if save_data:
            data_recorder = DataRecorder(output_dir)
        
        fps_counter = FrameRateCounter()
        
        # 处理每一帧
        pbar = tqdm(total=total_frames, desc="处理视频")
        frame_id = 0
        error_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            try:
                # 处理帧
                output_frame, left_result, right_result = self.process_frame(frame, eye_mode, overlay_mode)
                
                # 记录数据
                if data_recorder:
                    tracking_data = EyeTrackingData(
                        frame_id=frame_id,
                        timestamp=frame_id / fps,
                        left_eye=self._result_to_dict(left_result) if left_result else None,
                        right_eye=self._result_to_dict(right_result) if right_result else None
                    )
                    data_recorder.add_frame(tracking_data)
                
                # 保存视频帧
                if video_writer:
                    video_writer.write(output_frame)
                
                # 显示预览
                if show_preview:
                    current_fps = fps_counter.tick()
                    cv2.putText(output_frame, f"FPS: {current_fps:.1f}", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.imshow('DualEyeTracker', output_frame)
                    
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
            
            except Exception as e:
                error_count += 1
                if error_count <= 5:
                    print(f"处理帧 {frame_id} 失败: {e}")
                elif error_count == 6:
                    print("后续错误将不再显示...")
            
            frame_id += 1
            pbar.update(1)
        
        pbar.close()
        cap.release()
        
        if video_writer:
            video_writer.release()
        
        if data_recorder:
            data_recorder.save_json()
            data_recorder.save_numpy()
        
        if show_preview:
            cv2.destroyAllWindows()
        
        print(f"处理完成! 共处理 {frame_id} 帧, 错误 {error_count} 帧")
    
    def process_camera(
        self,
        camera_id: int = 0,
        output_dir: Optional[str] = None,
        eye_mode: str = 'dual',
        overlay_mode: bool = True,
        save_video: bool = False,
        save_data: bool = False
    ):
        """
        处理摄像头实时流
        
        Args:
            camera_id: 摄像头ID
            output_dir: 输出目录（可选）
            eye_mode: 眼睛检测模式 ('dual', 'left', 'right', 'single')
            overlay_mode: 是否使用叠加模式
            save_video: 是否保存视频
            save_data: 是否保存数据
        """
        cap = self._open_camera(camera_id)
        if cap is None:
            return
        
        # 设置摄像头参数
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        # 初始化输出
        video_writer = None
        data_recorder = None
        
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            if save_video:
                output_video_path = os.path.join(output_dir, 'camera_output.mp4')
                video_writer = VideoWriter(output_video_path, 30)
            if save_data:
                data_recorder = DataRecorder(output_dir)
        
        fps_counter = FrameRateCounter()
        frame_id = 0
        
        print("按 'q' 退出, 按 'd' 切换调试模式, 按 'o' 切换叠加模式, 按 'e' 切换眼睛模式...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            try:
                # 处理帧
                output_frame, left_result, right_result = self.process_frame(frame, eye_mode, overlay_mode)
                
                # 记录数据
                if data_recorder:
                    tracking_data = EyeTrackingData(
                        frame_id=frame_id,
                        timestamp=frame_id / 30.0,
                        left_eye=self._result_to_dict(left_result) if left_result else None,
                        right_eye=self._result_to_dict(right_result) if right_result else None
                    )
                    data_recorder.add_frame(tracking_data)
                
                # 保存视频帧
                if video_writer:
                    video_writer.write(output_frame)
                
                # 显示
                current_fps = fps_counter.tick()
                cv2.putText(output_frame, f"FPS: {current_fps:.1f}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                if self.debug:
                    cv2.putText(output_frame, "DEBUG ON", (10, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                cv2.imshow('DualEyeTracker - Camera', output_frame)
                
            except Exception as e:
                print(f"处理帧失败: {e}")
                cv2.imshow('DualEyeTracker - Camera', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('d'):
                self.debug = not self.debug
                print(f"调试模式: {'开启' if self.debug else '关闭'}")
            elif key == ord('o'):
                overlay_mode = not overlay_mode
                print(f"叠加模式: {'开启' if overlay_mode else '关闭（仪表板模式）'}")
            elif key == ord('e'):
                # 切换眼睛检测模式: dual -> left -> right -> dual
                eye_modes = ['dual', 'left', 'right']
                current_idx = eye_modes.index(eye_mode) if eye_mode in eye_modes else 0
                eye_mode = eye_modes[(current_idx + 1) % len(eye_modes)]
                mode_names = {'dual': '双眼', 'left': '仅左眼', 'right': '仅右眼'}
                print(f"眼睛检测模式: {mode_names[eye_mode]}")
            
            frame_id += 1
        
        cap.release()
        
        if video_writer:
            video_writer.release()
        
        if data_recorder:
            data_recorder.save_json()
            data_recorder.save_numpy()
        
        cv2.destroyAllWindows()
        print("摄像头处理结束!")
    
    def _result_to_dict(self, result: SegmentationResult) -> dict:
        """将分割结果转换为字典"""
        try:
            return {
                'pupil': {
                    'center_x': float(result.pupil_ellipse.center_x),
                    'center_y': float(result.pupil_ellipse.center_y),
                    'axis_a': float(result.pupil_ellipse.axis_a),
                    'axis_b': float(result.pupil_ellipse.axis_b),
                    'angle': float(result.pupil_ellipse.angle)
                },
                'iris': {
                    'center_x': float(result.iris_ellipse.center_x),
                    'center_y': float(result.iris_ellipse.center_y),
                    'axis_a': float(result.iris_ellipse.axis_a),
                    'axis_b': float(result.iris_ellipse.axis_b),
                    'angle': float(result.iris_ellipse.angle)
                },
                'confidence': float(result.confidence)
            }
        except Exception as e:
            return {
                'pupil': {'center_x': -1, 'center_y': -1, 'axis_a': -1, 'axis_b': -1, 'angle': 0},
                'iris': {'center_x': -1, 'center_y': -1, 'axis_a': -1, 'axis_b': -1, 'angle': 0},
                'confidence': 0.0
            }
    
    def _open_camera(self, camera_id: int):
        """
        打开摄像头，尝试多种后端
        
        Args:
            camera_id: 摄像头ID
            
        Returns:
            cv2.VideoCapture对象或None
        """
        # Windows上的后端优先级
        backends = [
            (cv2.CAP_DSHOW, "DirectShow"),      # Windows DirectShow
            (cv2.CAP_MSMF, "Media Foundation"),  # Windows Media Foundation
            (cv2.CAP_ANY, "默认"),               # 默认后端
        ]
        
        print(f"尝试打开摄像头 {camera_id}...")
        
        for backend, name in backends:
            try:
                print(f"  尝试 {name} 后端...")
                cap = cv2.VideoCapture(camera_id, backend)
                
                if cap.isOpened():
                    # 尝试读取一帧来确认摄像头工作正常
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        print(f"  成功使用 {name} 后端打开摄像头 {camera_id}")
                        # 获取摄像头信息
                        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        print(f"  摄像头分辨率: {width}x{height}, FPS: {fps}")
                        return cap
                    else:
                        cap.release()
                else:
                    cap.release()
            except Exception as e:
                print(f"  {name} 后端失败: {e}")
                continue
        
        # 如果所有后端都失败，列出可用的摄像头
        print(f"\n无法打开摄像头 {camera_id}")
        print("正在检测可用摄像头...")
        self._list_available_cameras()
        
        return None
    
    def _list_available_cameras(self, max_cameras: int = 10):
        """列出可用的摄像头"""
        available = []
        for i in range(max_cameras):
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    available.append(i)
                cap.release()
        
        if available:
            print(f"可用摄像头ID: {available}")
        else:
            print("未检测到可用摄像头")
    
    def close(self):
        """释放资源"""
        try:
            self.eye_detector.close()
        except:
            pass


def is_image_file(path: str) -> bool:
    """检查文件是否为图像文件"""
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def get_image_files_from_dir(dir_path: str) -> List[str]:
    """从目录获取所有图像文件"""
    image_files = []
    for ext in IMAGE_EXTENSIONS:
        image_files.extend(Path(dir_path).glob(f'*{ext}'))
        image_files.extend(Path(dir_path).glob(f'*{ext.upper()}'))
    return sorted([str(f) for f in image_files])


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='DualEyeTracker - 双眼追踪系统（支持图像、视频和摄像头）')
    
    # 输入源
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--input', '-i', type=str, help='输入文件路径（图像或视频）或图像目录')
    input_group.add_argument('--camera', '-c', type=int, help='摄像头ID')
    
    # 输出
    parser.add_argument('--output', '-o', type=str, default='./output', help='输出目录')
    
    # 模型
    parser.add_argument('--weights', '-w', type=str, default=None, help='模型权重路径')
    
    # 眼睛检测模式选项
    eye_mode_group = parser.add_mutually_exclusive_group()
    eye_mode_group.add_argument('--dual-eye', action='store_true', default=True,
                               help='双眼检测模式（默认）')
    eye_mode_group.add_argument('--left-eye', action='store_true',
                               help='仅检测左眼')
    eye_mode_group.add_argument('--right-eye', action='store_true',
                               help='仅检测右眼')
    eye_mode_group.add_argument('--single-eye', action='store_true',
                               help='单眼模式（输入已是眼睛近景，整个图像作为眼睛区域）')
    
    # 处理选项
    parser.add_argument('--enhance-mode', type=str, default='clahe',
                       choices=['clahe', 'adaptive', 'gamma', 'combined', 'ir_optimized'],
                       help='图像增强模式')
    parser.add_argument('--debug', action='store_true', help='启用调试模式')
    parser.add_argument('--smooth', action='store_true', help='启用椭圆平滑（默认禁用以提高响应速度）')
    parser.add_argument('--smooth-alpha', type=float, default=0.8, help='平滑系数 (0-1)，越大响应越快')
    
    # 显示模式选项
    parser.add_argument('--overlay', action='store_true', default=True,
                       help='使用叠加模式（将分割结果直接叠加到原图上，默认开启）')
    parser.add_argument('--dashboard', action='store_true',
                       help='使用仪表板模式（分割结果显示在原图下方）')
    
    # 输出选项
    parser.add_argument('--show-preview', action='store_true', help='显示实时预览')
    parser.add_argument('--save-video', action='store_true', help='保存输出视频')
    parser.add_argument('--save-data', action='store_true', help='保存追踪数据')
    parser.add_argument('--no-save-video', action='store_true', help='不保存输出视频')
    parser.add_argument('--no-save-data', action='store_true', help='不保存追踪数据')
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # 创建配置
    config = Config()
    config.enhance_mode = args.enhance_mode
    config.output_dir = args.output
    config.smooth_enabled = args.smooth
    config.smooth_alpha = args.smooth_alpha
    
    # 确定是否保存
    save_video = args.save_video or (not args.no_save_video)
    save_data = args.save_data or (not args.no_save_data)
    
    # 确定显示模式（叠加模式 vs 仪表板模式）
    overlay_mode = not args.dashboard  # 默认使用叠加模式
    
    # 确定眼睛检测模式
    if args.single_eye:
        eye_mode = 'single'
    elif args.left_eye:
        eye_mode = 'left'
    elif args.right_eye:
        eye_mode = 'right'
    else:
        eye_mode = 'dual'
    
    mode_names = {'dual': '双眼', 'left': '仅左眼', 'right': '仅右眼', 'single': '单眼近景'}
    print(f"眼睛检测模式: {mode_names[eye_mode]}")
    
    # 创建追踪器
    tracker = DualEyeTracker(config, args.weights)
    tracker.debug = args.debug
    
    try:
        if args.input:
            input_path = Path(args.input)
            
            # 检查输入类型
            if input_path.is_dir():
                # 输入是目录，批量处理图像
                image_files = get_image_files_from_dir(args.input)
                if not image_files:
                    print(f"目录中没有找到图像文件: {args.input}")
                    return
                print(f"找到 {len(image_files)} 张图像")
                tracker.process_images_batch(
                    input_paths=image_files,
                    output_dir=args.output,
                    eye_mode=eye_mode,
                    overlay_mode=overlay_mode,
                    save_data=save_data
                )
            elif is_image_file(args.input):
                # 输入是单张图像
                print(f"处理图像: {args.input}")
                output_image, left_result, right_result = tracker.process_image(
                    input_path=args.input,
                    output_dir=args.output,
                    eye_mode=eye_mode,
                    overlay_mode=overlay_mode,
                    save_data=save_data
                )
                
                # 如果需要预览，显示结果
                if args.show_preview and output_image is not None:
                    cv2.imshow('DualEyeTracker - Image Result', output_image)
                    print("按任意键关闭预览...")
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
            else:
                # 输入是视频文件
                print(f"处理视频: {args.input}")
                tracker.process_video(
                    input_path=args.input,
                    output_dir=args.output,
                    eye_mode=eye_mode,
                    overlay_mode=overlay_mode,
                    show_preview=args.show_preview,
                    save_video=save_video,
                    save_data=save_data
                )
        else:
            # 处理摄像头
            tracker.process_camera(
                camera_id=args.camera,
                output_dir=args.output if (save_video or save_data) else None,
                eye_mode=eye_mode,
                overlay_mode=overlay_mode,
                save_video=save_video,
                save_data=save_data
            )
    finally:
        tracker.close()


if __name__ == '__main__':
    main()