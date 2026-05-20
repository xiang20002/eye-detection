#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用MediaPipe进行双眼检测模块
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Tuple, Optional, List, Dict
from dataclasses import dataclass

from config import (
    Config, default_config, 
    LEFT_EYE_INDICES, RIGHT_EYE_INDICES,
    LEFT_IRIS_INDICES, RIGHT_IRIS_INDICES
)


@dataclass
class EyeRegion:
    """眼睛区域数据类"""
    image: np.ndarray  # 裁剪的眼睛图像
    bbox: Tuple[int, int, int, int]  # (x, y, w, h) 原图中的位置
    landmarks: np.ndarray  # 眼睛关键点坐标
    iris_landmarks: Optional[np.ndarray] = None  # 虹膜关键点
    eye_side: str = 'left'  # 'left' or 'right'


class DualEyeDetector:
    """双眼检测器 - 使用MediaPipe FaceMesh"""
    
    def __init__(self, config: Config = default_config):
        self.config = config
        
        # 初始化MediaPipe FaceMesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=config.max_num_faces,
            refine_landmarks=True,  # 启用虹膜追踪
            min_detection_confidence=config.min_detection_confidence,
            min_tracking_confidence=config.min_tracking_confidence
        )
        
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
    
    def detect(self, frame: np.ndarray) -> Tuple[Optional[EyeRegion], Optional[EyeRegion]]:
        """
        检测双眼区域
        
        Args:
            frame: BGR格式的输入图像
            
        Returns:
            (left_eye, right_eye): 左右眼区域，检测失败返回None
        """
        # 转换为RGB格式
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        
        # 检测人脸关键点
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return None, None
        
        # 获取第一个人脸的关键点
        face_landmarks = results.multi_face_landmarks[0]
        
        # 提取左眼和右眼区域
        left_eye = self._extract_eye_region(
            frame, face_landmarks, w, h,
            LEFT_EYE_INDICES, LEFT_IRIS_INDICES, 'left'
        )
        
        right_eye = self._extract_eye_region(
            frame, face_landmarks, w, h,
            RIGHT_EYE_INDICES, RIGHT_IRIS_INDICES, 'right'
        )
        
        return left_eye, right_eye
    
    def _extract_eye_region(
        self, 
        frame: np.ndarray,
        face_landmarks,
        img_w: int,
        img_h: int,
        eye_indices: List[int],
        iris_indices: List[int],
        eye_side: str
    ) -> Optional[EyeRegion]:
        """提取单个眼睛区域"""
        try:
            # 获取眼睛关键点坐标
            eye_points = []
            for idx in eye_indices:
                lm = face_landmarks.landmark[idx]
                x = int(lm.x * img_w)
                y = int(lm.y * img_h)
                eye_points.append([x, y])
            eye_points = np.array(eye_points)
            
            # 获取虹膜关键点
            iris_points = []
            for idx in iris_indices:
                lm = face_landmarks.landmark[idx]
                x = int(lm.x * img_w)
                y = int(lm.y * img_h)
                iris_points.append([x, y])
            iris_points = np.array(iris_points)
            
            # 计算眼睛边界框
            x_min, y_min = eye_points.min(axis=0)
            x_max, y_max = eye_points.max(axis=0)
            
            # 添加padding
            eye_w = x_max - x_min
            eye_h = y_max - y_min
            padding_x = int(eye_w * self.config.eye_padding)
            padding_y = int(eye_h * self.config.eye_padding)
            
            x_min = max(0, x_min - padding_x)
            y_min = max(0, y_min - padding_y)
            x_max = min(img_w, x_max + padding_x)
            y_max = min(img_h, y_max + padding_y)
            
            # 裁剪眼睛区域
            eye_image = frame[y_min:y_max, x_min:x_max].copy()
            
            if eye_image.size == 0:
                return None
            
            # 调整关键点坐标到裁剪后的图像坐标系
            eye_points_local = eye_points - np.array([x_min, y_min])
            iris_points_local = iris_points - np.array([x_min, y_min])
            
            return EyeRegion(
                image=eye_image,
                bbox=(x_min, y_min, x_max - x_min, y_max - y_min),
                landmarks=eye_points_local,
                iris_landmarks=iris_points_local,
                eye_side=eye_side
            )
            
        except Exception as e:
            print(f"提取{eye_side}眼区域失败: {e}")
            return None
    
    def draw_detections(
        self, 
        frame: np.ndarray, 
        left_eye: Optional[EyeRegion], 
        right_eye: Optional[EyeRegion]
    ) -> np.ndarray:
        """在图像上绘制眼睛检测结果"""
        output = frame.copy()
        
        for eye in [left_eye, right_eye]:
            if eye is None:
                continue
            
            x, y, w, h = eye.bbox
            color = (0, 255, 0) if eye.eye_side == 'left' else (255, 0, 0)
            
            # 绘制边界框
            cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
            
            # 绘制眼睛标签
            label = f"{eye.eye_side.upper()} EYE"
            cv2.putText(output, label, (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return output
    
    def close(self):
        """释放资源"""
        self.face_mesh.close()


class SingleEyeDetector:
    """
    单眼检测器 - 用于已经是眼睛近景的视频
    不使用MediaPipe，直接假设整个图像就是眼睛区域
    """
    
    def __init__(self, config: Config = default_config):
        self.config = config
    
    def detect(self, frame: np.ndarray) -> EyeRegion:
        """
        将整个图像作为眼睛区域返回
        
        Args:
            frame: 输入图像（假设已经是眼睛近景）
            
        Returns:
            EyeRegion对象
        """
        h, w = frame.shape[:2]
        
        return EyeRegion(
            image=frame.copy(),
            bbox=(0, 0, w, h),
            landmarks=np.array([]),
            iris_landmarks=None,
            eye_side='single'
        )


def test_eye_detector():
    """测试眼睛检测器"""
    # 打开摄像头
    cap = cv2.VideoCapture(0)
    detector = DualEyeDetector()
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # 检测双眼
        left_eye, right_eye = detector.detect(frame)
        
        # 绘制检测结果
        output = detector.draw_detections(frame, left_eye, right_eye)
        
        # 显示眼睛区域
        if left_eye is not None:
            cv2.imshow('Left Eye', left_eye.image)
        if right_eye is not None:
            cv2.imshow('Right Eye', right_eye.image)
        
        cv2.imshow('Detection', output)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    detector.close()


if __name__ == '__main__':
    test_eye_detector()