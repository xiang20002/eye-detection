#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图像增强模块 - 针对低质量（几乎全黑）眼球视频进行增强
"""

import cv2
import numpy as np
from typing import Tuple, Optional
from config import Config, default_config


class ImageEnhancer:
    """
    图像增强器 - 专门用于增强低亮度眼球图像
    支持多种增强模式以区分虹膜和瞳孔
    """
    
    def __init__(self, config: Config = default_config):
        self.config = config
        
        # 创建CLAHE对象
        self.clahe = cv2.createCLAHE(
            clipLimit=config.clahe_clip_limit,
            tileGridSize=config.clahe_tile_grid_size
        )
    
    def enhance(self, image: np.ndarray, mode: Optional[str] = None) -> np.ndarray:
        """
        增强图像
        
        Args:
            image: 输入图像（BGR或灰度）
            mode: 增强模式，None则使用配置中的默认模式
            
        Returns:
            增强后的灰度图像
        """
        mode = mode or self.config.enhance_mode
        
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # 检测是否为低亮度图像
        is_dark = self._is_dark_image(gray)
        
        if mode == 'clahe':
            enhanced = self._enhance_clahe(gray, is_dark)
        elif mode == 'adaptive':
            enhanced = self._enhance_adaptive(gray, is_dark)
        elif mode == 'gamma':
            enhanced = self._enhance_gamma(gray, is_dark)
        elif mode == 'combined':
            enhanced = self._enhance_combined(gray, is_dark)
        elif mode == 'ir_optimized':
            enhanced = self._enhance_ir_optimized(gray, is_dark)
        else:
            enhanced = gray
        
        return enhanced
    
    def _is_dark_image(self, gray: np.ndarray) -> bool:
        """检测图像是否过暗"""
        mean_val = np.mean(gray)
        return mean_val < self.config.dark_threshold
    
    def _enhance_clahe(self, gray: np.ndarray, is_dark: bool) -> np.ndarray:
        """CLAHE增强 - 对比度受限的自适应直方图均衡化"""
        if is_dark:
            # 先进行亮度提升
            gray = self._boost_brightness(gray)
        
        # 应用CLAHE
        enhanced = self.clahe.apply(gray)
        return enhanced
    
    def _enhance_adaptive(self, gray: np.ndarray, is_dark: bool) -> np.ndarray:
        """自适应阈值增强"""
        if is_dark:
            gray = self._boost_brightness(gray)
        
        # 自适应直方图均衡化
        enhanced = cv2.equalizeHist(gray)
        
        # 双边滤波保边去噪
        enhanced = cv2.bilateralFilter(enhanced, 9, 75, 75)
        
        return enhanced
    
    def _enhance_gamma(self, gray: np.ndarray, is_dark: bool) -> np.ndarray:
        """Gamma校正增强"""
        gamma = self.config.gamma_value if is_dark else 1.0
        
        # 构建查找表
        inv_gamma = 1.0 / gamma
        table = np.array([
            ((i / 255.0) ** inv_gamma) * 255
            for i in np.arange(0, 256)
        ]).astype("uint8")
        
        # 应用gamma校正
        enhanced = cv2.LUT(gray, table)
        
        # 再应用CLAHE
        enhanced = self.clahe.apply(enhanced)
        
        return enhanced
    
    def _enhance_combined(self, gray: np.ndarray, is_dark: bool) -> np.ndarray:
        """组合增强 - 多种方法结合"""
        if is_dark:
            # 1. 亮度提升
            gray = self._boost_brightness(gray)
        
        # 2. Gamma校正
        gamma = 1.5 if is_dark else 1.2
        inv_gamma = 1.0 / gamma
        table = np.array([
            ((i / 255.0) ** inv_gamma) * 255
            for i in np.arange(0, 256)
        ]).astype("uint8")
        enhanced = cv2.LUT(gray, table)
        
        # 3. CLAHE
        enhanced = self.clahe.apply(enhanced)
        
        # 4. 锐化
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        enhanced = cv2.filter2D(enhanced, -1, kernel)
        
        # 5. 去噪
        enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0)
        
        return enhanced
    
    def _enhance_ir_optimized(self, gray: np.ndarray, is_dark: bool) -> np.ndarray:
        """
        红外图像优化增强 - 专门针对红外眼球图像
        红外图像中瞳孔通常是最暗的，虹膜次之
        """
        # 1. 对数变换增强暗部细节
        c = 255 / np.log(1 + np.max(gray))
        log_transformed = c * (np.log(1 + gray.astype(np.float64)))
        log_transformed = np.uint8(log_transformed)
        
        # 2. CLAHE增强对比度
        enhanced = self.clahe.apply(log_transformed)
        
        # 3. 形态学操作增强边缘
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_GRADIENT, kernel)
        
        # 4. 与原图融合
        alpha = 0.7
        enhanced = cv2.addWeighted(self.clahe.apply(gray), alpha, enhanced, 1-alpha, 0)
        
        return enhanced
    
    def _boost_brightness(self, gray: np.ndarray) -> np.ndarray:
        """提升图像亮度"""
        # 计算当前亮度
        current_mean = np.mean(gray)
        target_mean = 80  # 目标平均亮度
        
        if current_mean < 1:
            current_mean = 1
        
        # 计算增益
        gain = min(target_mean / current_mean, self.config.brightness_boost)
        
        # 应用增益
        boosted = np.clip(gray.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        
        return boosted
    
    def enhance_for_segmentation(self, image: np.ndarray) -> np.ndarray:
        """
        专门为分割任务优化的增强
        目标：最大化瞳孔、虹膜和背景之间的对比度
        """
        # 转换为灰度
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # 检测是否过暗
        is_dark = self._is_dark_image(gray)
        
        if is_dark:
            # 对于过暗图像，使用更激进的增强
            gray = self._boost_brightness(gray)
        
        # 1. CLAHE增强
        enhanced = self.clahe.apply(gray)
        
        # 2. 双边滤波保边平滑
        enhanced = cv2.bilateralFilter(enhanced, 5, 50, 50)
        
        # 3. 标准化到0-255范围
        enhanced = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)
        
        return enhanced
    
    def preprocess_for_network(
        self, 
        image: np.ndarray, 
        target_size: Tuple[int, int] = (240, 320)
    ) -> np.ndarray:
        """
        为神经网络预处理图像
        
        Args:
            image: 输入图像
            target_size: 目标尺寸 (H, W)
            
        Returns:
            预处理后的图像，形状为 (1, 1, H, W)
        """
        # 增强图像
        enhanced = self.enhance_for_segmentation(image)
        
        # 调整尺寸
        h, w = target_size
        resized = cv2.resize(enhanced, (w, h), interpolation=cv2.INTER_LANCZOS4)
        
        # 标准化
        normalized = (resized - resized.mean()) / (resized.std() + 1e-8)
        
        return normalized


class MultiScaleEnhancer:
    """多尺度图像增强器"""
    
    def __init__(self, config: Config = default_config):
        self.config = config
        self.base_enhancer = ImageEnhancer(config)
    
    def enhance(self, image: np.ndarray) -> np.ndarray:
        """
        多尺度增强
        在不同尺度上进行增强，然后融合结果
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        h, w = gray.shape
        
        # 原始尺度增强
        enhanced_full = self.base_enhancer.enhance(gray, 'clahe')
        
        # 下采样增强
        small = cv2.resize(gray, (w // 2, h // 2))
        enhanced_small = self.base_enhancer.enhance(small, 'clahe')
        enhanced_small = cv2.resize(enhanced_small, (w, h))
        
        # 上采样增强（如果图像足够大）
        if w >= 200 and h >= 150:
            large = cv2.resize(gray, (w * 2, h * 2))
            enhanced_large = self.base_enhancer.enhance(large, 'clahe')
            enhanced_large = cv2.resize(enhanced_large, (w, h))
            
            # 融合三个尺度
            result = cv2.addWeighted(enhanced_full, 0.5, enhanced_small, 0.25, 0)
            result = cv2.addWeighted(result, 1.0, enhanced_large, 0.25, 0)
        else:
            # 融合两个尺度
            result = cv2.addWeighted(enhanced_full, 0.6, enhanced_small, 0.4, 0)
        
        return result


def test_enhancer():
    """测试图像增强器"""
    # 创建测试图像（模拟低亮度眼球图像）
    test_image = np.random.randint(0, 30, (240, 320), dtype=np.uint8)
    
    enhancer = ImageEnhancer()
    
    # 测试不同增强模式
    modes = ['clahe', 'adaptive', 'gamma', 'combined', 'ir_optimized']
    
    for mode in modes:
        enhanced = enhancer.enhance(test_image, mode)
        print(f"{mode}: 原始均值={test_image.mean():.2f}, 增强后均值={enhanced.mean():.2f}")
        
        cv2.imshow(f'Enhanced - {mode}', enhanced)
    
    cv2.imshow('Original', test_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    test_enhancer()