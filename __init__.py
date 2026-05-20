#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DualEyeTracker - 双眼追踪系统
基于EllSeg重构，支持双眼检测和低质量视频增强
"""

__version__ = '1.0.0'
__author__ = 'Based on EllSeg by Rakshit Kothari'

from .config import Config, default_config
from .eye_detector import DualEyeDetector, SingleEyeDetector, EyeRegion
from .image_enhancer import ImageEnhancer
from .ellipse_segmentor import EllipseSegmentor, SegmentationResult, EllipseParams
from .main import DualEyeTracker

__all__ = [
    'Config',
    'default_config',
    'DualEyeDetector',
    'SingleEyeDetector',
    'EyeRegion',
    'ImageEnhancer',
    'EllipseSegmentor',
    'SegmentationResult',
    'EllipseParams',
    'DualEyeTracker'
]