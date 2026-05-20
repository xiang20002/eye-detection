#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型模块初始化
"""

from .densenet import DenseNet2D, model_dict

# caffe_iris_net.py 是可选模型文件，缺失时不应阻塞主流程
try:
	from .caffe_iris_net import CaffeIrisNet
except Exception:
	CaffeIrisNet = None

__all__ = ['DenseNet2D', 'model_dict', 'CaffeIrisNet']