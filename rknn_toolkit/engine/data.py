# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : data.py
# @Software: PyCharm

"""
    这是推理数据加载与预处理的脚本。
"""

import cv2
import numpy as np


def load_image(image_path):
    """
    这是读取图像的函数（BGR 格式）
    Args:
        image_path: 图像路径
    Returns:
        image: BGR 图像（numpy 数组）
    Raises:
        FileNotFoundError: 图像读取失败（路径不存在或文件损坏）
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError("图片读取失败（路径不存在或文件损坏）：{}".format(image_path))
    return image


def preprocess_image(image, input_shape, mean_values=None, std_values=None, rgb=False):
    """
    这是预处理单张图像的函数：resize → 颜色转换 → 归一化 → HWC 转 CHW
    Args:
        image: 图像（BGR，numpy 数组）
        input_shape: 输入 shape，如 (1, 3, 640, 640)
        mean_values: 均值列表，默认 None（不减）
        std_values: 缩放列表，默认 None（不除）
        rgb: 是否 BGR→RGB，默认 False
    Returns:
        预处理后的张量（NCHW，float32，连续内存）
    """
    if len(input_shape) != 4:
        raise ValueError("input_shape 需为 4 维 (N, C, H, W)，实际 {} 维：{}".format(len(input_shape), input_shape))
    _, _, h, w = input_shape
    image = cv2.resize(image, (w, h))
    if rgb:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype(np.float32)
    if mean_values is not None:
        image -= np.array(mean_values, dtype=np.float32)
    if std_values is not None:
        image /= np.array(std_values, dtype=np.float32)
    # HWC → CHW
    image = np.transpose(image, (2, 0, 1))
    return np.ascontiguousarray(image)


def load_and_preprocess(image_path, input_shape, mean_values=None, std_values=None, rgb=False):
    """
    这是读取并预处理图像的函数（load_image + preprocess_image 的组合）
    Args:
        image_path: 图像路径
        input_shape: 输入 shape
        mean_values: 均值列表
        std_values: 缩放列表
        rgb: 是否 BGR→RGB
    Returns:
        预处理后的张量
    """
    image = load_image(image_path)
    return preprocess_image(image, input_shape, mean_values, std_values, rgb)
