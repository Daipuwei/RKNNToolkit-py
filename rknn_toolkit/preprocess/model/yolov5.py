# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : yolov5.py
# @Software: PyCharm

"""
    这是 yolov5 家族预处理预设的脚本（除 255，均值 0），yolov6~v13 / ppyoloe 等复用。
"""

from ..build import PREPROCESS_REGISTRY
from ..base import PreprocessConfig


@PREPROCESS_REGISTRY.register()
def yolov5(channel=3, quant_img_RGB2BGR=False, **kwargs):
    """
    这是 yolov5 家族预处理工厂（除 255，均值 0）
    Args:
        channel: 通道数，默认 3
        quant_img_RGB2BGR: 是否 BGR→RGB
    Returns:
        PreprocessConfig 实例
    """
    return PreprocessConfig([0.0] * channel, [255.0] * channel, quant_img_RGB2BGR)
