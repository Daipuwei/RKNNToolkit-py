# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : yolox.py
# @Software: PyCharm

"""
    这是 yolox 家族预处理预设的脚本（不归一化，模型已内置归一化）。
"""

from ..build import PREPROCESS_REGISTRY
from ..base import PreprocessConfig


@PREPROCESS_REGISTRY.register()
def yolox(channel=3, quant_img_RGB2BGR=False, **kwargs):
    """
    这是 yolox 家族预处理工厂（不归一化，模型已内置归一化）
    Args:
        channel: 通道数，默认 3
        quant_img_RGB2BGR: 是否 BGR→RGB
    Returns:
        PreprocessConfig 实例
    """
    return PreprocessConfig([0.0] * channel, [1.0] * channel, quant_img_RGB2BGR)
