# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : imagenet.py
# @Software: PyCharm

"""
    这是 ImageNet 标准化预处理预设的脚本。
"""

from ..build import PREPROCESS_REGISTRY
from ..base import PreprocessConfig


@PREPROCESS_REGISTRY.register()
def imagenet(channel=3, quant_img_RGB2BGR=False, **kwargs):
    """
    这是 ImageNet 标准化预处理工厂
    Args:
        channel: 通道数，应为 3
        quant_img_RGB2BGR: 是否 BGR→RGB
    Returns:
        PreprocessConfig 实例
    """
    if channel != 3:
        raise ValueError("imagenet 预设仅支持 3 通道输入，当前 channel={0}".format(channel))
    return PreprocessConfig([0.485, 0.456, 0.406], [0.229, 0.224, 0.225], quant_img_RGB2BGR)
