# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : build.py
# @Software: PyCharm

"""
    这是预处理注册器与工厂的脚本（参考 TensorRTToolkit-py 的注册机制）。

    设计：
        1. 各模型预处理（yolov5/yolox/imagenet）在 model/ 子包中用 PREPROCESS_REGISTRY 注册；
        2. 新增模型预处理：在 model/ 下新建一个文件，@PREPROCESS_REGISTRY.register() 一个工厂函数；
        3. build_preprocess 从注册表按名称获取，工厂无需改动（开闭原则）；
        4. 模型类型 → 预处理预设的关联用 _MODEL_PREPROCESS_MAP 映射表（默认 + 例外）。
"""

from ..utils import Registry
from .base import PreprocessConfig


# 预处理注册器：预处理预设工厂（名称 → 工厂函数）
PREPROCESS_REGISTRY = Registry("PREPROCESS")


def build_preprocess(name, channel=3, quant_img_RGB2BGR=False, **kwargs):
    """
    这是从注册表构建预处理配置的工厂函数
    Args:
        name: 预处理名称（如 yolov5/yolox/imagenet）
        channel: 通道数，默认 3
        quant_img_RGB2BGR: 是否 BGR→RGB，默认 False
        kwargs: 透传给预处理工厂的额外参数
    Returns:
        PreprocessConfig 实例
    """
    factory = PREPROCESS_REGISTRY.get(name)
    return factory(channel=channel, quant_img_RGB2BGR=quant_img_RGB2BGR, **kwargs)


# 默认预处理预设：绝大多数模型（yolov5~v13 / ppyoloe 等）用 yolov5 风格（除 255）
DEFAULT_PREPROCESS = 'yolov5'

# 模型类型 → 预处理预设名称 例外映射表（仅列与默认不同的模型，复用默认值减少冗余）
_MODEL_PREPROCESS_MAP = {
    # yolox 风格（不归一化，模型已内置归一化）
    'yolox': 'yolox',
    # 如需特殊预处理，加一行即可，如：'某模型': 'imagenet',
}


def get_model_preprocess(model_type, channel=3, quant_img_RGB2BGR=False, **kwargs):
    """
    这是根据模型类型获取预处理配置的函数（查例外映射表 → 注册表）
    Args:
        model_type: 模型类型（如 yolov5/yolox）
        channel: 输入通道数，默认 3
        quant_img_RGB2BGR: 是否 BGR→RGB，默认 False
        kwargs: 透传给 build_preprocess 的额外参数
    Returns:
        PreprocessConfig 实例
    """
    preset = _MODEL_PREPROCESS_MAP.get(model_type, DEFAULT_PREPROCESS)
    return build_preprocess(preset, channel=channel, quant_img_RGB2BGR=quant_img_RGB2BGR, **kwargs)
