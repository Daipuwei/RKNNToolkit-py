# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : __init__.py
# @Software: PyCharm

# 仅导出无重依赖的部分；converter 依赖 rknn 包（仅在装有 RKNN Toolkit 的机器上存在），按需显式导入：
#   from rknn_toolkit.converter import build_converter
from .preprocess import PreprocessConfig, build_preprocess, get_model_preprocess, PREPROCESS_REGISTRY

__all__ = ['PreprocessConfig', 'build_preprocess', 'get_model_preprocess', 'PREPROCESS_REGISTRY']
