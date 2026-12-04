# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : build.py
# @Software: PyCharm

"""
    这是 RKNN 转换器工厂的脚本，根据 toolkit 版本返回转换器实例。
"""

from .rknn import RKNNConverter


def build_converter(toolkit_version=None, logger=None):
    """
    这是构建 RKNN 转换器的工厂函数
    Args:
        toolkit_version: RKNN Toolkit 版本，'1'/'2'/'3'（或 'rknn1'/'rknn2'/'rknn3'/'v1'/'v2'/'v3'），
                         默认 None = 自动检测当前环境的 rknn 包版本
        logger: 日志类实例，默认为 None
    Returns:
        RKNNConverter 实例
    """
    return RKNNConverter(toolkit_version=toolkit_version, logger=logger)
