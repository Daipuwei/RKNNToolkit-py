# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : base_engine.py
# @Software: PyCharm

"""
    这是定义抽象推理引擎的脚本（参考 DetectionTrackToolkit-py 的 engine 结构）。

    BaseEngine：抽象推理引擎基类（ABC），定义所有推理引擎的统一契约：
        - 公共属性：logger、engine_model_path 与输入输出元信息列表
          （input_names/input_shapes/input_types/output_names/output_shapes/output_types）；
        - 模型文件路径存在性检查在基类统一完成（FileNotFoundError，不用 assert）；
        - kwargs 逐键注入为引擎属性（下划线开头或覆盖已有属性的键抛 ValueError）；
        - inference 为抽象方法，子类必须实现；
        - get_input_shape/get_is_nchw 提供基类默认实现，judge_is_nchw 统一判定布局；
        - release()：资源释放契约，缺省空实现。
"""

import os
import numpy as np
from abc import ABC, abstractmethod


def format_io_node_info(direction, name, shape, dtype):
    """
    这是格式化输入输出节点信息的函数
    Args:
        direction: 节点方向，'输入节点'或'输出节点'
        name: 节点名称
        shape: 节点形状列表
        dtype: 节点 dtype（numpy dtype 或其 name 字符串）
    Returns:
        格式化后的节点信息字符串
    """
    dim_str = "x".join(str(d) for d in shape)
    np_dtype = np.dtype(dtype)
    if all(isinstance(d, int) and d > 0 for d in shape):
        dim_size = int(np.prod(shape))
        size = dim_size * np_dtype.itemsize
    else:
        dim_size, size = -1, -1
    return "{0}{1}: dim={2}, dtype={3}, dtype_size={4}, dim_size={5}, size={6}".format(
        direction, name, dim_str, np_dtype.name, np_dtype.itemsize, dim_size, size)


class BaseEngine(ABC):
    """
    这是抽象推理引擎基类，子类实现 onnxruntime / rknn 推理。
    """

    def __init__(self, logger, engine_model_path, **kwargs):
        """
        这是抽象推理引擎的初始化函数
        Args:
            logger: 日志类实例
            engine_model_path: 推理引擎模型文件路径
            kwargs: 自定义参数字典（逐键注入为引擎属性）
        """
        engine_model_path = os.path.abspath(engine_model_path)
        if not os.path.exists(engine_model_path):
            raise FileNotFoundError("模型文件不存在：{0}".format(engine_model_path))
        self.logger = logger
        self.engine_model_path = engine_model_path

        # 输入输出元信息列表（子类在初始化时填充）
        self.input_names = []
        self.input_shapes = []
        self.input_types = []
        self.output_names = []
        self.output_shapes = []
        self.output_types = []

        # kwargs 注入为属性：拒绝覆盖已有属性
        for key, value in kwargs.items():
            if key.startswith("_") or hasattr(self, key):
                raise ValueError("非法或冲突的引擎配置键 '{0}'".format(key))
            setattr(self, key, value)

    @staticmethod
    def judge_is_nchw(input_shapes):
        """
        这是统一判定模型输入布局是否为 NCHW 的静态函数
        Args:
            input_shapes: 模型输入形状列表
        Returns:
            是否 NCHW 布局
        """
        for input_shape in input_shapes:
            if len(input_shape) != 4:
                continue
            dim1, dim3 = input_shape[1], input_shape[3]
            if isinstance(dim3, int) and 0 < dim3 <= 3:
                return False
            if isinstance(dim1, int) and 0 < dim1 <= 3:
                return True
        return True

    def get_input_shape(self):
        """获取模型输入形状列表（浅拷贝）"""
        return list(self.input_shapes)

    def get_is_nchw(self):
        """获取模型输入布局是否为 NCHW（统一判定）"""
        return self.judge_is_nchw(self.input_shapes)

    @abstractmethod
    def inference(self, input_tensor):
        """
        这是模型推理的抽象函数（子类必须实现）
        Args:
            input_tensor: 输入张量列表
        Returns:
            输出张量列表
        """
        raise NotImplementedError

    def release(self):
        """释放引擎资源（缺省空实现，子类可覆写）"""
        pass
