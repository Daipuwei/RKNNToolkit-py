# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : onnxruntime_engine.py
# @Software: PyCharm

"""
    这是定义 ONNXRuntime 推理引擎的脚本（参考 DetectionTrackToolkit-py）。

    ONNXRuntimeEngine：onnxruntime 推理引擎，用于精度对比的参照推理。
    对外统一契约：
        - 输入输出节点信息（名称/形状/类型）在初始化时读取并缓存；
        - 输出统一为 float32；
        - 输入数量不符抛 ValueError。
    onnxruntime(...)：引擎工厂函数，注册进 ENGINE_REGISTRY（注册名 'onnxruntime'）。
"""

import numpy as np
import onnxruntime as rt

from ..base_engine import BaseEngine
from ..base_engine import format_io_node_info
from ..build import ENGINE_REGISTRY

# onnxruntime 张量类型字符串到 numpy dtype 的映射
TENSOR_TYPE_TO_NP = {
    "tensor(float)": np.float32,
    "tensor(double)": np.float64,
    "tensor(float16)": np.float16,
    "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8,
    "tensor(int16)": np.int16,
    "tensor(uint16)": np.uint16,
    "tensor(int32)": np.int32,
    "tensor(uint32)": np.uint32,
    "tensor(int64)": np.int64,
    "tensor(uint64)": np.uint64,
    "tensor(bool)": np.bool_,
}


class ONNXRuntimeEngine(BaseEngine):
    """
    这是 ONNXRuntime 推理引擎类，负责加载模型并执行推理。
    """

    def __init__(self, logger, engine_model_path, gpu_id=0, **kwargs):
        """
        这是 ONNXRuntime 推理引擎的初始化函数
        Args:
            logger: 日志类实例
            engine_model_path: 模型文件路径
            gpu_id: gpu 设备号，缺省 0（CPU 参照推理默认不启用 GPU）
            kwargs: 其余参数透传基类注入为属性
        """
        super(ONNXRuntimeEngine, self).__init__(logger, engine_model_path, **kwargs)

        # provider 选择：CUDA 可用优先，否则 CPU 兜底（参照推理默认 CPU 即可）
        providers = ['CPUExecutionProvider']
        if 'CUDAExecutionProvider' in rt.get_available_providers() and gpu_id is not None:
            providers = [('CUDAExecutionProvider', {'device_id': int(gpu_id)}),
                         'CPUExecutionProvider']
        session_option = rt.SessionOptions()
        session_option.log_severity_level = 3  # ERROR 级别，静默运行期告警
        self.session = rt.InferenceSession(self.engine_model_path,
                                           sess_options=session_option,
                                           providers=providers)
        if self.logger:
            self.logger.info("ONNXRuntime版本：{0}".format(rt.__version__))

        # 读取输入输出节点信息
        for input_tensor in self.session.get_inputs():
            self.input_names.append(input_tensor.name)
            self.input_shapes.append(input_tensor.shape)
            self.input_types.append(input_tensor.type)
            _dtype = TENSOR_TYPE_TO_NP.get(input_tensor.type, np.float32)
            if self.logger:
                self.logger.info(format_io_node_info("输入节点", input_tensor.name,
                                                     input_tensor.shape, _dtype))
        for output_tensor in self.session.get_outputs():
            self.output_names.append(output_tensor.name)
            self.output_shapes.append(output_tensor.shape)
            self.output_types.append(output_tensor.type)
            _dtype = TENSOR_TYPE_TO_NP.get(output_tensor.type, np.float32)
            if self.logger:
                self.logger.info(format_io_node_info("输出节点", output_tensor.name,
                                                     output_tensor.shape, _dtype))
        if self.logger:
            self.logger.info("初始化ONNXRuntime推理引擎成功")

    def release(self):
        """释放引擎资源（置空 session，引用计数归零时析构回收）"""
        self.session = None

    def inference(self, input_tensor):
        """
        这是 ONNXRuntime 推理引擎的前向推理函数
        Args:
            input_tensor: 输入张量列表
        Returns:
            输出张量列表（每路输出一个 float32 数组）
        """
        if len(input_tensor) != len(self.input_names):
            raise ValueError("输入张量数量({0})与模型输入数量({1})不一致，模型输入为：{2}"
                             .format(len(input_tensor), len(self.input_names), self.input_names))
        input_dict = {}
        for tensor, name, ort_type in zip(input_tensor, self.input_names, self.input_types):
            dtype = TENSOR_TYPE_TO_NP.get(ort_type, np.float32)
            input_dict[name] = np.ascontiguousarray(tensor, dtype=dtype)
        results = self.session.run(self.output_names, input_dict)
        return [np.asarray(out, dtype=np.float32) for out in results]


@ENGINE_REGISTRY.register()
def onnxruntime(logger, cfg, **kwargs):
    """
    这是初始化 ONNXRuntime 推理引擎的工厂函数
    Args:
        logger: 日志类实例
        cfg: 参数配置字典（engine_model_path 必填，gpu_id 可选）
        kwargs: 自定义参数字典
    Returns:
        ONNXRuntimeEngine 实例
    """
    gpu_id = kwargs.pop('gpu_id', cfg.get('gpu_id', 0))
    return ONNXRuntimeEngine(logger, cfg["engine_model_path"], gpu_id=gpu_id, **kwargs)
