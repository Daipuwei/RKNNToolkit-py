# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : compare.py
# @Software: PyCharm

"""
    这是 ONNX 与 RKNN 输出对比（精度漂移检测）的脚本。
"""

import numpy as np


class RKNNModelComparator(object):
    """
    这是 ONNX 与 RKNN 输出对比器，检测转换后的精度漂移。
    """

    def __init__(self, logger=None):
        self.logger = logger

    @staticmethod
    def _cosine_similarity(a, b):
        """
        这是计算余弦相似度的函数
        Args:
            a: 张量 a（numpy 数组）
            b: 张量 b（numpy 数组）
        Returns:
            余弦相似度
        """
        a = np.asarray(a, dtype=np.float32).ravel()
        b = np.asarray(b, dtype=np.float32).ravel()
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)

    @staticmethod
    def _relative_error(a, b):
        """
        这是计算相对误差的函数
        Args:
            a: 张量 a
            b: 张量 b
        Returns:
            相对误差（L2）
        """
        a = np.asarray(a, dtype=np.float32).ravel()
        b = np.asarray(b, dtype=np.float32).ravel()
        denom = np.linalg.norm(a)
        if denom == 0:
            return 0.0
        return float(np.linalg.norm(a - b) / denom)

    def compare(self, onnx_outputs, rknn_outputs):
        """
        这是对比 ONNX 与 RKNN 输出的函数
        Args:
            onnx_outputs: ONNX 输出列表（numpy 数组列表）
            rknn_outputs: RKNN 输出列表（numpy 数组列表）
        Returns:
            对比报告（每个输出节点的余弦相似度 + 相对误差）
        """
        if len(onnx_outputs) != len(rknn_outputs):
            raise ValueError("ONNX 与 RKNN 输出节点数不一致：{} vs {}".format(
                len(onnx_outputs), len(rknn_outputs)))
        report = []
        for i, (onnx_out, rknn_out) in enumerate(zip(onnx_outputs, rknn_outputs)):
            report.append({
                'output_index': i,
                'cosine_similarity': self._cosine_similarity(onnx_out, rknn_out),
                'relative_error': self._relative_error(onnx_out, rknn_out),
            })
        return report

    def compare_models(self, onnx_model_path, rknn_model_path, dataset_txt, platform=None,
                       input_shape=(1, 3, 640, 640), mean_values=None, std_values=None, rgb=False):
        """
        这是加载 onnx 与 rknn 模型、跑同一张图并对比最终输出的函数（精度漂移检测）
        Args:
            onnx_model_path: onnx 模型路径
            rknn_model_path: rknn 模型路径
            dataset_txt: 数据集 txt 路径（取第一张图）
            platform: 目标平台，默认 None
            input_shape: 输入 shape，默认 (1,3,640,640)
            mean_values: 均值列表（onnx 侧手动归一化用）
            std_values: 缩放列表（onnx 侧手动归一化用）
            rgb: 是否 BGR→RGB
        Returns:
            对比报告（含每个输出节点的相似度/误差）
        """
        report = {
            'onnx_model_path': onnx_model_path,
            'rknn_model_path': rknn_model_path,
            'status': 'failed',
            'outputs': [],
        }
        # 取数据集第一张图
        image_path = None
        with open(dataset_txt, 'r') as f:
            for line in f:
                p = line.strip()
                if p:
                    image_path = p
                    break
        if image_path is None:
            report['error'] = '数据集为空：{}'.format(dataset_txt)
            return report

        import traceback
        onnx_engine = None
        rknn_engine = None
        try:
            from ..engine.data import load_image, preprocess_image
            from ..engine.onnxruntime import ONNXRuntimeEngine
            from ..engine.rknn import RKNNEngine

            # 读一次图，做两次预处理：
            #   rknn 喂原始图（mean/std 已在转换时内置进模型，推理时不应再手动归一化）；
            #   onnx 喂归一化图（onnx 不含归一化时手动做 mean/std）。
            image = load_image(image_path)
            rknn_input = preprocess_image(image, input_shape, rgb=rgb)
            rknn_input = rknn_input[np.newaxis, ...] if len(rknn_input.shape) == 3 else rknn_input
            onnx_input = preprocess_image(image, input_shape, mean_values, std_values, rgb)
            onnx_input = onnx_input[np.newaxis, ...] if len(onnx_input.shape) == 3 else onnx_input

            # onnx 推理（归一化输入）
            onnx_engine = ONNXRuntimeEngine(self.logger, onnx_model_path)
            onnx_outputs = onnx_engine.inference([onnx_input])

            # rknn 推理（原始图输入）
            rknn_engine = RKNNEngine(self.logger, rknn_model_path, platform=platform)
            rknn_outputs = rknn_engine.inference([rknn_input])

            report['outputs'] = self.compare(onnx_outputs, rknn_outputs)
            report['status'] = 'ok'
        except Exception as e:
            report['error'] = "{}\n{}".format(e, traceback.format_exc())
        finally:
            if onnx_engine is not None:
                onnx_engine.release()
            if rknn_engine is not None:
                rknn_engine.release()
        return report
