# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : checker.py
# @Software: PyCharm

"""
    这是 RKNN 模型量化参数体检的脚本（对官方工具的补充：官方无量化参数异常检查）。

    数据来源：hybrid_quantization_step1 生成的 .quantization.cfg 文件（yaml 格式），
    每个 tensor 一段，含 scale / zero_point / min / max 等量化参数。

    检查项：
        1. scale 是否 NaN / Inf / 0 / 异常大（超出正常范围）；
        2. zero_point 是否越界（int8 为 -128~127）。
"""

import os


class RKNNModelChecker(object):
    """
    这是 RKNN 模型量化参数体检器，检查 scale / zero_point 异常。
    """

    # int8 量化 zero_point 合法范围
    INT8_ZERO_POINT_RANGE = (-128, 127)

    def __init__(self, logger=None):
        self.logger = logger

    def check_quant_params(self, quant_cfg_path, scale_min=1e-6, scale_max=1e6,
                           zero_point_range=None):
        """
        这是解析 .quantization.cfg 并检查量化参数异常的函数
        Args:
            quant_cfg_path: 量化配置文件路径（hybrid_quantization_step1 生成）
            scale_min: scale 合法下限，默认 1e-6
            scale_max: scale 合法上限，默认 1e6
            zero_point_range: zero_point 合法范围，默认 (-128, 127)
        Returns:
            report: 检查报告，含 abnormal_scales / abnormal_zero_points 列表
        """
        if zero_point_range is None:
            zero_point_range = self.INT8_ZERO_POINT_RANGE

        report = {
            'path': quant_cfg_path,
            'exists': False,
            'tensor_count': 0,
            'abnormal_scales': [],
            'abnormal_zero_points': [],
        }
        if not os.path.exists(quant_cfg_path):
            return report
        report['exists'] = True

        try:
            quant_params = self._parse_quant_cfg(quant_cfg_path)
        except ImportError:
            if self.logger:
                self.logger.warning("未安装 PyYAML，无法解析量化配置：{}".format(quant_cfg_path))
            return report
        except Exception as e:
            if self.logger:
                self.logger.warning("解析量化配置失败：{}".format(e))
            return report
        report['tensor_count'] = len(quant_params)

        import math
        for tensor_name, params in quant_params.items():
            scale = params.get('scale')
            zero_point = params.get('zero_point')
            # scale 异常检查
            if scale is None or (isinstance(scale, float) and (math.isnan(scale) or math.isinf(scale))):
                report['abnormal_scales'].append({'tensor': tensor_name, 'scale': scale, 'reason': 'NaN/Inf/缺失'})
            elif scale == 0 or abs(scale) < scale_min or abs(scale) > scale_max:
                report['abnormal_scales'].append({'tensor': tensor_name, 'scale': scale, 'reason': '超出正常范围'})
            # zero_point 越界检查
            if zero_point is not None and isinstance(zero_point, (int, float)):
                if zero_point < zero_point_range[0] or zero_point > zero_point_range[1]:
                    report['abnormal_zero_points'].append(
                        {'tensor': tensor_name, 'zero_point': zero_point, 'reason': '越界'})
        return report

    @staticmethod
    def _parse_quant_cfg(quant_cfg_path):
        """
        这是解析 .quantization.cfg 文件的函数（yaml 格式）
        Args:
            quant_cfg_path: 量化配置文件路径
        Returns:
            quant_params: {tensor_name: {scale, zero_point, ...}}
        """
        import yaml
        with open(quant_cfg_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        # 结构：{quantize_parameters: {tensor_name: {scale, zero_point, ...}}}
        quant_params = {}
        qp = cfg.get('quantize_parameters', cfg) if isinstance(cfg, dict) else {}
        for tensor_name, params in qp.items():
            if isinstance(params, dict):
                quant_params[tensor_name] = params
        return quant_params
