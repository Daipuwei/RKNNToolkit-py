# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : analyzer.py
# @Software: PyCharm

"""
    这是 RKNN 模型统一诊断入口的脚本。

    诊断能力用 use_xxx 标志位按需开启，支持两种运行形态（mode）：
        simulator（PC 模拟器，默认）：
            1. use_load_check         加载诊断（文件完整性 + load_rknn 具体失败原因）
            2. use_quant_check        量化参数体检（scale/zero_point 异常，解析 .quantization.cfg）
            3. use_compare            最终输出对比（onnx vs rknn 精度漂移）
            4. use_accuracy_analysis  逐层量化精度诊断（accuracy_analysis）
        board（真实板卡，需 --platform，可 --device_id）：
            5. use_eval_perf          时延（eval_perf）
            6. use_eval_memory        内存（eval_memory）
"""

from .loader import RKNNModelLoader
from .checker import RKNNModelChecker
from .compare import RKNNModelComparator
from .profiler import RKNNModelProfiler
from ..utils.toolkit import normalize_toolkit_version, check_platform


class RKNNAnalyzer(object):
    """
    这是 RKNN 模型统一诊断器，能力用标志位按需开启，支持 PC 模拟器 / 板卡两种形态。
    """

    def __init__(self, logger=None):
        self.logger = logger
        self.loader = RKNNModelLoader(logger)
        self.checker = RKNNModelChecker(logger)
        self.comparator = RKNNModelComparator(logger)
        self.profiler = None

    def analyze(self, rknn_model_path, platform=None, device_id=None,
                quant_cfg_path=None, onnx_model_path=None, dataset_txt=None,
                use_load_check=True, use_quant_check=False, use_compare=False,
                use_accuracy_analysis=False, use_eval_perf=False, use_eval_memory=False,
                mode='simulator',
                toolkit_version=None, mean_values=None, std_values=None, rgb=False):
        """
        这是执行 RKNN 模型诊断的函数（各能力标志位可配置）
        Args:
            rknn_model_path: rknn 模型路径
            platform: 目标平台，默认 None（board 形态必填）
            device_id: 设备 id，默认 None
            quant_cfg_path: 量化配置文件路径（use_quant_check 时使用）
            onnx_model_path: onnx 模型路径（use_compare 时使用）
            dataset_txt: 数据集 txt 路径（use_compare/use_accuracy_analysis 时使用）
            use_load_check: 是否加载诊断，默认 True
            use_quant_check: 是否量化参数体检，默认 False
            use_compare: 是否最终输出对比，默认 False
            use_accuracy_analysis: 是否逐层量化精度诊断，默认 False
            use_eval_perf: 是否时延评估，默认 False（仅 board 形态生效）
            use_eval_memory: 是否内存评估，默认 False（仅 board 形态生效）
            mode: 运行形态，'simulator'（PC 模拟器，默认）/ 'board'（真实板卡）
            toolkit_version: RKNN Toolkit 版本，默认 None（自动检测）
            mean_values: 均值列表（use_compare 时 onnx 侧归一化用）
            std_values: 缩放列表（use_compare 时 onnx 侧归一化用）
            rgb: 是否 BGR→RGB（use_compare 时用）
        Returns:
            report: 诊断报告字典，键为已执行的能力名
        """
        toolkit_version = normalize_toolkit_version(toolkit_version)
        if platform is not None:
            check_platform(toolkit_version, platform)
        report = {'path': rknn_model_path}
        # 需要 engine 的能力（逐层精度诊断 + 最终对比 + 时延/内存）
        need_engine = use_accuracy_analysis or use_compare or use_eval_perf or use_eval_memory

        # 1. 加载诊断（核心，默认开启；其他能力需要 engine 时也加载）
        if use_load_check or need_engine:
            report['load'] = self.loader.load(rknn_model_path, platform, device_id,
                                              init_runtime=need_engine, mode=mode)
            if self.loader.engine is not None:
                self.profiler = RKNNModelProfiler(self.loader.engine, self.logger)

        # 2. 量化参数体检（补充）
        if use_quant_check:
            if quant_cfg_path:
                report['quant'] = self.checker.check_quant_params(quant_cfg_path)
            elif self.logger:
                self.logger.warning("use_quant_check 需要 quant_cfg_path 参数")

        # 3. 逐层量化精度诊断（官方，可选）
        if use_accuracy_analysis and self.profiler is not None:
            if dataset_txt:
                report['accuracy'] = self.profiler.accuracy_analysis(
                    dataset_txt, platform, toolkit_version=toolkit_version)
            elif self.logger:
                self.logger.warning("use_accuracy_analysis 需要 dataset_txt 参数")

        # 4. 最终输出对比（补充，可选）
        if use_compare:
            if onnx_model_path and dataset_txt:
                report['compare'] = self.comparator.compare_models(
                    onnx_model_path, rknn_model_path, dataset_txt, platform,
                    mean_values=mean_values, std_values=std_values, rgb=rgb)
            elif self.logger:
                self.logger.warning("use_compare 需要 onnx_model_path 和 dataset_txt 参数")

        # 5. 时延 / 内存（官方，可选；仅 board 形态生效，模拟器不支持）
        if use_eval_perf or use_eval_memory:
            if mode == 'board':
                if use_eval_perf and self.profiler is not None:
                    report['perf'] = self.profiler.eval_perf()
                if use_eval_memory and self.profiler is not None:
                    report['memory'] = self.profiler.eval_memory()
            elif self.logger:
                self.logger.warning("eval_perf/eval_memory 需连接真实板卡（--mode board），模拟器不支持")

        return report
