# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : analyze_rknn.py
# @Software: PyCharm

"""
    这是 RKNN 模型诊断分析脚本，对 .rknn 模型做加载诊断 / 量化参数体检 /
    精度漂移对比 / 逐层精度诊断（PC 模拟器形态），以及时延 / 内存评估（板卡形态）。

    两种运行形态用 --mode 切换：
        simulator（默认）：PC 模拟器，加载诊断 / 量化体检 / 精度对比 / 逐层精度诊断；
        board            ：真实板卡，需 --platform，时延 / 内存评估（use_eval_perf / use_eval_memory）。
"""

import os
import json

from argparse import ArgumentParser
from rknn_toolkit.analyzer import RKNNAnalyzer

parser = ArgumentParser()
parser.add_argument('--rknn_model_path', type=str, required=True, help='rknn model path')
parser.add_argument('--platform', type=str, default=None, help='target platform: rv1126/rk3588/RK1828...')
parser.add_argument('--device_id', type=str, default=None,
                    help='device id（多设备时指定，如 ADB 序列号或 IP:port）')
parser.add_argument('--mode', type=str, default='simulator', choices=['simulator', 'board'],
                    help='运行形态：simulator=PC模拟器（默认），board=真实板卡（时延/内存评估）')
parser.add_argument('--toolkit', type=str, default=None,
                    help='rknn toolkit version: 1/2/3 (default: auto-detect)')
parser.add_argument('--quant_cfg_path', type=str, default=None,
                    help='quantization cfg path (for quant param check)')
parser.add_argument('--onnx_model_path', type=str, default=None,
                    help='onnx model path (for output compare)')
parser.add_argument('--dataset_txt', type=str, default=None,
                    help='dataset txt path (for compare / accuracy analysis)')
parser.add_argument('--input_shape', type=int, nargs='+', default=[1, 3, 640, 640],
                    help='input shape, e.g. 1 3 640 640')
parser.add_argument('--use_quant_check', action='store_true',
                    help='enable quant param check (need --quant_cfg_path)')
parser.add_argument('--use_compare', action='store_true',
                    help='enable onnx vs rknn output compare (need --onnx_model_path --dataset_txt)')
parser.add_argument('--use_accuracy_analysis', action='store_true',
                    help='enable per-layer accuracy analysis (need --dataset_txt)')
parser.add_argument('--use_eval_perf', action='store_true',
                    help='enable eval perf (board mode, need --platform)')
parser.add_argument('--use_eval_memory', action='store_true',
                    help='enable eval memory (board mode, need --platform)')
parser.add_argument('--no_load_check', action='store_true', help='skip load check')
parser.add_argument('--mean_values', type=float, nargs='+', default=None,
                    help='mean values (onnx 侧归一化，use_compare 时用)')
parser.add_argument('--std_values', type=float, nargs='+', default=None,
                    help='std values (onnx 侧归一化，use_compare 时用)')
parser.add_argument('--rgb', action='store_true', help='BGR→RGB (use_compare 时用)')
opt = parser.parse_args()


def analyze(opt):
    """
    这是 RKNN 模型诊断分析的函数
    Args:
        opt: 命令行解析实例
    Returns:
    """
    analyzer = RKNNAnalyzer()
    report = analyzer.analyze(
        rknn_model_path=os.path.abspath(opt.rknn_model_path),
        platform=opt.platform,
        device_id=opt.device_id,
        quant_cfg_path=opt.quant_cfg_path,
        onnx_model_path=opt.onnx_model_path,
        dataset_txt=opt.dataset_txt,
        use_load_check=not opt.no_load_check,
        use_quant_check=opt.use_quant_check,
        use_compare=opt.use_compare,
        use_accuracy_analysis=opt.use_accuracy_analysis,
        use_eval_perf=opt.use_eval_perf,
        use_eval_memory=opt.use_eval_memory,
        mode=opt.mode,
        toolkit_version=opt.toolkit,
        mean_values=opt.mean_values,
        std_values=opt.std_values,
        rgb=opt.rgb,
    )
    # 打印诊断报告（json 格式，numpy 类型兜底 str）
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))


def run_main():
    """
    这是主函数
    """
    analyze(opt)


if __name__ == '__main__':
    run_main()
