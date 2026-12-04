# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : onnx2rknn.py
# @Software: PyCharm

"""
    这是 ONNX 转 RKNN 的转换脚本，支持 RKNN Toolkit 1.x / 2.x / 3.x。
"""

import os

from argparse import ArgumentParser
from rknn_toolkit.converter import build_converter

parser = ArgumentParser()
parser.add_argument('--onnx_model_path', type=str, default='./model_data/yolov5s.onnx', help='onnx model path')
parser.add_argument('--input_shape', type=int, nargs='+', default=[1, 3, 640, 640], help='input shape, e.g. 1 3 640 640')
parser.add_argument('--platform', type=str, default='rk3588', help='rknn target platform: rv1126/rk3588/RK1828...')
parser.add_argument('--toolkit', type=str, default=None,
                    help='rknn toolkit version: 1/2/3 (default: auto-detect)')
parser.add_argument('--quantize_mode', type=str, default='int8',
                    choices=['fp16', 'int8', 'int16', 'int4', 'hybrid'],
                    help='quantize mode: fp16(no quant) / int8 / int16 / int4 / hybrid(default int8)')
parser.add_argument('--quantized_algorithm', type=str, default='kl_divergence', help='quantized algorithm')
parser.add_argument('--quantized_dtype', type=str, default=None,
                    help='quantized data type (default: 由 quantize_mode 自动推导，如 int8→w8a8 / int4→w4a16 / int16→w16a16i)')
parser.add_argument('--quantized_dataset_txt_path', type=str, default='./dataset.txt', help='quantized dataset txt path')
parser.add_argument('--model_type', type=str, default='yolov5',
                    help='model type: yolov5/yolox... (for preprocess preset lookup)')
parser.add_argument('--preprocess', type=str, default=None,
                    help='preprocess preset: yolov5/yolox/imagenet (overrides model_type lookup)')
parser.add_argument('--use_accuracy_analysis', action='store_true', help='enable accuracy analysis')
parser.add_argument('--use_eval_perf', action='store_true', help='enable eval perf')
parser.add_argument('--use_eval_memory', action='store_true', help='enable eval memory')
parser.add_argument('--quant_cfg_path', type=str, default=None,
                    help='custom quantization cfg path (hybrid 全手动模式，跳过 step1 直接 step2)')
parser.add_argument('--hybrid_threshold', type=str, default=None,
                    help='hybrid 阈值（如 0.9995），用于产物命名区分不同阈值模型')
parser.add_argument('--hybrid_fuse_strategy', type=str, default='per_layer',
                    choices=['per_layer', 'prefer_fp16', 'prefer_int8'],
                    help='混合精度融合策略：per_layer(逐层独立)/prefer_fp16(成对升fp16)/prefer_int8(成对降int8)，默认 per_layer')
parser.add_argument('--keep_int8_layers', type=str, default='auto',
                    help='混合精度中强制保持 int8 的层：auto(默认=输入+输出边界层)/none(不强制)/层名列表(逗号或空格分隔)')
# 体积/性能优化类参数（默认关闭，实测见 TODO 五、参数优化）
parser.add_argument('--compress_weight', action='store_true', help='压缩权重，减小 rknn 体积')
parser.add_argument('--model_pruning', action='store_true', help='模型剪枝，减小体积')
parser.add_argument('--single_core_mode', action='store_true', help='单核模式（仅 rk3588），减小体积')
parser.add_argument('--sparse_infer', action='store_true', help='稀疏推理（需模型已稀疏化）')
parser.add_argument('--enable_flash_attention', action='store_true', help='启用 Flash Attention（仅 Transformer/LLM 的 attention 算子有效）')
opt = parser.parse_args()


def onnx2rknn(opt):
    """
    这是 ONNX 转 RKNN 的函数
    Args:
        opt: 命令行解析实例
    Returns:
    """
    onnx_model_path = os.path.abspath(opt.onnx_model_path)
    input_shape = opt.input_shape
    platform = opt.platform
    toolkit = opt.toolkit
    model_type = opt.model_type
    quantize_mode = opt.quantize_mode
    quantized_algorithm = opt.quantized_algorithm
    quantized_dataset_txt_path = opt.quantized_dataset_txt_path

    # 预处理配置：显式 --preprocess 优先，否则由 converter 按 model_type 查映射表
    from rknn_toolkit.preprocess import build_preprocess
    preprocess = None
    if opt.preprocess is not None:
        preprocess = build_preprocess(channel=input_shape[1], preset=opt.preprocess)

    converter = build_converter(toolkit_version=toolkit)
    rknn_model_path = converter.convert(
        onnx_model_path, model_type=model_type, input_shape=input_shape, platform=platform,
        quantize_mode=quantize_mode, quantized_algorithm=quantized_algorithm,
        quantized_dtype=opt.quantized_dtype,
        quantized_dataset_txt_path=quantized_dataset_txt_path,
        preprocess=preprocess,
        use_accuracy_analysis=opt.use_accuracy_analysis,
        use_eval_perf=opt.use_eval_perf,
        use_eval_memory=opt.use_eval_memory,
        quant_cfg_path=opt.quant_cfg_path,
        hybrid_threshold=opt.hybrid_threshold,
        hybrid_fuse_strategy=opt.hybrid_fuse_strategy,
        keep_int8_layers=opt.keep_int8_layers,
        compress_weight=opt.compress_weight,
        model_pruning=opt.model_pruning,
        single_core_mode=opt.single_core_mode,
        sparse_infer=opt.sparse_infer,
        enable_flash_attention=opt.enable_flash_attention)
    print("RKNN 模型已保存至：{}".format(rknn_model_path))


def run_main():
    """
    这是主函数
    """
    onnx2rknn(opt)


if __name__ == '__main__':
    run_main()
