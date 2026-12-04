# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : analyze_hybrid_layers.py
# @Software: PyCharm

"""
    这是混合精度量化的辅助决策脚本：解析 accuracy_analysis 的 error_analysis.txt，
    按量化精度损失阈值自动推荐哪些层应保持 fp16（其余层 int8）。

    决策规则（二选一或组合）：
        - cos 低于 --cos_threshold 的层（余弦相似度差）→ 推荐 fp16；
        - euc 高于 --euc_threshold 的层（欧氏距离大）→ 推荐 fp16。

    输出：
        1. 推荐 fp16 的层列表（按 single euc 降序，最差的在前）；
        2. 可选 --output_cfg 生成 custom_quantize_layers 片段（供人工合并进 .quantization.cfg）。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from argparse import ArgumentParser
from rknn_toolkit.analyzer.hybrid_layers import parse_error_analysis, recommend_fp16_layers

parser = ArgumentParser()
parser.add_argument('--error_analysis_txt', type=str, required=True, help='error_analysis.txt 路径')
parser.add_argument('--cos_threshold', type=float, default=0.999,
                    help='single cos 低于此值的层推荐 fp16（默认 0.999）')
parser.add_argument('--euc_threshold', type=float, default=None,
                    help='single euc 高于此值的层推荐 fp16（默认仅用 cos 阈值）')
parser.add_argument('--top_k', type=int, default=30, help='输出前 k 个最差的层（默认 30）')
parser.add_argument('--output_cfg', type=str, default=None,
                    help='输出 custom_quantize_layers 片段文件（供人工合并进 .quantization.cfg）')
opt = parser.parse_args()


def run_main():
    """
    这是主函数
    """
    if not os.path.exists(opt.error_analysis_txt):
        print("错误：error_analysis.txt 不存在：{}".format(opt.error_analysis_txt))
        return

    layers = parse_error_analysis(opt.error_analysis_txt)
    recommended = recommend_fp16_layers(layers, opt.cos_threshold, opt.euc_threshold)

    print("共解析 {} 层，推荐 {} 层保持 fp16（cos < {}，euc > {}）：".format(
        len(layers), len(recommended), opt.cos_threshold, opt.euc_threshold))
    print("-" * 80)
    print("{:<60} {:>10} {:>10}".format("层名", "single_cos", "single_euc"))
    for name, cos, euc in recommended[:opt.top_k]:
        print("{:<60} {:>10.5f} {:>10.4f}".format(name, cos, euc))

    # 可选：生成 custom_quantize_layers 片段（供人工合并进 step1 生成的完整 .quantization.cfg）
    if opt.output_cfg:
        out_dir = os.path.dirname(os.path.abspath(opt.output_cfg))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(opt.output_cfg, 'w', encoding='utf-8') as f:
            f.write("custom_quantize_layers:\n")
            for name, cos, euc in recommended:
                f.write("    {0}: float16\n".format(name))
        print("\ncustom_quantize_layers 片段已写入：{}".format(opt.output_cfg))
        print("请将其合并进 hybrid_quantization_step1 生成的完整 .quantization.cfg（保留 quantize_parameters 段）。")


if __name__ == '__main__':
    run_main()
