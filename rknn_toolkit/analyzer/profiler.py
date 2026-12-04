# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : profiler.py
# @Software: PyCharm

"""
    这是 RKNN 官方能力封装的脚本：逐层量化精度诊断 + 时延 + 内存。

    这些能力官方已有（accuracy_analysis / eval_perf / eval_memory），
    此处封装进 analyzer 便于一站式诊断（标志位可配置）。
"""

import os


class RKNNModelProfiler(object):
    """
    这是 RKNN 官方能力封装器，需传入已加载的 engine。
    """

    def __init__(self, engine, logger=None):
        self.engine = engine
        self.logger = logger

    def accuracy_analysis(self, quantized_dataset_txt_path, platform,
                          output_dir='./snapshot', toolkit_version='2'):
        """
        这是逐层量化精度诊断的函数（官方 accuracy_analysis）
        Args:
            quantized_dataset_txt_path: 量化数据集 txt 路径（取第一张图）
            platform: 目标平台
            output_dir: 诊断结果输出目录，默认 ./snapshot
            toolkit_version: RKNN Toolkit 版本（1.x 用 txt 路径 + calc_qnt_error）
        Returns:
            report: {output_dir, status}
        """
        image_paths = []
        dataset_dir, _ = os.path.split(quantized_dataset_txt_path)
        if os.path.exists(quantized_dataset_txt_path):
            with open(quantized_dataset_txt_path, 'r') as f:
                for line in f:
                    p = line.strip()
                    if p:
                        image_paths.append(p)
                        break
        os.makedirs(output_dir, exist_ok=True)

        try:
            if str(toolkit_version).lstrip('v') == '1':
                txt = os.path.join(dataset_dir, 'accuracy_analysis.txt')
                with open(txt, 'w') as g:
                    if image_paths:
                        g.write(image_paths[0])
                ret = self.engine.accuracy_analysis(inputs=txt, output_dir=output_dir,
                                                    calc_qnt_error=True, dump_file_type='tensor')
            else:
                ret = self.engine.accuracy_analysis(inputs=image_paths, output_dir=output_dir)
            return {'output_dir': output_dir, 'status': 'ok' if ret == 0 else 'failed(ret={})'.format(ret)}
        except Exception as e:
            return {'output_dir': output_dir, 'status': 'error', 'error': str(e)}

    def eval_perf(self):
        """
        这是时延评估的函数（官方 eval_perf）
        Returns:
            report: {status}
        """
        try:
            self.engine.eval_perf()
            return {'status': 'ok'}
        except Exception as e:
            return {'status': 'error', 'error': str(e)}

    def eval_memory(self):
        """
        这是内存评估的函数（官方 eval_memory）
        Returns:
            report: {status}
        """
        try:
            self.engine.eval_memory()
            return {'status': 'ok'}
        except Exception as e:
            return {'status': 'error', 'error': str(e)}
