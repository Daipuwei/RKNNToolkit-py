# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : base.py
# @Software: PyCharm

"""
    这是定义 RKNN 前处理配置类的脚本。
"""


class PreprocessConfig(object):
    """
    这是 RKNN 前处理配置类，封装 mean/std 与颜色空间转换标志。
    """

    def __init__(self, mean_values, std_values, quant_img_RGB2BGR=False):
        """
        这是初始化前处理配置的函数
        Args:
            mean_values: 均值列表（逐通道，如 [0,0,0] 或 [0.485,0.456,0.406]）
            std_values: 缩放/标准差列表（逐通道，如 [255,255,255] 表示除 255）
            quant_img_RGB2BGR: 量化图是否需 BGR→RGB（模型输入 RGB、量化图 BGR 时置 True）
        """
        self.mean_values = list(mean_values)
        self.std_values = list(std_values)
        self.quant_img_RGB2BGR = quant_img_RGB2BGR

    def __repr__(self):
        return "PreprocessConfig(mean={0}, std={1}, RGB2BGR={2})".format(
            self.mean_values, self.std_values, self.quant_img_RGB2BGR)
