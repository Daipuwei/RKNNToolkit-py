# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : loader.py
# @Software: PyCharm

"""
    这是 RKNN 模型加载诊断的脚本（对官方 load_rknn 只返回错误码的补充）。

    诊断维度：
        1. 文件存在性（.rknn 是否存在）；
        2. 双文件完整性（RKNN3 的 .rknn + .weight 是否齐全）；
        3. load_rknn 具体失败原因（返回码 + 错误信息）；
        4. init_runtime 失败诊断。
"""

import os


class RKNNModelLoader(object):
    """
    这是 RKNN 模型加载诊断器，负责加载 .rknn 并细化诊断失败原因。
    """

    def __init__(self, logger=None):
        self.logger = logger
        self.engine = None

    def check_file(self, rknn_model_path):
        """
        这是检查模型文件存在性与完整性的函数
        Args:
            rknn_model_path: rknn 模型路径
        Returns:
            (ok, error)：ok 是否通过，error 失败原因（None 表示通过）
        """
        if not os.path.exists(rknn_model_path):
            return False, "模型文件不存在：{}".format(rknn_model_path)
        # 注：RKNN3 双文件（.rknn + .weight）缺 .weight 无法从文件系统可靠判断
        # （单/双文件产物无法区分），交由 load_rknn 阶段兜底报错。
        return True, None

    def load(self, rknn_model_path, platform=None, device_id=None, init_runtime=False, mode='simulator'):
        """
        这是加载 RKNN 模型并做加载诊断的函数
        Args:
            rknn_model_path: rknn 模型路径
            platform: 目标平台，默认 None（board 形态必填）
            device_id: 设备 id，默认 None
            init_runtime: 是否初始化运行时（做运行时诊断），默认 False
            mode: 运行形态，'simulator'（模拟器，默认）/ 'board'（板卡）
        Returns:
            report: 诊断报告字典，含 file_ok/load_ok/init_ok/error 等
        """
        report = {
            'path': rknn_model_path,
            'file_ok': False,
            'load_ok': False,
            'init_ok': None,
            'error': None,
        }
        # 1. 文件存在性与完整性
        file_ok, file_error = self.check_file(rknn_model_path)
        report['file_ok'] = file_ok
        if not file_ok:
            report['error'] = file_error
            return report

        # 2. 加载模型（真实 load_rknn，捕获返回码 + 错误）
        try:
            from rknn.api import RKNN
            self.engine = RKNN(verbose=False)
            ret = self.engine.load_rknn(rknn_model_path)
            if ret != 0:
                report['error'] = "load_rknn 失败，返回码 {}（可能版本不匹配或文件损坏）".format(ret)
                return report
            report['load_ok'] = True
        except ImportError:
            report['error'] = "当前环境未安装 RKNN Toolkit（缺少 rknn 包）"
            return report
        except Exception as e:
            report['error'] = "load_rknn 抛异常：{}".format(e)
            return report

        # 3. 运行时初始化诊断（可选）
        if init_runtime:
            if mode == 'board' and platform is None:
                report['init_ok'] = False
                report['error'] = "板卡形态（--mode board）需要指定 --platform"
                return report
            try:
                if mode == 'board':
                    # 板卡形态：连接真实板卡（eval_perf/eval_memory 必须）
                    ret = self.engine.init_runtime(target=platform, device_id=device_id)
                else:
                    # 模拟器形态：PC 上运行，不带 target
                    ret = self.engine.init_runtime()
                report['init_ok'] = (ret == 0)
                if ret != 0:
                    report['error'] = "init_runtime 失败，返回码 {}".format(ret)
            except Exception as e:
                report['init_ok'] = False
                report['error'] = "init_runtime 抛异常：{}".format(e)

        return report

    def release(self):
        """释放引擎资源"""
        if self.engine is not None and hasattr(self.engine, 'release'):
            try:
                self.engine.release()
            except Exception:
                pass
        self.engine = None
