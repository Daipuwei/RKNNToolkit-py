# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : rknn_engine.py
# @Software: PyCharm

"""
    这是定义 RKNN 推理引擎的脚本（对应 DetectionTrackToolkit-py 的 tensorrt 引擎）。

    RKNNEngine：RKNN 推理引擎，加载 .rknn 模型并执行推理。
    rknn(...)：引擎工厂函数，注册进 ENGINE_REGISTRY（注册名 'rknn'）。
"""

from ..base_engine import BaseEngine
from ..build import ENGINE_REGISTRY


class RKNNEngine(BaseEngine):
    """
    这是 RKNN 推理引擎类，负责加载 .rknn 模型并执行推理。
    """

    def __init__(self, logger, engine_model_path, platform=None, device_id=None, **kwargs):
        """
        这是 RKNN 推理引擎的初始化函数
        Args:
            logger: 日志类实例
            engine_model_path: rknn 模型文件路径
            platform: 目标平台，缺省 None（模拟器）
            device_id: 设备 id，缺省 None
            kwargs: 其余参数透传基类注入为属性
        """
        super(RKNNEngine, self).__init__(logger, engine_model_path, **kwargs)

        from rknn.api import RKNN
        self.engine = RKNN(verbose=False)
        ret = self.engine.load_rknn(self.engine_model_path)
        if ret != 0:
            raise RuntimeError("加载 RKNN 模型失败，返回码 {0}".format(ret))
        if platform is None:
            ret = self.engine.init_runtime()
        else:
            ret = self.engine.init_runtime(target=platform, device_id=device_id)
        if ret != 0:
            raise RuntimeError("初始化 RKNN 运行时失败，返回码 {0}".format(ret))
        if self.logger:
            self.logger.info("初始化RKNN推理引擎成功")

    def release(self):
        """释放引擎资源"""
        if self.engine is not None and hasattr(self.engine, 'release'):
            try:
                self.engine.release()
            except Exception:
                pass
        self.engine = None

    def inference(self, input_tensor):
        """
        这是 RKNN 推理引擎的前向推理函数
        Args:
            input_tensor: 输入张量列表
        Returns:
            输出张量列表
        """
        return self.engine.inference(inputs=input_tensor)


@ENGINE_REGISTRY.register()
def rknn(logger, cfg, **kwargs):
    """
    这是初始化 RKNN 推理引擎的工厂函数
    Args:
        logger: 日志类实例
        cfg: 参数配置字典（engine_model_path 必填，platform/device_id 可选）
        kwargs: 自定义参数字典
    Returns:
        RKNNEngine 实例
    """
    platform = kwargs.pop('platform', cfg.get('platform'))
    device_id = kwargs.pop('device_id', cfg.get('device_id'))
    return RKNNEngine(logger, cfg["engine_model_path"],
                      platform=platform, device_id=device_id, **kwargs)
