# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : build.py
# @Software: PyCharm

"""
    这是定义推理引擎注册创建函数的脚本（参考 DetectionTrackToolkit-py）。

    1. ENGINE_REGISTRY：推理引擎注册器，各引擎工厂函数（如 onnxruntime、rknn）
       通过装饰器注册，注册名即工厂函数名；
    2. _LAZY_ENGINE_MODULES：引擎目录下可惰性导入的子包白名单（动态发现）；
    3. build_engine(logger, cfg, registry=None, **kwargs)：引擎构建入口，
       cfg 必须含 engine_type 键，未注册时按白名单惰性导入触发注册。
"""

import importlib
import os
import pkgutil
from typing import Any, Dict, Optional

from ..utils import Registry

ENGINE_REGISTRY: Registry = Registry(
    "ENGINE",
    doc="这是推理引擎类的注册器，用于自动生成不同推理引擎类，例如 onnxruntime、rknn")

# 引擎目录下的可用子包（白名单）：build_engine 惰性注册时只允许导入这些模块，
# 避免 import engine 时拉起 onnxruntime/rknn 等重库。
_ENGINE_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_NON_ENGINE_PACKAGES = frozenset()
_LAZY_ENGINE_MODULES = {m.name for m in pkgutil.iter_modules([_ENGINE_PACKAGE_DIR])
                        if m.ispkg and m.name not in _NON_ENGINE_PACKAGES}

# 注册名 → 引擎包名的显式映射（包名与注册名不一致时登记）
_ENGINE_MODULE_MAP: Dict[str, str] = {}


def build_engine(logger: Any, cfg: Dict[str, Any],
                 registry: Optional[Registry] = None, **kwargs: Any) -> Any:
    """
    这是初始化推理引擎的函数
    Args:
        logger: 日志类实例
        cfg: 参数配置字典（engine_type 必填；engine_model_path 等其余键由引擎工厂消费）
        registry: 引擎注册器，缺省使用模块级 ENGINE_REGISTRY
        kwargs: 自定义参数字典（透传给引擎工厂）
    Returns:
        推理引擎类实例
    """
    registry = ENGINE_REGISTRY if registry is None else registry
    engine_type = cfg.get("engine_type")
    if engine_type is None:
        raise ValueError("配置中缺少 engine_type 键，可用引擎：{0}"
                         .format(_available_engines(registry)))
    engine_type = str(engine_type).lower()
    # 未注册时按白名单惰性导入对应引擎包触发注册
    if engine_type not in registry:
        module_name = _ENGINE_MODULE_MAP.get(engine_type, engine_type)
        if module_name in _LAZY_ENGINE_MODULES:
            importlib.import_module("." + module_name, __package__)
    if engine_type not in registry:
        raise ValueError("未知的引擎类型 '{0}'，可用引擎：{1}"
                         .format(engine_type, _available_engines(registry)))
    return registry.get(engine_type)(logger, cfg, **kwargs)


def _available_engines(registry: Registry):
    """计算可用引擎列表"""
    return sorted(set(registry.keys()) | _LAZY_ENGINE_MODULES | set(_ENGINE_MODULE_MAP))
