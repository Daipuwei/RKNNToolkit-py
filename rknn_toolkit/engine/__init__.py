# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : __init__.py
# @Software: PyCharm

from .base_engine import BaseEngine
from .build import ENGINE_REGISTRY, build_engine

# 注意：onnxruntime/rknn 引擎不在此 star import（避免 import engine 时拉起重库），
# 注册由 build_engine 按需惰性完成
