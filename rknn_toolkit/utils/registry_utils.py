# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : registry_utils.py
# @Software: PyCharm

"""
    这是定义注册器的脚本（与 TensorRTToolkit-py 的 Registry 保持一致）。
    基于注册器模式提供名称到对象的映射，实现工厂与实现的解耦：
        1. 开闭原则：新增实现只需在模块内注册，工厂无需改动；
        2. 双模式注册：register() 既可作为装饰器使用，也可直接函数调用，支持显式别名；
        3. 重名注册显式抛错（不用 assert，python -O 下同样生效）；
        4. get/keys/unregister/in/len 查询与维护。
"""

from typing import Dict, Optional


class Registry(object):
    """
    这是定义注册器的类，提供名称到对象的映射。
    用法：
        PREPROCESS_REGISTRY = Registry('PREPROCESS')
        @PREPROCESS_REGISTRY.register()          # 装饰器方式注册
        def yolov5(channel): ...
        PREPROCESS_REGISTRY.register(my_func)    # 函数调用方式注册
        PREPROCESS_REGISTRY.register(my_func, name='alias')  # 显式别名
    """

    def __init__(self, name: str, doc: str = None) -> None:
        self._name = name
        self._obj_map: Dict[str, object] = {}
        if doc:
            self.__doc__ = doc

    def _do_register(self, name: str, obj: object) -> None:
        if name in self._obj_map:
            raise KeyError("An object named '{}' was already registered in '{}' registry!"
                           .format(name, self._name))
        self._obj_map[name] = obj

    def register(self, obj: object = None, name: str = None) -> Optional[object]:
        """
        这是注册对象的函数，支持装饰器与函数调用两种方式
        Args:
            obj: 被注册对象（装饰器方式时为 None）
            name: 注册名，缺省取对象的 __name__，可显式指定别名
        Returns:
            被注册对象（装饰器方式返回装饰器）
        """
        if obj is None:
            def deco(func_or_class):
                self._do_register(name or func_or_class.__name__, func_or_class)
                return func_or_class
            return deco
        self._do_register(name or obj.__name__, obj)
        return obj

    def get(self, name: str) -> object:
        """
        这是按名称获取已注册对象的函数
        Args:
            name: 注册名
        Returns:
            已注册对象
        """
        if name not in self._obj_map:
            raise KeyError("No object named '{}' found in '{}' registry!（如该对象已定义，"
                           "请确认其所在模块已被 import）".format(name, self._name))
        return self._obj_map[name]

    def keys(self) -> list:
        """获取全部已注册名称列表"""
        return list(self._obj_map.keys())

    def unregister(self, name: str) -> object:
        """移除已注册对象（名称不存在时抛 KeyError）"""
        return self._obj_map.pop(name)

    def __contains__(self, name: str) -> bool:
        """支持 in 运算"""
        return name in self._obj_map

    def __len__(self) -> int:
        """支持 len 运算"""
        return len(self._obj_map)
