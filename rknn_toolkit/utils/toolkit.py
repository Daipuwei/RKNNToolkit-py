# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : toolkit.py
# @Software: PyCharm

"""
    这是 RKNN Toolkit 版本检测与平台匹配校验的脚本（converter 与 analyzer 共用）。
"""

import re

# RKNN Toolkit 版本 → 支持的目标平台（小写）
TOOLKIT_PLATFORMS = {
    '1': {'rv1126', 'rv1109', 'rk1808', 'rk3399pro'},
    '2': {'rk3588', 'rk3588s', 'rk3576', 'rk3568', 'rk3566', 'rk3562',
          'rv1103', 'rv1106', 'rv1126b'},
    '3': {'rk1820', 'rk1828', 'rk3572'},
}

# 平台 → 支持的 quantized_dtype 集合（实测自 RKNN Toolkit，用于转换前校验，避免走到 RKNN 内部报错）
# Toolkit 2.x 的 quantized_dtype：w8a8 / w8a16 / w16a16i / w16a16i_dfp / w4a16
# Toolkit 1.x 的 quantized_dtype：asymmetric_affine-u8 / dynamic_fixed_point-i8 / dynamic_fixed_point-i16
PLATFORM_DTYPES = {
    # Toolkit 2.x 平台（实测 rknn-toolkit2 2.3.2）
    'rk3588': {'w8a8', 'w16a16i', 'w16a16i_dfp'},
    'rk3588s': {'w8a8', 'w16a16i', 'w16a16i_dfp'},
    'rk3576': {'w8a8', 'w16a16i', 'w16a16i_dfp', 'w4a16'},
    'rk3568': {'w8a8', 'w16a16i', 'w16a16i_dfp'},
    'rk3566': {'w8a8', 'w16a16i', 'w16a16i_dfp'},
    'rk3562': {'w8a8', 'w8a16', 'w16a16i', 'w16a16i_dfp'},
    'rv1103': {'w8a8', 'w16a16i', 'w16a16i_dfp'},
    'rv1106': {'w8a8', 'w16a16i', 'w16a16i_dfp'},
    'rv1126b': {'w8a8', 'w16a16i', 'w16a16i_dfp', 'w4a16'},
    # Toolkit 1.x 平台（实测 rknn-toolkit 1.7.5，三种 dtype 全部支持）
    'rv1126': {'asymmetric_affine-u8', 'dynamic_fixed_point-i8', 'dynamic_fixed_point-i16'},
    'rv1109': {'asymmetric_affine-u8', 'dynamic_fixed_point-i8', 'dynamic_fixed_point-i16'},
    'rk1808': {'asymmetric_affine-u8', 'dynamic_fixed_point-i8', 'dynamic_fixed_point-i16'},
    'rk3399pro': {'asymmetric_affine-u8', 'dynamic_fixed_point-i8', 'dynamic_fixed_point-i16'},
}

# RKNN Toolkit 版本 → 支持的量化算法集合（依据各版本 config() 官方 docstring）
TOOLKIT_ALGORITHMS = {
    '1': {'normal', 'mmse', 'kl_divergence', 'moving_average'},
    '2': {'normal', 'mmse', 'kl_divergence', 'gdq'},
    # 3.x 算法集合暂与 2.x 对齐（未实测 rknn3-toolkit，若不一致请修正）
    '3': {'normal', 'mmse', 'kl_divergence', 'gdq'},
}

# 量化模式 → {toolkit 版本 → 默认 quantized_dtype}
# int8/int16/int4/hybrid 在未显式指定 --quantized_dtype 时，按此表推导默认数据类型。
QUANTIZE_MODE_DTYPE_MAP = {
    'int8': {'1': 'asymmetric_affine-u8', '2': 'w8a8', '3': 'w8a8'},
    'int16': {'1': 'dynamic_fixed_point-i16', '2': 'w16a16i', '3': 'w16a16i'},
    'int4': {'2': 'w4a16', '3': 'w4a16'},   # 1.x 不支持 int4，无默认值
    'hybrid': {'2': 'w8a8', '3': 'w8a8'},   # hybrid 仅 2.x/3.x
}

# 量化算法 → 支持的 quantized_dtype 集合（实测自 RKNN 报错信息）
# 仅列出有 dtype 限制的算法；不在表内的算法视为无 dtype 限制（所有 dtype 均可用）。
ALGORITHM_DTYPES = {
    'gdq': {'w4a16', 'w8a16'},
}


def detect_toolkit_version():
    """
    这是自动检测当前环境 RKNN Toolkit 版本的函数（1/2/3）
    Returns:
        '1' / '2' / '3'
    """
    # pkg_resources 由 setuptools 提供，兼容 Python 3.6+（importlib.metadata 仅 3.8+）
    try:
        import pkg_resources
    except ImportError:
        import importlib.metadata as pkg_resources
    # 按包名检测：3.x → 2.x → 1.x（顺序重要，避免多包共存时误判）
    for pkg, ver in [('rknn3-toolkit', '3'), ('rknn-toolkit2', '2'), ('rknn-toolkit', '1')]:
        try:
            pkg_resources.get_distribution(pkg)
            return ver
        except Exception as e:
            # 仅「包不存在」继续尝试下一个；其他异常（pkg_resources 本身出错）向上抛
            if type(e).__name__ in ('DistributionNotFound', 'PackageNotFoundError'):
                continue
            raise
    raise RuntimeError("未检测到 RKNN Toolkit 包，请先安装 rknn-toolkit / rknn-toolkit2 / rknn3-toolkit")


def normalize_toolkit_version(toolkit_version):
    """
    这是归一化 toolkit 版本号的函数：None→自动检测；'rknn2'/'v2'/'2' → '2'
    Args:
        toolkit_version: 版本号（None 表示自动检测）
    Returns:
        '1' / '2' / '3'
    """
    if toolkit_version is None:
        return detect_toolkit_version()
    v = str(toolkit_version).lower().lstrip('v').replace('rknn', '').replace('_', '').replace('-', '')
    if v not in ('1', '2', '3'):
        raise ValueError("未知的 RKNN Toolkit 版本 '{}'，候选：['1', '2', '3']".format(toolkit_version))
    return v


def check_platform(toolkit_version, platform):
    """
    这是校验目标平台与 toolkit 版本是否匹配的函数（不匹配抛 ValueError）
    Args:
        toolkit_version: RKNN Toolkit 版本（'1'/'2'/'3'）
        platform: 目标平台
    """
    platform_lower = str(platform).lower()
    supported = TOOLKIT_PLATFORMS.get(toolkit_version, set())
    if platform_lower not in supported:
        raise ValueError("平台 '{0}' 与 RKNN Toolkit {1}.x 不匹配，{1}.x 支持的平台：{2}"
                         .format(platform, toolkit_version, sorted(supported)))
    return True


def check_platform_dtype(platform, quantized_dtype):
    """
    这是校验目标平台与量化数据类型是否匹配的函数（不匹配抛 ValueError）
    Args:
        platform: 目标平台
        quantized_dtype: 量化数据类型（如 w8a8 / w4a16 / asymmetric_affine-u8）
    Returns:
        校验通过返回 True
    """
    platform_lower = str(platform).lower()
    supported = PLATFORM_DTYPES.get(platform_lower)
    if supported is None:
        # 未知平台不在映射表内（如 toolkit 3 平台），不前置校验，交给 RKNN 内部兜底
        return True
    if quantized_dtype not in supported:
        raise ValueError("量化数据类型 '{0}' 不被平台 '{1}' 支持，{1} 支持的数据类型：{2}"
                         .format(quantized_dtype, platform, sorted(supported)))
    return True


def check_quantized_algorithm(toolkit_version, quantized_algorithm):
    """
    这是校验量化算法与 toolkit 版本是否匹配的函数（不匹配抛 ValueError）
    Args:
        toolkit_version: RKNN Toolkit 版本（'1'/'2'/'3'）
        quantized_algorithm: 量化算法（如 kl_divergence / normal / mmse / gdq / moving_average）
    Returns:
        校验通过返回 True
    """
    supported = TOOLKIT_ALGORITHMS.get(toolkit_version, set())
    if not supported:
        # 未知版本，不前置校验，交给 RKNN 内部兜底
        return True
    if quantized_algorithm not in supported:
        raise ValueError("量化算法 '{0}' 不被 RKNN Toolkit {1}.x 支持，{1}.x 支持的算法：{2}"
                         .format(quantized_algorithm, toolkit_version, sorted(supported)))
    return True


def check_algorithm_dtype(quantized_algorithm, quantized_dtype):
    """
    这是校验量化算法与量化数据类型是否匹配的函数（不匹配抛 ValueError）
    部分算法（如 gdq）只支持特定 dtype。
    Args:
        quantized_algorithm: 量化算法（如 gdq / normal / mmse / kl_divergence）
        quantized_dtype: 量化数据类型（如 w8a8 / w4a16）
    Returns:
        校验通过返回 True
    """
    supported = ALGORITHM_DTYPES.get(quantized_algorithm)
    if supported is None:
        # 该算法无 dtype 限制
        return True
    if quantized_dtype not in supported:
        raise ValueError("量化算法 '{0}' 仅支持量化数据类型 {1}，不支持 '{2}'"
                         .format(quantized_algorithm, sorted(supported), quantized_dtype))
    return True


def dtype_to_precision(quantized_dtype):
    """
    从 quantized_dtype 解析出「精度模式标签」（int8/int16/int4），取权重位宽。
    用于 hybrid 阈值模式定位对应精度的 error_analysis.txt。
    Args:
        quantized_dtype: 量化数据类型（如 w8a8 / w4a16 / w16a16i / asymmetric_affine-u8）
    Returns:
        精度模式标签字符串（'int8' / 'int16' / 'int4'）
    """
    if not quantized_dtype:
        return 'int8'
    m = re.match(r'w(\d+)a', quantized_dtype)      # 2.x：w8a8 / w4a16 / w16a16i...
    if m:
        return 'int' + m.group(1)
    m = re.search(r'[ui](\d+)$', quantized_dtype)  # 1.x：...-u8 / ...-i8 / ...-i16
    if m:
        return 'int' + m.group(1)
    return 'int8'
