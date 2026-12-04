# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : __init__.py
# @Software: PyCharm

from .registry_utils import Registry
from .toolkit import (TOOLKIT_PLATFORMS, PLATFORM_DTYPES, TOOLKIT_ALGORITHMS,
                      QUANTIZE_MODE_DTYPE_MAP, ALGORITHM_DTYPES, detect_toolkit_version,
                      normalize_toolkit_version, check_platform,
                      check_platform_dtype, check_quantized_algorithm,
                      check_algorithm_dtype, dtype_to_precision)

__all__ = ['Registry', 'TOOLKIT_PLATFORMS', 'PLATFORM_DTYPES', 'TOOLKIT_ALGORITHMS',
           'QUANTIZE_MODE_DTYPE_MAP', 'ALGORITHM_DTYPES', 'detect_toolkit_version',
           'normalize_toolkit_version', 'check_platform', 'check_platform_dtype',
           'check_quantized_algorithm', 'check_algorithm_dtype', 'dtype_to_precision']
