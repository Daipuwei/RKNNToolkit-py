# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : base.py
# @Software: PyCharm

"""
    这是定义 ONNX → RKNN 转换抽象基类的脚本。

    统一转换流程（模板方法）：
        init_engine → config_preprocess → load_model → build → export → analyze

    各 RKNN Toolkit 版本（1.x/2.x/3.x）差异收敛到子类实现：
        1. 前处理 mean/std 由参数显式传入，不再硬编码 model_type 判断；
        2. 产物格式差异（1/2 单文件 .rknn、3 双文件 .rknn + .weight）由 _export 封装；
        3. 版本差异用 hasattr 运行时检测，不写死版本号。
"""

import os

# 量化模式：fp16 不量化 / int8/int16/int4 整型量化 / hybrid 混合精度量化
QUANTIZE_MODE_FP16 = 'fp16'
QUANTIZE_MODE_INT8 = 'int8'
QUANTIZE_MODE_INT16 = 'int16'
QUANTIZE_MODE_INT4 = 'int4'
QUANTIZE_MODE_HYBRID = 'hybrid'
QUANTIZE_MODES = (QUANTIZE_MODE_FP16, QUANTIZE_MODE_INT8, QUANTIZE_MODE_INT16,
                  QUANTIZE_MODE_INT4, QUANTIZE_MODE_HYBRID)


class BaseConverter(object):
    """
    这是 ONNX → RKNN 转换的抽象基类，定义统一转换流程，子类实现版本差异。
    """

    def __init__(self, logger=None):
        """
        这是初始化转换器的函数
        Args:
            logger: 日志类实例，默认为None
        """
        self.logger = logger
        self.engine = None
        self.quantized_algorithm = 'kl_divergence'
        self.quantized_dtype = None
        self.platform = None
        self.quantize_mode = QUANTIZE_MODE_INT8
        self.hybrid_tag = None

    def convert(self, onnx_model_path, model_type, input_shape, platform,
                quantize_mode=QUANTIZE_MODE_INT8, quantized_algorithm='kl_divergence',
                quantized_dtype=None, quantized_dataset_txt_path='./dataset.txt',
                preprocess=None, use_accuracy_analysis=False, use_eval_perf=False,
                use_eval_memory=False, **kwargs):
        """
        这是 ONNX 转 RKNN 的统一入口（模板方法），默认只转换，分析按需开启
        Args:
            onnx_model_path: onnx 模型路径
            model_type: 模型类型（用于按映射表自动获取预处理配置）
            input_shape: 输入 shape，如 (1,3,640,640)
            platform: rknn 目标平台（rv1126/rk3588/RK1828 等）
            quantize_mode: 量化模式，'fp16'（不量化）/ 'int8' / 'int16' / 'int4'（整型量化）/ 'hybrid'（混合精度）
            quantized_algorithm: 量化算法，默认 kl_divergence
            quantized_dtype: 量化数据类型，默认 None（由 quantize_mode + toolkit 版本自动推导）
            quantized_dataset_txt_path: 量化数据集 txt 路径
            preprocess: PreprocessConfig 实例，默认 None（按 model_type 查映射表自动获取）
            use_accuracy_analysis: 是否做精度分析（仅量化模式有意义），默认 False
            use_eval_perf: 是否做时延评估，默认 False
            use_eval_memory: 是否做内存评估，默认 False
            kwargs: 各版本特有参数
        Returns:
            rknn_model_path: 转换产物路径（1/2 为 .rknn，3 为 .rknn 主文件）
        """
        if quantize_mode not in QUANTIZE_MODES:
            raise ValueError("未知的量化模式 '{}'，候选：{}".format(quantize_mode, QUANTIZE_MODES))
        # 记录当前平台 / 精度 / 量化算法 / 量化数据类型，供后续目录隔离与产物命名使用
        self.platform = platform
        self.quantize_mode = quantize_mode
        self.quantized_algorithm = quantized_algorithm
        self.quantized_dtype = quantized_dtype
        # 预处理配置：未显式传入时按 model_type 查映射表
        if preprocess is None:
            from ..preprocess import get_model_preprocess
            preprocess = get_model_preprocess(model_type, channel=input_shape[1])

        self._init_engine()
        # 体积/性能优化类 config 参数（透传给子类，按需传给 RKNN config）
        optimization_config = {
            'compress_weight': kwargs.get('compress_weight', False),
            'model_pruning': kwargs.get('model_pruning', False),
            'single_core_mode': kwargs.get('single_core_mode', False),
            'sparse_infer': kwargs.get('sparse_infer', False),
            'enable_flash_attention': kwargs.get('enable_flash_attention', False),
        }
        self._config_preprocess(preprocess, platform, quantized_algorithm, optimization_config)
        # 进入工作目录：量化中间产物（check*.onnx、日志等）统一落这里，避免散落 CWD
        work_dir = self._get_work_dir(onnx_model_path)
        old_cwd = os.getcwd()
        if work_dir:
            os.makedirs(work_dir, exist_ok=True)
            os.chdir(work_dir)
        try:
            self._load_model(onnx_model_path, input_shape)
            self._build(quantize_mode, quantized_dataset_txt_path, **kwargs)
            rknn_model_path = self._export(onnx_model_path, platform, quantized_algorithm, quantize_mode,
                                           kwargs.get('hybrid_threshold'))
        finally:
            os.chdir(old_cwd)
        self._analyze(onnx_model_path, platform, quantized_algorithm, quantized_dataset_txt_path,
                      quantize_mode=quantize_mode, use_accuracy_analysis=use_accuracy_analysis,
                      use_eval_perf=use_eval_perf, use_eval_memory=use_eval_memory)
        return rknn_model_path

    def _get_work_dir(self, onnx_model_path):
        """
        获取转换工作目录（量化中间产物统一落这里，默认 None 表示不切换 CWD）
        Args:
            onnx_model_path: onnx 模型路径
        Returns:
            工作目录路径或 None
        """
        return None

    def _init_engine(self):
        """初始化 RKNN 引擎（子类实现）"""
        raise NotImplementedError

    def _config_preprocess(self, preprocess, platform, quantized_algorithm, optimization_config=None):
        """配置前处理与平台参数（子类实现，preprocess 为 PreprocessConfig 实例）"""
        raise NotImplementedError

    def _load_model(self, onnx_model_path, input_shape):
        """加载 ONNX 模型（子类实现）"""
        raise NotImplementedError

    def _build(self, quantize_mode, quantized_dataset_txt_path, **kwargs):
        """构建 RKNN 模型（子类实现，按 quantize_mode 分派 fp16/int8/hybrid）"""
        raise NotImplementedError

    def _export(self, onnx_model_path, platform, quantized_algorithm, quantize_mode, hybrid_threshold=None):
        """导出 RKNN 模型，返回产物路径（子类实现，含单/双文件差异）"""
        raise NotImplementedError

    def _analyze(self, onnx_model_path, platform, quantized_algorithm, quantized_dataset_txt_path,
                 quantize_mode=QUANTIZE_MODE_INT8, use_accuracy_analysis=True,
                 use_eval_perf=True, use_eval_memory=True):
        """
        转换后分析：精度诊断（build 后）→ init_runtime → 时延 + 内存
        Args:
            onnx_model_path: onnx 模型路径
            platform: 目标平台
            quantized_algorithm: 量化算法
            quantized_dataset_txt_path: 量化数据集 txt 路径
            quantize_mode: 量化模式
            use_accuracy_analysis: 是否做精度分析
            use_eval_perf: 是否做时延评估
            use_eval_memory: 是否做内存评估
        """
        # 1. 精度分析：build 后即可，无需 init_runtime（仅量化模式有意义）
        if use_accuracy_analysis and quantize_mode in (QUANTIZE_MODE_INT8, QUANTIZE_MODE_INT16,
                                                       QUANTIZE_MODE_INT4, QUANTIZE_MODE_HYBRID):
            if quantized_dataset_txt_path and os.path.exists(quantized_dataset_txt_path):
                self._accuracy_analysis(quantized_dataset_txt_path, platform, onnx_model_path)
            elif self.logger:
                self.logger.warning("量化数据集不存在，跳过精度分析：{}".format(quantized_dataset_txt_path))
        # 2. init_runtime：eval_perf/eval_memory 需连接真实板卡（无板卡时优雅降级）
        if use_eval_perf or use_eval_memory:
            try:
                self._init_runtime(platform)
            except Exception as e:
                if self.logger:
                    self.logger.warning("初始化运行时失败（eval_perf/eval_memory 需连接真实板卡）：{}".format(e))
                return
        # 3. 时延 + 内存
        if use_eval_perf and hasattr(self.engine, 'eval_perf'):
            try:
                self.engine.eval_perf()
            except Exception as e:
                if self.logger:
                    self.logger.warning("eval_perf 需连接真实板卡，跳过：{}".format(e))
        if use_eval_memory and hasattr(self.engine, 'eval_memory'):
            try:
                self.engine.eval_memory()
            except Exception as e:
                if self.logger:
                    self.logger.warning("eval_memory 需连接真实板卡，跳过：{}".format(e))

    def _init_runtime(self, platform):
        """初始化推理运行时（eval_perf/eval_memory 前需要，子类实现）"""
        raise NotImplementedError

    def _accuracy_analysis(self, quantized_dataset_txt_path, platform, onnx_model_path):
        """逐层精度诊断（子类实现，1.x/2.x 的 API 签名有差异）"""
        raise NotImplementedError

    @staticmethod
    def _check_ret(ret, msg):
        """
        检查 RKNN API 返回码，非 0 抛出异常
        Args:
            ret: RKNN API 返回码
            msg: 失败提示信息
        """
        if ret != 0:
            raise RuntimeError(msg)

    def _warn(self, msg):
        """
        记录警告：有 logger 用 logger，否则打印到标准输出
        Args:
            msg: 警告信息
        """
        if self.logger:
            self.logger.warning(msg)
        else:
            print("警告：{}".format(msg))
