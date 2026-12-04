# -*- coding: utf-8 -*-
# @Time    : 2026/12/02
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : rknn.py
# @Software: PyCharm

"""
    这是 ONNX → RKNN 转换器，整合 RKNN Toolkit 1.x / 2.x / 3.x。

    三个版本 API 差异很小，收敛到一处（用 toolkit_version 判断）：
        1. config 的 quant_img_RGB2BGR：1.x 无，2.x/3.x 有；
        2. hybrid 混合精度量化：仅 2.x 支持（1.x 的 hybrid API 虽存在，但标层功能实测崩溃、
           且仅支持 float32 不支持 float16，详见 _check_hybrid_support）；
        3. accuracy_analysis：1.x 带 calc_qnt_error/dump_file_type 且 inputs 用 txt 路径，
           2.x/3.x 用 image_paths 列表；
        4. 产物格式：1.x/2.x 单文件 .rknn，3.x 双文件 .rknn + .weight。

    1.x（rv1126 / rv1109 / rk1808 / rk3399pro）能力边界：
        - 精度模式：仅「整模型 fp16（do_quantization=False）」或「整模型 int8（do_quantization=True）」
          二选一，无层粒度混合；
        - hybrid 混合量化：不可用（标层崩，仅 float32 无 float16）；
        - 单通道（灰度）输入：量化后模型测试效果差，建议复制灰度到 3 通道规避（见 _config_preprocess）；
        - quantized_dtype：asymmetric_affine-u8 / dynamic_fixed_point-i8 / dynamic_fixed_point-i16。
"""

import os
import re

from rknn.api import RKNN

from .base import (BaseConverter, QUANTIZE_MODE_FP16, QUANTIZE_MODE_INT8, QUANTIZE_MODE_INT16,
                   QUANTIZE_MODE_INT4, QUANTIZE_MODE_HYBRID)
from ..utils.toolkit import (normalize_toolkit_version, check_platform,
                             check_platform_dtype, check_quantized_algorithm,
                             check_algorithm_dtype)


class RKNNConverter(BaseConverter):
    """
    这是 RKNN 转换器（整合 1.x/2.x/3.x，版本差异用 toolkit_version 判断）。

    1.x 能力边界：仅「整模型 fp16 / 整模型 int8」二选一，无层粒度混合（hybrid 不可用，
    见 _check_hybrid_support）；单通道量化效果差（见 _config_preprocess）。
    """

    def __init__(self, toolkit_version=None, logger=None):
        """
        这是初始化转换器的函数
        Args:
            toolkit_version: RKNN Toolkit 版本，'1'/'2'/'3'（或 'rknn1'/'rknn2'/'rknn3'/'v1'/'v2'/'v3'），
                             默认 None = 自动检测当前环境的 rknn 包版本
            logger: 日志类实例，默认为 None
        """
        super(RKNNConverter, self).__init__(logger)
        self.toolkit_version = normalize_toolkit_version(toolkit_version)

    def _init_engine(self):
        self.engine = RKNN(verbose=True)
        if self.logger:
            self.logger.info("初始化 RKNN{} 推理引擎成功".format(self.toolkit_version))

    def _check_platform(self, platform):
        """校验目标平台与 toolkit 版本是否匹配（不匹配抛 ValueError）"""
        check_platform(self.toolkit_version, platform)

    def _config_preprocess(self, preprocess, platform, quantized_algorithm, optimization_config=None):
        self._check_platform(platform)
        # fp16 不量化，无量化数据类型；其余量化模式才推导/校验 dtype
        if self.quantize_mode != QUANTIZE_MODE_FP16:
            if self.quantized_dtype is None:
                self.quantized_dtype = self._resolve_default_dtype()
            # 平台 × 量化数据类型 前置校验（映射表实测，不支持时提前报错，避免走到 RKNN 内部）
            check_platform_dtype(platform, self.quantized_dtype)
            # 量化算法 × toolkit 版本 前置校验
            check_quantized_algorithm(self.toolkit_version, quantized_algorithm)
            # 量化算法 × 量化数据类型 前置校验（如 gdq 仅支持 w4a16/w8a16）
            check_algorithm_dtype(quantized_algorithm, self.quantized_dtype)
        channel = len(preprocess.mean_values)
        # 单通道（灰度）输入的版本差异处理
        if channel == 1:
            if self.toolkit_version == '1':
                # 1.x 虽支持单通道输入，但量化后模型测试效果差，建议用 3 通道（复制灰度到 R/G/B）规避
                self._warn("RKNN Toolkit 1.x 单通道输入量化效果差，建议复制灰度图为 3 通道输入规避")
            # 灰度图无 BGR/RGB 之分，量化图颜色空间转换必须关闭（2.x/3.x 的预防措施）
            preprocess.quant_img_RGB2BGR = False
        config_kwargs = {
            'mean_values': [preprocess.mean_values],
            'std_values': [preprocess.std_values],
            'target_platform': platform,
            'quantized_algorithm': quantized_algorithm,
        }
        # fp16 不量化，不传 quantized_dtype
        if self.quantize_mode != QUANTIZE_MODE_FP16:
            config_kwargs['quantized_dtype'] = self.quantized_dtype
        # quant_img_RGB2BGR 为 2.x/3.x 新增参数，1.x 无
        if self.toolkit_version in ('2', '3'):
            config_kwargs['quant_img_RGB2BGR'] = preprocess.quant_img_RGB2BGR
        # 体积/性能优化类参数（仅传显式开启的；model_pruning 1.x/2.x 均有，其余为 2.x/3.x 专属）
        if optimization_config:
            if optimization_config.get('model_pruning'):
                config_kwargs['model_pruning'] = True
            if self.toolkit_version in ('2', '3'):
                if optimization_config.get('compress_weight'):
                    config_kwargs['compress_weight'] = True
                if optimization_config.get('single_core_mode'):
                    config_kwargs['single_core_mode'] = True
                if optimization_config.get('sparse_infer'):
                    config_kwargs['sparse_infer'] = True
                if optimization_config.get('enable_flash_attention'):
                    config_kwargs['enable_flash_attention'] = True
        self._check_ret(self.engine.config(**config_kwargs), "配置前处理参数失败")

    def _resolve_default_dtype(self):
        """
        根据 quantize_mode 推导默认 quantized_dtype（按 toolkit 版本）
        Returns:
            默认 quantized_dtype 字符串
        """
        from ..utils.toolkit import QUANTIZE_MODE_DTYPE_MAP
        map_by_ver = QUANTIZE_MODE_DTYPE_MAP.get(self.quantize_mode)
        if not map_by_ver:
            # fp16 不量化，无 dtype；其他未知模式不推导
            return None
        dtype = map_by_ver.get(self.toolkit_version)
        if dtype is None:
            raise ValueError(
                "量化模式 '{0}' 在 RKNN Toolkit {1}.x 下无默认量化数据类型，请显式指定 --quantized_dtype"
                .format(self.quantize_mode, self.toolkit_version))
        return dtype

    def _load_model(self, onnx_model_path, input_shape):
        self.onnx_model_path = onnx_model_path
        batch_size, channel, h, w = input_shape
        self._check_ret(
            self.engine.load_onnx(model=onnx_model_path,
                                  input_size_list=[[batch_size, channel, h, w]]),
            "从 {} 加载模型失败".format(onnx_model_path))

    def _build(self, quantize_mode, quantized_dataset_txt_path, **kwargs):
        if quantize_mode == QUANTIZE_MODE_HYBRID:
            self._build_hybrid(quantized_dataset_txt_path, **kwargs)
        elif quantize_mode in (QUANTIZE_MODE_INT8, QUANTIZE_MODE_INT16, QUANTIZE_MODE_INT4):
            # int8/int16/int4 都走整型量化，具体位宽由 config 的 quantized_dtype 决定
            self._check_ret(self.engine.build(do_quantization=True, dataset=quantized_dataset_txt_path),
                            "量化构建失败")
        else:  # fp16
            self._check_ret(self.engine.build(do_quantization=False), "构建失败")

    def _get_work_dir(self, onnx_model_path):
        """
        这是获取模型统一诊断产物根目录的函数：{onnx目录}/{模型名}_output/
        Args:
            onnx_model_path: onnx 模型路径
        Returns:
            统一产物根目录绝对路径
        """
        dir = os.path.dirname(os.path.abspath(onnx_model_path))
        fname = os.path.splitext(os.path.basename(onnx_model_path))[0]
        return os.path.join(dir, fname + '_output')

    def _get_output_dir(self, subdir):
        """
        这是获取模型统一诊断产物目录的函数：{onnx目录}/{模型名}_output/{subdir}
        Args:
            subdir: 子目录名（如 hybrid / snapshot_rk3588）
        Returns:
            统一产物目录绝对路径
        """
        dir = os.path.dirname(os.path.abspath(self.onnx_model_path))
        fname = os.path.splitext(os.path.basename(self.onnx_model_path))[0]
        return os.path.join(dir, fname + '_output', subdir)

    def _get_hybrid_dir(self):
        """
        获取混合量化中间产物目录：{模型名}_output/hybrid_{平台}_{算法}_{数据类型}[_{tag}]/
        tag 取值：
            - auto                  ：全自动模式
            - manual                ：全手动模式
            - {融合策略}_{阈值}      ：阈值模式（如 per_layer_0.9995 / prefer_int8_0.9995）
        按 平台+算法+数据类型+tag 隔离，避免不同模式/策略/阈值/数据类型之间
        .model/.data/.cfg/check*.onnx 互相覆盖。
        """
        tag = getattr(self, 'hybrid_tag', None)
        if tag:
            return self._get_output_dir(
                'hybrid_{0}_{1}_{2}_{3}'.format(self.platform, self.quantized_algorithm,
                                                self.quantized_dtype, tag))
        return self._get_output_dir(
            'hybrid_{0}_{1}_{2}'.format(self.platform, self.quantized_algorithm, self.quantized_dtype))

    def _check_hybrid_support(self):
        """
        检查当前 toolkit 是否支持混合量化（仅 2.x）。

        1.x 的 hybrid API（hybrid_quantization_step1/step2）虽存在，但实测标层功能不可用：
        - 把层写进 customized_quantize_layers 后，step2 在「插入转换层」阶段报
          AttributeError: 'NoneType' object has no attribute 'is_op'；
        - 且标层值只支持 float32（1.x 可视化工具源码硬编码，不支持 float16）；
        - 空 customized_quantize_layers 能跑通，但等价纯 int8，无混合意义。
        故 1.x 的 hybrid 是半成品，此处限制为 2.x。
        """
        if self.toolkit_version != '2':
            raise ValueError("混合精度量化（hybrid）仅 RKNN Toolkit 2.x 支持，当前为 {0}.x"
                             .format(self.toolkit_version))

    def _hybrid_step1(self, quantized_dataset_txt_path, proposal=True):
        """
        这是混合量化第一步的函数：跑校准集生成量化提案与三个中间产物
        （.model / .data / .quantization.cfg），中间产物统一落在 {模型名}_output/hybrid/ 下。
        Args:
            quantized_dataset_txt_path: 量化数据集 txt 路径
            proposal: 是否自动提案 fp16 层（True=全自动；False=后续手动指定）
        Returns:
            quant_cfg_path: 生成的 .quantization.cfg 路径（供人工编辑后喂给 _hybrid_step2）
        """
        self._check_hybrid_support()
        if isinstance(quantized_dataset_txt_path, (tuple, list)):
            quantized_dataset_txt_path = quantized_dataset_txt_path[0]
        hybrid_dir = self._get_hybrid_dir()
        os.makedirs(hybrid_dir, exist_ok=True)
        # step1 生成的中间产物落在 CWD，故 chdir 到 hybrid_dir 执行
        old_cwd = os.getcwd()
        os.chdir(hybrid_dir)
        try:
            self._check_ret(
                self.engine.hybrid_quantization_step1(dataset=quantized_dataset_txt_path, proposal=proposal),
                "hybrid_quantization_step1 failed")
        finally:
            os.chdir(old_cwd)
        fname = os.path.splitext(os.path.basename(self.onnx_model_path))[0]
        return os.path.join(hybrid_dir, fname + '.quantization.cfg')

    def _hybrid_step2(self, quant_cfg_path=None):
        """
        这是混合量化第二步的函数：读量化配置（.quantization.cfg）完成混合量化。
        Args:
            quant_cfg_path: 量化配置路径；None 时用 step1 在 hybrid_dir 生成的默认 cfg
        """
        self._check_hybrid_support()
        fname = os.path.splitext(os.path.basename(self.onnx_model_path))[0]
        hybrid_dir = self._get_hybrid_dir()
        if quant_cfg_path is None:
            quant_cfg_path = os.path.join(hybrid_dir, fname + '.quantization.cfg')
        self._check_ret(
            self.engine.hybrid_quantization_step2(
                model_input=os.path.join(hybrid_dir, fname + '.model'),
                data_input=os.path.join(hybrid_dir, fname + '.data'),
                model_quantization_cfg=quant_cfg_path),
            "hybrid_quantization_step2 failed")

    def _build_hybrid(self, quantized_dataset_txt_path, **kwargs):
        """
        混合精度量化（内部统一入口），三种模式：
            全自动：无 quant_cfg_path 无 hybrid_threshold，step1 proposal=True + step2；
            阈值：传 hybrid_threshold，step1 proposal=False 校准，解析 int8 的 error_analysis.txt
                  推荐 fp16 层，合并进 step1 完整 cfg（保留 quantize_parameters）+ step2；
            全手动：传 quant_cfg_path（完整 cfg），step1 proposal=False 校准 + step2 用指定 cfg。

        每个模式/阈值用独立目录（hybrid_{平台}_{算法}_{模式/阈值}），各自跑 step1，
        避免 .model/.data/.quantization.cfg 互相覆盖。
        """
        self._check_hybrid_support()
        quant_cfg_path = kwargs.get('quant_cfg_path')
        hybrid_threshold = kwargs.get('hybrid_threshold')
        # 先确定模式标识，hybrid 目录据此隔离
        if hybrid_threshold is not None:
            # 阈值模式：目录/命名带上混合精度融合策略，便于区分不同策略产物
            fuse_strategy = kwargs.get('hybrid_fuse_strategy', 'per_layer')
            self.hybrid_tag = '{0}_{1}'.format(fuse_strategy, hybrid_threshold)
        elif quant_cfg_path is not None:
            self.hybrid_tag = 'manual'
        else:
            self.hybrid_tag = 'auto'

        fname = os.path.splitext(os.path.basename(self.onnx_model_path))[0]
        step1_cfg = os.path.join(self._get_hybrid_dir(), fname + '.quantization.cfg')

        if hybrid_threshold is not None or quant_cfg_path is not None:
            # 阈值/手动：step1 只校准（proposal=False）
            self._hybrid_step1(quantized_dataset_txt_path, proposal=False)
        else:
            # 全自动：step1 proposal 生成默认 cfg + .model/.data
            self._hybrid_step1(quantized_dataset_txt_path, proposal=True)

        # 确定最终 cfg
        if hybrid_threshold is not None:
            final_cfg = self._merge_custom_quantize_layers(
                step1_cfg, hybrid_threshold,
                fuse_strategy=kwargs.get('hybrid_fuse_strategy', 'per_layer'),
                keep_int8_layers=kwargs.get('keep_int8_layers', 'auto'))
        elif quant_cfg_path is not None:
            final_cfg = quant_cfg_path
        else:
            final_cfg = step1_cfg
        self._hybrid_step2(final_cfg)

    def _merge_custom_quantize_layers(self, step1_cfg, hybrid_threshold, fuse_strategy='per_layer',
                                      keep_int8_layers='auto'):
        """
        这是阈值模式合并推荐层的函数：解析 int8 的 error_analysis.txt 推荐 fp16 层，
        替换 step1 完整 cfg 的 custom_quantize_layers 段（保留 quantize_parameters）。
        Args:
            step1_cfg: step1 生成的完整 .quantization.cfg 路径
            hybrid_threshold: cos 阈值（字符串，如 '0.999'）
            fuse_strategy: 混合精度融合策略（per_layer / prefer_fp16 / prefer_int8），默认 per_layer
            keep_int8_layers: 强制保持 int8 的层集合（auto/none/层名列表），默认 auto（输入+输出边界层）
        Returns:
            merged_cfg: 合并后的 cfg 路径
        """
        from ..analyzer.hybrid_layers import parse_error_analysis, recommend_fp16_layers
        from ..utils.toolkit import dtype_to_precision
        cos_threshold = float(hybrid_threshold)
        # hybrid 阈值分层依赖「量化部分」的逐层精度分析；精度模式由 dtype 决定（w8a8→int8, w4a16→int4, w16a16i→int16）
        precision = dtype_to_precision(self.quantized_dtype)
        error_txt = os.path.join(
            self._get_output_dir('snapshot_{0}_{1}_{2}_{3}'.format(
                self.platform, precision, self.quantized_algorithm, self.quantized_dtype)),
            'error_analysis.txt')
        if not os.path.exists(error_txt):
            raise RuntimeError(
                "混合精度阈值模式需要 {0} 的逐层精度分析结果，请先跑 {0} + accuracy_analysis：{1}"
                .format(precision, error_txt))
        layers = parse_error_analysis(error_txt)
        recommended = recommend_fp16_layers(layers, cos_threshold, fuse_strategy=fuse_strategy,
                                            keep_int8_layers=keep_int8_layers)
        names = [name for name, cos, euc in recommended]
        if self.logger:
            self.logger.info("混合精度阈值 {}（融合策略 {}）：推荐 {} 层保持 fp16".format(
                hybrid_threshold, fuse_strategy, len(names)))

        with open(step1_cfg, 'r', encoding='utf-8') as f:
            content = f.read()
        # 构造 custom_quantize_layers 段（step1 proposal=False 时该段为 custom_quantize_layers: {}）
        block = ['custom_quantize_layers:']
        for n in names:
            block.append('    {0}: float16'.format(n))
        custom_block = '\n'.join(block)
        new_content = re.sub(r'^custom_quantize_layers:.*$', custom_block,
                             content, count=1, flags=re.MULTILINE)
        # 写回合并后的 cfg（按阈值命名，避免不同阈值互相覆盖）
        fname = os.path.splitext(os.path.basename(self.onnx_model_path))[0]
        merged_cfg = os.path.join(self._get_hybrid_dir(),
                                  '{0}_{1}.cfg'.format(fname, hybrid_threshold))
        with open(merged_cfg, 'w', encoding='utf-8') as f:
            f.write(new_content)
        return merged_cfg

    def _export(self, onnx_model_path, platform, quantized_algorithm, quantize_mode, hybrid_threshold=None):
        dir, onnx_model_name = os.path.split(onnx_model_path)
        fname, ext = os.path.splitext(onnx_model_name)
        fname = fname.lower()
        if fname.endswith('_rknn'):
            fname = fname.replace('_rknn', '')
        # 产物名统一格式：{模型名}_{量化精度}[_{量化算法}][_{量化数据类型}][_{阈值标识}]_{平台}.rknn
        if quantize_mode == QUANTIZE_MODE_FP16:
            name = "{0}_fp16_{1}.rknn".format(fname, platform)
        elif quantize_mode == QUANTIZE_MODE_HYBRID:
            # 命名标识优先取 _build_hybrid 里设置的 hybrid_tag（auto/阈值/manual），
            # 兜底用传入的 hybrid_threshold（未走 _build_hybrid 时）
            tag = getattr(self, 'hybrid_tag', None)
            if tag is None:
                tag = hybrid_threshold
            tag_str = "_{0}".format(tag) if tag else ""
            name = "{0}_hybrid_{1}_{2}{3}_{4}.rknn".format(
                fname, quantized_algorithm, self.quantized_dtype, tag_str, platform)
        else:  # int8 / int16 / int4：精度标签直接用 quantize_mode
            name = "{0}_{1}_{2}_{3}_{4}.rknn".format(
                fname, quantize_mode, quantized_algorithm, self.quantized_dtype, platform)
        rknn_model_path = os.path.join(dir, name)
        self._check_ret(self.engine.export_rknn(rknn_model_path), "保存模型失败")
        # 3.x 为双文件产物（.rknn + .weight），提示两者需一起部署
        if self.toolkit_version == '3':
            if self.logger:
                self.logger.info("RKNN3 为双文件产物，.rknn 与 .weight 需一起部署")
        return rknn_model_path

    def _init_runtime(self, platform):
        """初始化推理运行时（eval_perf/eval_memory 需连接真实板卡，用 target）"""
        if platform is None:
            ret = self.engine.init_runtime()
        else:
            ret = self.engine.init_runtime(target=platform)
        self._check_ret(ret, "初始化推理运行时失败")

    def _accuracy_analysis(self, quantized_dataset_txt_path, platform, onnx_model_path):
        image_paths = []
        dir, _ = os.path.split(quantized_dataset_txt_path)
        with open(quantized_dataset_txt_path, 'r') as f:
            for line in f:
                p = line.strip()
                if p:
                    image_paths.append(p)
                break
        output_dir = self._get_output_dir(
            'snapshot_{0}_{1}_{2}_{3}'.format(platform, self.quantize_mode,
                                              self.quantized_algorithm, self.quantized_dtype))
        # 清理旧的精度分析结果（RKNN accuracy_analysis 遇已存在文件会报错）
        if os.path.exists(output_dir):
            import shutil
            shutil.rmtree(output_dir)
        os.makedirs(output_dir, exist_ok=True)
        if self.toolkit_version == '1':
            # 1.x：inputs 用 txt 路径，带 calc_qnt_error/dump_file_type
            txt = os.path.join(output_dir, 'accuracy_analysis.txt')
            with open(txt, 'w') as g:
                if image_paths:
                    g.write(image_paths[0])
            try:
                self._check_ret(self.engine.accuracy_analysis(inputs=txt, output_dir=output_dir,
                                                              calc_qnt_error=True, dump_file_type='tensor'),
                                "accuracy_analysis failed")
            except RuntimeError as e:
                # RKNN 1.x 的 accuracy_analysis 存在重复写 individual_qnt 文件的 bug
                # （某些层如 Sigmoid 被处理两次），优雅降级：精度分析可能不完整但不中断
                msg = "toolkit 1.x 的 accuracy_analysis 存在重复写文件问题，精度分析可能不完整：{}".format(e)
                if self.logger:
                    self.logger.warning(msg)
                else:
                    print("警告：{}".format(msg))
        else:
            # 2.x/3.x：inputs 用 image_paths 列表，calc_qnt_error/dump_file_type 已废弃
            self._check_ret(self.engine.accuracy_analysis(inputs=image_paths, output_dir=output_dir),
                            "accuracy_analysis failed")
