# RKNNToolkit-py

这是瑞芯微 NPU 的 ONNX → RKNN 转换、推理与模型诊断工具集，支持 RKNN Toolkit
1.x / 2.x。

转换功能支持：

- [x] 量化模式：fp16（不量化）/ int8 / int16 / int4 / hybrid（混合精度）
- [x] 量化算法：normal / kl_divergence / mmse / gdq / moving_average（1.x 专属）
- [x] 量化数据类型：
  - [x] 2.x：w8a8 / w8a16 / w16a16i / w16a16i_dfp / w4a16
  - [x] 1.x：asymmetric_affine-u8 / dynamic_fixed_point-i8 / dynamic_fixed_point-i16
- [x] 参数前置校验（映射表实测兜底）：平台×dtype、算法×dtype、算法×method
- [x] 批量转换脚本：多精度 × 多算法 × 多 dtype 组合一次性生成

推理引擎支持：

- [x] ONNXRuntime
- [x] RKNN

诊断功能支持（6 能力，`use_xxx` 标志位按需开启）：

- [x] 加载诊断（文件完整性 + load_rknn 细化失败原因）
- [x] 量化参数体检（scale/zero_point 异常检查）
- [x] onnx vs rknn 精度漂移对比
- [x] 逐层量化精度诊断（accuracy_analysis）
- [x] 时延 / 内存评估（eval_perf / eval_memory，需连接真实板卡）

---

# TODO

- [ ] 新建 `docs/rknntoolkit3_api.md`（3.x 参数详解，需安装 rknn3-toolkit 后补全）
- [ ] RKNN 3.x 平台 / 算法 / dtype 实测（当前暂与 2.x 对齐）
- [ ] 模型加密集成（`export_encrypted_rknn_model`）
- [ ] 参数优化的精度 / 性能补测（single_core_mode 单核时延、enable_flash_attention 加速，均需板卡）
- [ ] sparse_infer 真实加速效果（需 rk3576 + QAT 稀疏化模型）

---

# 版本更新日志

- **[2026-12-18]**：修复批量转换脚本与文档的若干问题，版本为 `v0.1`；
- **[2026-12-04]**：完成第一个版本，支持RKNN Toolkit 1.x / 2.x的ONNX→RKNN转换（fp16 / int8 / int16 / int4 / hybrid 五种量化模式）、模型诊断与混合精度量化，版本为 `v0.1`；

---

# 教程与文档

- 快速上手（环境安装 → 转换 → 诊断 → 批量转换 → 参数说明）：见 [QuickStart](docs/QuickStart.md)
- 工具脚本详细用法（转换/批量/诊断/混合精度分析，含完整参数表）：见 [tools/README.md](tools/README.md)
- 环境安装（裸机从零）：见 [INSTALL](docs/INSTALL.md)；Docker 容器部署：见 [docker/README.md](docker/README.md)
- 项目架构与扩展指南（转换器/引擎/诊断器 + 注册器 + 即插即用）：见 [ARCHITECTURE](docs/ARCHITECTURE.md)
- 量化支持矩阵（平台×dtype×算法约束 + 参数绑定关系）：见 [QuantizationSupportMatrix](docs/quantization/QuantizationSupportMatrix.md)
- 量化精度对比实测（rk3576，算法×dtype）：见 [QuantizationAccuracy](docs/quantization/QuantizationAccuracy.md)
- 参数优化对比实测（rk3588，体积/性能参数）：见 [ParamOptimization](docs/quantization/ParamOptimization.md)
- RKNN API 参数参考：1.x 见 [RKNNToolkitAPI](docs/api/RKNNToolkitAPI.md)、2.x 见 [RKNNToolkit2API](docs/api/RKNNToolkit2API.md)
