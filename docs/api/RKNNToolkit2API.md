# RKNNToolkit 2.x API 参数详解

本文档详细说明 **rknn-toolkit2 2.3.2** 各 API 参数的含义与**取值**。

> 文档结构：第 1 节为**参数总览**（总体性表格，含使用标记）；第 2 节起为**每个参数的默认值 + 取值详解**。
> 跨版本对比见 `../quantization/QuantizationSupportMatrix.md`；1.x 详细见 `./RKNNToolkitAPI.md`。

---

## 1. 参数总览（总体性表格）

> ✅ = 项目转换流程已使用；❌ = 未使用（沿用默认值）

### 1.1 `config()` 参数总览（24 个 + kwargs）

| # | 参数 | 默认值 | 含义 | 使用 |
|---|------|--------|------|:---:|
| 1 | `mean_values` | None | 通道均值列表 | ✅ |
| 2 | `std_values` | None | 通道标准差列表 | ✅ |
| 3 | `quantized_dtype` | `w8a8` | 量化数据类型 | ✅ |
| 4 | `quantized_algorithm` | `normal` | 量化算法 | ✅ |
| 5 | `quantized_method` | `channel` | 量化方法 | ❌ |
| 6 | `quantized_hybrid_level` | 0 | 混合量化级别 | ❌ |
| 7 | `target_platform` | None | 目标平台 | ✅ |
| 8 | `quant_img_RGB2BGR` | False | 量化图 BGR→RGB | ✅ |
| 9 | `float_dtype` | `float16` | 非量化数据类型 | ❌ |
| 10 | `optimization_level` | 3 | 优化级别 | ❌ |
| 11 | `custom_string` | None | 自定义字符串 | ❌ |
| 12 | `remove_weight` | False | 去权重从属模型 | ❌ |
| 13 | `compress_weight` | False | 压缩权重 | ❌ |
| 14 | `inputs_yuv_fmt` | None | YUV 预处理 | ❌ |
| 15 | `single_core_mode` | False | 单核模式（仅 rk3588） | ❌ |
| 16 | `dynamic_input` | None | 模拟动态输入 | ❌ |
| 17 | `model_pruning` | False | 模型剪枝 | ❌ |
| 18 | `op_target` | None | 算子运行目标 | ❌ |
| 19 | `quantize_weight` | False | 不量化时量化权重 | ❌ |
| 20 | `remove_reshape` | False | 移除 Reshape | ❌ |
| 21 | `sparse_infer` | False | 稀疏推理 | ❌ |
| 22 | `enable_flash_attention` | False | Flash Attention | ❌ |
| 23 | `auto_hybrid_cos_thresh` | 0.98 | 自动混合 cos 阈值 | ❌ |
| 24 | `auto_hybrid_euc_thresh` | None | 自动混合 euc 阈值 | ❌ |
| — | `**kwargs` | — | 额外透传 | ❌ |

### 1.2 其他 API 参数总览

**`load_onnx()`（5 个）**

| 参数 | 含义 | 使用 |
|------|------|:---:|
| `model` | onnx 路径 | ✅ |
| `inputs` | 输入节点名列表 | ❌ |
| `input_size_list` | 输入 size 列表 | ✅ |
| `input_initial_val` | 输入初值 | ❌ |
| `outputs` | 输出节点名列表 | ❌ |

**`build()`（4 个）**

| 参数 | 默认值 | 含义 | 使用 |
|------|--------|------|:---:|
| `do_quantization` | True | 是否量化 | ✅ |
| `dataset` | None | 量化数据集 txt | ✅ |
| `rknn_batch_size` | None | 推理 batch | ❌ |
| `auto_hybrid` | False | 自动混合量化 | ❌ |

**`init_runtime()`（7 个）**

| 参数 | 默认值 | 含义 | 使用 |
|------|--------|------|:---:|
| `target` | None | 目标平台（None=模拟器） | ✅ |
| `device_id` | None | ADB 设备 id | ✅（板卡 eval） |
| `perf_debug` | False | 性能调试 | ❌ |
| `eval_mem` | False | 内存调试 | ❌ |
| `async_mode` | False | 异步模式 | ❌ |
| `core_mask` | NPU_CORE_AUTO | NPU 核掩码 | ❌ |
| `fallback_prior_device` | "cpu" | 回退优先设备 | ❌ |

**`hybrid_quantization_step1()`（5 个）**

| 参数 | 默认值 | 含义 | 使用 |
|------|--------|------|:---:|
| `dataset` | 'dataset.txt' | 量化数据集 | ✅ |
| `rknn_batch_size` | None | 推理 batch | ❌ |
| `proposal` | False | 是否自动提案 fp16 层 | ✅ |
| `proposal_dataset_size` | 1 | 提案用数据集大小 | ❌ |
| `custom_hybrid` | None | 自定义混合层列表 | ❌ |

**`hybrid_quantization_step2()`（3 个）**

| 参数 | 含义 | 使用 |
|------|------|:---:|
| `model_input` | step1 生成的 .model | ✅ |
| `data_input` | step1 生成的 .data | ✅ |
| `model_quantization_cfg` | 量化 cfg | ✅ |

**`export_rknn()`（1 + kwargs）**

| 参数 | 含义 | 使用 |
|------|------|:---:|
| `export_path` | 导出路径 | ✅ |
| `**kwargs` | 额外参数 | ❌ |

---

## 2. `config()` 参数取值详解（24 个）

### 2.1 `mean_values`
- **默认值**：`None`（全零）
- **含义**：通道均值列表
- **取值**：浮点列表，长度 = 输入通道数

### 2.2 `std_values`
- **默认值**：`None`（全一）
- **含义**：通道标准差列表
- **取值**：浮点列表，长度 = 输入通道数

### 2.3 `quantized_dtype`
- **默认值**：`w8a8`
- **含义**：量化数据类型
- **取值**（官方明确）：
  - `w8a8` —— 权重 int8 + 激活 int8
  - `w8a16` —— 权重 int8 + 激活 **float16**
  - `w16a16i` —— 权重 int16 + 激活 int16（**i = integer 整数**）
  - `w16a16i_dfp` —— 权重/激活 int16（动态定点）
  - `w4a16` —— 权重 **int4** + 激活 **float16**

**原理：权重位宽 vs 激活位宽（且激活有 int / float 之分）**

命名 `w{权重位宽}a{激活位宽}[后缀]`，两者作用完全不同：

| 维度 | 决定什么 | 说明 |
|------|---------|------|
| 权重位宽（w） | **模型体积** | 权重是静态参数（卷积核等），占模型体积 90%+。位宽越低体积越小：fp32→int8 缩 4 倍，int8→int4 再减半 |
| 激活位宽（a） | **推理精度** | 激活是动态中间数据，量化误差会逐层累积。位宽越高误差越小 |

**关键：激活位宽有 int 和 float 两种**，靠后缀区分：

| 命名 | 激活类型 | 说明 |
|------|---------|------|
| `w8a16` / `w4a16` | **float16**（浮点） | 无「i」后缀，激活用浮点，量化误差更小 |
| `w16a16i` | **int16**（整数） | 有「i」后缀，激活用整数 |
| `w16a16i_dfp` | **int16**（动态定点） | `dfp` = dynamic fixed point，见下方详解 |

**选择权衡**：

- `w8a8`：权重激活都 int8，**均衡**（默认，最常用）
- `w4a16`：权重压到 int4（**模型最小**），激活保持 **float16**（保精度）——「只压权重、激活保精度」的极致压缩，适合 LLM / 超大模型
- `w8a16`：权重 int8，激活 **float16** —— 权重常规压缩，激活保精度
- `w16a16i` / `w16a16i_dfp`：全 int16，**精度最高、模型最大**，适合精度敏感场景

**`w16a16i` vs `w16a16i_dfp` —— 动态定点（dfp）是什么**

两者权重/激活都是 int16，区别在量化数学方式，后缀 `dfp` = **dynamic fixed point（动态定点）**：

- `w16a16i`：普通 int16 整数（非对称仿射，**有 zero_point**）
- `w16a16i_dfp`：int16 **动态定点**（dfp，对称，**无 zero_point**）

**动态定点详解**（与 1.x 文档 `./RKNNToolkitAPI.md` 2.4 节一致）：

「动态」相对「静态定点」而言：小数位（scale）**不是全局固定一个**，而是**每个量化单元（粒度由 `quantized_method` 决定，默认 `channel` 逐通道）根据自身数据范围动态确定**，本质是**无 zero_point 的对称量化**：

```
scale_i = max(|该单元数据|) / 2^(bits-1)   # 每个量化单元动态算 scale
q       = round(x / scale_i)                # 量化，无 zero_point
反量化   = q × scale_i
```

不同量化单元的输出范围差异巨大（有的 `[-1,1]`、有的 `[-100,100]`），动态定点让每个单元各算各的小数位，比静态定点精度更高，同时比浮点硬件实现简单。

**实测对比**（rk3576 + yolov5n + kl_divergence）：

| dtype | 体积 | 输出 cos | 掉点层(sc<0.999) |
|-------|------|:---:|:---:|
| `w16a16i`（普通整数） | 4862464 B | 0.99546 | 9 |
| `w16a16i_dfp`（动态定点） | 4862464 B | **0.99953** | 1 |

两者体积相同（都 int16），但 **dfp 精度明显更好**。原因：int16 位宽足够（65536 级），zero_point 的「精确表示 0/最小值」优势在高位宽下不明显，而动态定点逐单元自适应的 scale 更契合 kl_divergence 的分布截断。**用 int16 时优先选 `w16a16i_dfp`**。

> 关键认知：**压缩模型主要靠压权重位宽**（w4a16 的「4」），因为权重占体积大头；激活位宽决定精度损失。且 `w4a16` 的激活是 **float16 而非 int16**——用浮点保激活精度，避免 int 量化的累积误差。

### 2.4 `quantized_algorithm`
- **默认值**：`normal`
- **含义**：量化算法（决定 scale/zero_point 的求解方式）
- **取值**（官方明确）：
  - `normal` —— 常规量化（min/max 统计，最快，精度一般）
  - `kl_divergence` —— KL 散度量化（搜截断阈值使量化前后分布 KL 散度最小，抗离群值）
  - `mmse` —— 最小均方误差量化（最小化量化 MSE，精度最好但内存大易 OOM）
  - `gdq` —— 梯度量化（Adam 迭代最小化量化误差，仅支持 `w4a16`/`w8a16`，且量化方法仅支持 `channel`/`group{SIZE}`）

**详细解释**：

| 算法 | 原理 | 速度 | 精度 | 备注 |
|------|------|------|------|------|
| `normal` | min/max 直接统计量化范围 | 最快 | 一般 | 默认 |
| `kl_divergence` | 尝试多截断阈值取 KL 散度最小（自动舍弃离群值） | 快 | 较好 | 抗长尾分布 |
| `mmse` | 最小化量化前后输出均方误差 | 慢、内存大 | 最好 | 大模型易 OOM |
| `gdq` | 先 min/max 初始化，再 Adam 梯度下降迭代最小化量化误差 | 慢 | 更高 | 仅 w4a16/w8a16 + channel/group |

### 2.5 `quantized_method`
- **默认值**：`channel`
- **含义**：量化方法（量化粒度）
- **取值**（官方明确）：
  - `layer` —— 逐层量化
  - `channel` —— 逐通道量化
  - `group{SIZE}` —— 分组量化，`{SIZE}` 是 32~256 之间 32 的倍数（如 `group32` / `group64`）；**仅在 `w4a16` 下可用**

**原理：量化粒度的粗细**

量化需要为每个「量化单元」计算一组 scale/zero_point。粒度越细，每组数据分布越集中，量化越精确，但 scale 的存储/计算开销越大：

| 粒度 | 共享 scale 的范围 | 精度 | 开销 | 适用 |
|------|------------------|------|------|------|
| `layer` | 整层所有通道共享 1 组 | 最粗 | 最小 | 各通道分布均匀 |
| `channel` | 每个输出通道独立 1 组 | 最细（默认） | 较大 | 各通道分布差异大 |
| `group{SIZE}` | 每 SIZE 个通道共享 1 组 | 折中 | 折中 | 仅 w4a16（配合 gdq） |

> 关键认知：卷积不同输出通道的数值分布通常差异很大（有的通道权重幅值大、有的小），逐通道量化（`channel`）能为每通道独立算 scale，精度显著优于逐层（`layer`），因此是默认值。

### 2.6 `quantized_hybrid_level`
- **默认值**：`0`
- **含义**：混合量化级别（**官方 docstring 无说明**，疑似遗留参数）
- **取值**：整数，其余取值官方未说明；实测 0~4 均不报错、无任何校验（接受但无实际作用）

### 2.7 `target_platform`
- **默认值**：`None`
- **含义**：目标平台
- **取值**（官方明确）：
  `rv1103` / `rv1103b` / `rv1106` / `rv1106b` / `rv1126b` / `rk2118` / `rk3562` / `rk3566` / `rk3568` / `rk3576` / `rk3588`
- 注：项目 `TOOLKIT_PLATFORMS` 额外含 `rk3588s`（官方未列，按 rk3588 对齐）

### 2.8 `quant_img_RGB2BGR`
- **默认值**：`False`
- **含义**：量化图（jpg/jpeg/png/bmp）加载时是否做 RGB→BGR
- **取值**：`True` / `False`

### 2.9 `float_dtype`
- **默认值**：`float16`
- **含义**：非量化数据类型（fp16 模式用）
- **取值**：`float16`（当前仅支持 float16）

### 2.10 `optimization_level`
- **默认值**：`3`
- **含义**：优化级别
- **取值**：`0` / `1` / `2` / `3`
  - `3`：全优化（默认，性能优先）
  - `2`：精度更一致（QAT 建议）
  - `0`：不优化
  - `1`：介于 0 和 2 之间

**原理：图优化 pass 的激进程度**

RKNN 转换时会做一系列**图优化 pass**（算子融合、常量折叠、布局转换、量化优化等）。`optimization_level` 控制启用哪些 pass：

| 级别 | 优化 pass | 效果 | 代价 |
|------|----------|------|------|
| `0` | 最少 | 模型最接近原始结构，精度最接近浮点 | 性能最差 |
| `1` | 部分基础优化 | 折中 | — |
| `2` | 保守优化 | 精度更一致 | 性能略降 |
| `3` | 所有优化（默认） | 性能最好 | 部分激进融合可能引入微小精度损失 |

> 关键认知：官方 QAT 警告明确指出「optimization_level=3 的某些性能优化 pass 会影响精度，如需更一致精度可改为 2」。所以**精度优先选 2，性能优先选 3**。

### 2.11 `custom_string`
- **默认值**：`None`
- **含义**：自定义字符串，写入 rknn 模型，运行时可查询
- **取值**：任意字符串

### 2.12 `remove_weight`
- **默认值**：`False`
- **含义**：生成去掉 conv2d 权重的从属模型
- **取值**：`True` / `False`

### 2.13 `compress_weight`
- **默认值**：`False`
- **含义**：压缩模型权重，减小 rknn 体积
- **取值**：`True` / `False`

**深度解析**：

- **原理**：对权重做**额外压缩**（如量化编码、去重、共享等），在量化（降位宽）基础上进一步减小模型体积。注意它与 `quantized_dtype`（降位宽）是**两回事**——量化是把 fp32 降到 int8/int4，`compress_weight` 是在此基础上再压一道。
- **适用**：对模型体积有极致要求的场景（如刷机包体积受限、存储紧张）。
- **代价**：可能引入解压开销（加载时需解压）或轻微精度损失（**具体压缩算法官方未说明，需实测验证**）。

> 关键认知：压缩体积的**优先级**应是「先降位宽（quantized_dtype），再考虑 compress_weight」——位宽是体积的大头，compress_weight 是锦上添花。

### 2.14 `inputs_yuv_fmt`
- **默认值**：`None`
- **含义**：模型顶部加 YUV 预处理
- **取值**：`None` 或 list（**小写**），如 `["nv12"]` / `["nv21"]`，多输入 `[None, "nv12"]`
- **校准数据**：量化校准 dataset 需 **YUV 三通道 npy**（shape `(1,3,H,W)` NCHW，Y/U/V 各 H×W 全分辨率），非 NV12 半平面；H/W 需可被 4 整除

> ⚠️ 本项目**弃用此参数**：YUV→RGB 改用 RGA `imcvtcolor` 在部署侧完成（模型体积不变），故 `--inputs_yuv_fmt` 已从转换脚本移除。

**深度解析**：

- **原理**：YUV 是相机/视频的**原始颜色格式**（Y 亮度 + U/V 色度，常见 NV12）。常规流程是「CPU 把 YUV 转 RGB → 送 NPU 推理」。开启 `inputs_yuv_fmt` 后，**NPU 直接接收 YUV 数据，在硬件内部做 YUV→RGB 颜色转换**，省去 CPU 上的转换开销，且 YUV 数据体积比 RGB 小（带宽更低）。
- **适用**：视频流 / 相机 / ISP 直出的输入场景（数据本来就是 YUV，绕开 CPU 转换）。
- **代价**：仅对 YUV 输入有效；RGB 输入（如普通图片推理）不适用。实测会在模型顶部插入 yuv2rgb block（Concat + Conv + ConvTranspose，BT601 色彩转换），rk3588 上体积 +3.1%（2921400 → 3010625 B）。

> 关键认知：这是「**把颜色转换从 CPU 搬到 NPU 硬件**」的优化，适用于数据源头就是 YUV 的端侧相机/视频场景。

### 2.15 `single_core_mode`
- **默认值**：`False`
- **含义**：单核模式，可减小 rknn 体积（**仅 rk3588**）
- **取值**：`True` / `False`

**深度解析**：

- **原理**：rk3588 是**三核 NPU**。默认多核模式下，模型需要支持多核并行调度，可能为每个核准备权重副本/额外的调度数据，产生冗余。`single_core_mode=True` 只针对单核优化，省去多核冗余，从而**减小模型体积**。
- **适用**：对 rk3588 模型体积有要求、且能接受单核推理性能的场景。
- **代价**：**牺牲多核并行性能**（推理变慢，只用三核中的一个）。

> 关键认知：这是「**用性能换体积**」的取舍——只对 rk3588 有意义，其他单核 NPU 平台无此冗余。

### 2.16 `dynamic_input`
- **默认值**：`None`
- **含义**：按多组输入 shape 模拟动态输入（实验性）
- **取值**：多维列表，格式 `[[[1,3,224,224],[1,1,224,224],...], ...]`

### 2.17 `model_pruning`
- **默认值**：`False`
- **含义**：模型剪枝，减小模型体积
- **取值**：`True` / `False`

**深度解析**：

- **原理**：剪枝 = 移除模型中「不重要」的参数/结构（如权重接近 0 的卷积核、冗余通道），**物理上缩小模型结构**，从而减小体积。
- **与 `sparse_infer` 的区别**（容易混淆）：
  - `model_pruning`：**物理移除**参数，模型结构真的变小（体积减小）
  - `sparse_infer`：权重**置 0 但保留结构**，模型结构不变（体积不变，只加速计算）
- **适用**：想减小模型体积，且能接受一定精度损失的场景。
- **代价**：剪枝可能损失精度（被移除的参数可能仍承载信息），且剪枝后可能需要微调恢复精度。

> 关键认知：剪枝是「**结构级**」压缩（真变小），稀疏是「**数值级**」优化（值稀疏但结构不变）。两者目标不同，别混淆。

### 2.18 `op_target`
- **默认值**：`None`
- **含义**：指定每个算子的运行目标
- **取值**：字典，格式 `{'111':'cpu', '222':'cpu', ...}`（op id → cpu/npu）

### 2.19 `quantize_weight`
- **默认值**：`False`
- **含义**：`build(do_quantization=False)` 时量化部分权重（**即将废弃**）
- **取值**：`True` / `False`

### 2.20 `remove_reshape`
- **默认值**：`False`
- **含义**：移除输入输出 Reshape，提升性能
- **取值**：`True` / `False`

### 2.21 `sparse_infer`
- **默认值**：`False`
- **含义**：对已稀疏化模型做稀疏推理
- **取值**：`True` / `False`
- **平台限制**：**仅 `rk3576` / `rv1126b` 生效**（rk3588 等平台传 `True` 会抛 `ValueError`）；且要求模型已稀疏化（权重通道数 > 32）

**深度解析**：

- **原理**：稀疏化 = 把权重中接近 0 的值**置为 0**，形成稀疏矩阵（大量 0 值）。稀疏推理 = 利用稀疏性，**稀疏矩阵乘法只计算非零元素，跳过 0 权重的乘加**，从而加速。
- **关键前提**：模型必须「**已经稀疏化**」（权重里已有大量 0）。若模型本身是稠密的，开启 `sparse_infer` 没有加速效果，甚至可能因稀疏编码开销反而变慢。
- **适用**：经过稀疏化训练的模型（权重天然稀疏）。
- **代价**：稀疏编码/解码有额外开销，稠密模型开启可能负优化。

> 关键认知：`sparse_infer` 是「**利用已有稀疏性加速**」的开关，**不负责制造稀疏**（稀疏化是训练阶段的事）。若模型不是稀疏的，开它没用。

### 2.22 `enable_flash_attention`
- **默认值**：`False`
- **含义**：是否启用 Flash Attention
- **取值**：`True` / `False`

### 2.23 `auto_hybrid_cos_thresh`
- **默认值**：`0.98`
- **含义**：自动混合量化的余弦距离阈值
- **取值**：浮点（0~1）

### 2.24 `auto_hybrid_euc_thresh`
- **默认值**：`None`
- **含义**：自动混合量化的欧氏距离阈值
- **取值**：浮点或 `None`（默认不启用）

---

## 3. 其他 API 参数取值详解

### 3.1 `load_onnx()`

| 参数 | 默认值 | 含义 | 取值 |
|------|--------|------|------|
| `model` | — | ONNX 模型路径 | 字符串（路径） |
| `inputs` | None | 指定输入节点 | 字符串列表 |
| `input_size_list` | None | 输入 tensor size | 二维列表 |
| `input_initial_val` | None | 输入初值 | 数值/列表 |
| `outputs` | None | 指定输出节点 | 字符串列表 |

### 3.2 `build()`

| 参数 | 默认值 | 含义 | 取值 |
|------|--------|------|------|
| `do_quantization` | True | 是否量化 | `True` / `False` |
| `dataset` | None | 量化数据集 txt | 字符串（路径） |
| `rknn_batch_size` | None | 推理 batch | 整数 |
| `auto_hybrid` | False | 自动混合量化 | `True` / `False` |

### 3.3 `init_runtime()`

| 参数 | 默认值 | 含义 | 取值 |
|------|--------|------|------|
| `target` | None | 目标平台（None=模拟器） | 平台名或 None |
| `device_id` | None | ADB 设备 id | 字符串 |
| `perf_debug` | False | 性能调试 | `True` / `False` |
| `eval_mem` | False | 内存调试 | `True` / `False` |
| `async_mode` | False | 异步模式 | `True` / `False` |
| `core_mask` | NPU_CORE_AUTO | NPU 核掩码 | `NPU_CORE_AUTO` / `NPU_CORE_0` / ...（完整取值未列） |
| `fallback_prior_device` | "cpu" | 回退优先设备 | `"cpu"` 等（完整取值未列） |

### 3.4 `hybrid_quantization_step1()`

| 参数 | 默认值 | 含义 | 取值 |
|------|--------|------|------|
| `dataset` | 'dataset.txt' | 量化数据集 | 字符串（路径） |
| `rknn_batch_size` | None | 推理 batch | 整数 |
| `proposal` | False | 是否自动提案 fp16 层 | `True` / `False` |
| `proposal_dataset_size` | 1 | 提案用数据集大小 | 整数 |
| `custom_hybrid` | None | 自定义混合层 | `[[input_name, output_name], ...]` |

### 3.5 `hybrid_quantization_step2()`

| 参数 | 默认值 | 含义 | 取值 |
|------|--------|------|------|
| `model_input` | — | step1 生成的 .model | 字符串（路径） |
| `data_input` | — | step1 生成的 .data | 字符串（路径） |
| `model_quantization_cfg` | — | 量化 cfg | 字符串（路径） |

### 3.6 `export_rknn()`

| 参数 | 默认值 | 含义 | 取值 |
|------|--------|------|------|
| `export_path` | — | 导出路径 | 字符串（路径） |
| `**kwargs` | — | 额外参数 | — |

### 3.7 项目混合精度阈值模式参数（非 RKNN 原生 API）

以下为 RKNNToolkit-py 转换流程在 hybrid 阈值模式下自定义的 CLI 参数（非 RKNN 原生 API，仅阈值模式生效）：

| 参数 | 默认值 | 含义 | 取值 |
|------|--------|------|------|
| `hybrid_threshold` | None | 混合精度 cos 阈值，低于该值的层推荐 fp16 | 浮点字符串（如 `0.9995`），None=全自动 |
| `hybrid_fuse_strategy` | `per_layer` | 混合精度融合策略 | `per_layer` / `prefer_fp16` / `prefer_int8` |
| `keep_int8_layers` | `auto` | 强制保持 int8 的层集合 | `auto` / `none` / 层名列表（逗号分隔） |

**`keep_int8_layers` 详解**：

- `auto`（默认）：自动识别「不带 `/` 前缀」的边界层（= 输入节点 + 输出节点，如 `images` / `outputs_int8`），强制它们保持 int8。
- `none`：不强制任何层，边界层也参与 fp16 推荐（输入/输出可能变 fp16）。
- 层名列表：只强制列出的层 int8，如 `images,outputs_int8,615_int8`。

> 目的：约束输入节点 int8，使混合量化模型部署时输入统一按 int8（uint8）喂入、输出按 scale/zero_point 反量化，降低部署难度；int8 与 fp16 层之间的 dequant/quant 转换节点由 RKNN 编译器自动插入，无需手动指定。

---

## 4. 取值待确认清单

以下参数的**具体取值**官方 docstring 未完整列出，需自行实测补全（已记入 `TODO.md`）：

| 参数 | 现状 |
|------|------|
| `quantized_hybrid_level` | 官方无说明，疑似遗留参数 |
| `inputs_yuv_fmt` | 具体 YUV 格式取值未列 |
| `core_mask` | `NPU_CORE_AUTO` 之外的完整取值未列 |
| `fallback_prior_device` | `"cpu"` 之外的完整取值未列 |
| `auto_hybrid_cos_thresh` / `auto_hybrid_euc_thresh` | 精确取值范围未明确（cos 推测 0~1） |
