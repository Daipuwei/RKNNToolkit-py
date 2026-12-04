# RKNNToolkit 1.7.5 API 参数详解

本文档详细说明 **rknn-toolkit 1.7.5** 各 API 参数的含义与**取值**。

> 文档结构：第 1 节为**参数总览**（总体性表格，含使用标记）；第 2 节起为**每个参数的默认值 + 取值详解**。
> 跨版本对比见 `../quantization/QuantizationSupportMatrix.md`；2.x 详细见 `./RKNNToolkit2API.md`。

---

## 1. 参数总览（总体性表格）

> ✅ = 项目转换流程已使用；❌ = 未使用（沿用默认值）

### 1.1 `config()` 参数总览（26 个）

| # | 参数 | 默认值 | 含义 | 使用 |
|---|------|--------|------|:---:|
| 1 | `batch_size` | 100 | 量化输入 batch | ❌ |
| 2 | `dtype` | `float32` | 数据类型 | ❌ |
| 3 | `epochs` | -1 | 量化 epochs | ❌ |
| 4 | `quantized_dtype` | `asymmetric_affine-u8` | 量化数据类型 | ✅ |
| 5 | `quantized_moving_alpha` | 0.01 | 滑动平均 alpha | ❌ |
| 6 | `quantized_algorithm` | `normal` | 量化算法 | ✅ |
| 7 | `quantized_divergence_nbins` | 1024 | KL 散度 bins | ❌ |
| 8 | `mmse_epoch` | 3 | mmse epochs | ❌ |
| 9 | `reorder_channel` | None | 重排通道 | ❌ |
| 10 | `need_horizontal_merge` | False | 水平层合并 | ❌ |
| 11 | `deconv_merge` | True | deconv 合并 | ❌ |
| 12 | `conv_mul_merge` | True | conv-mul 合并 | ❌ |
| 13 | `quantized_hybrid` | False | 混合量化（旧版） | ❌ |
| 14 | `output_optimize` | 0 | 输出耗时优化 | ❌ |
| 15 | `remove_tensorflow_output_permute` | False | 移除 TF 输出 permute | ❌ |
| 16 | `optimization_level` | 3 | 优化级别 | ❌ |
| 17 | `target_platform` | None | 目标平台 | ✅ |
| 18 | `mean_values` | None | 通道均值 | ✅ |
| 19 | `std_values` | None | 通道标准差 | ✅ |
| 20 | `channel_mean_value` | None | 通道均值 | ❌ |
| 21 | `force_builtin_perm` | False | 强制 NCHW→NHWC | ❌ |
| 22 | `do_sparse_network` | True | 稀疏网络 | ❌ |
| 23 | `merge_dequant_layer_and_output_node` | False | 合并 dequant 与输出 | ❌ |
| 24 | `quantize_input_node` | False | 量化输入节点 | ❌ |
| 25 | `inputs_scale_range` | None | 输入 scale 范围 | ❌ |
| 26 | `model_pruning` | False | 模型剪枝 | ❌ |

### 1.2 其他 API 参数总览

**`load_onnx()`（4 个）**

| 参数 | 含义 | 使用 |
|------|------|:---:|
| `model` | onnx 路径 | ✅ |
| `inputs` | 指定输入节点 | ❌ |
| `input_size_list` | 输入 size 列表 | ✅ |
| `outputs` | 指定输出节点 | ❌ |

**`build()`（4 个）**

| 参数 | 默认值 | 含义 | 使用 |
|------|--------|------|:---:|
| `do_quantization` | True | 是否量化 | ✅ |
| `dataset` | 'dataset.txt' | 量化数据集 | ✅ |
| `pre_compile` | False | 预编译 | ❌ |
| `rknn_batch_size` | -1 | 推理 batch | ❌ |

**`init_runtime()`（7 个）**

| 参数 | 默认值 | 含义 | 使用 |
|------|--------|------|:---:|
| `target` | None | 目标平台 | ✅ |
| `target_sub_class` | None | 目标子类 | ❌ |
| `device_id` | None | ADB 设备 id | ✅（板卡 eval） |
| `perf_debug` | False | 性能调试 | ❌ |
| `eval_mem` | False | 内存调试 | ❌ |
| `async_mode` | False | 异步模式 | ❌ |
| `rknn2precompile` | False | 转预编译 | ❌ |

**`hybrid_quantization_step1()`（1 个）**

| 参数 | 含义 | 使用 |
|------|------|:---:|
| `dataset` | 量化数据集 | ✅ |

**`hybrid_quantization_step2()`（6 个）**

| 参数 | 含义 | 使用 |
|------|------|:---:|
| `model_input` | step1 生成的 .model | ✅ |
| `data_input` | step1 生成的 .data | ✅ |
| `model_quantization_cfg` | 量化 cfg | ✅ |
| `dataset` | 量化数据集 | ❌ |
| `rknn_batch_size` | 推理 batch | ❌ |
| `pre_compile` | 预编译 | ❌ |

**`export_rknn()`（1 个）**

| 参数 | 含义 | 使用 |
|------|------|:---:|
| `export_path` | 导出路径 | ✅ |

---

## 2. `config()` 参数取值详解（26 个）

### 2.1 `batch_size`
- **默认值**：`100`
- **含义**：量化时输入的 batch 大小
- **取值**：正整数

### 2.2 `dtype`
- **默认值**：`float32`
- **含义**：数据类型
- **取值**：官方 docstring 仅写「Data type」，未列枚举。二进制出现 `float32` / `float16` / `uint8`，推测含 `float32` / `float16` / `uint8` / `int8` 等（**官方未明确**）

### 2.3 `epochs`
- **默认值**：`-1`
- **含义**：量化 epochs（迭代轮数）
- **取值**：整数，`-1` 表示自动

### 2.4 `quantized_dtype`
- **默认值**：`asymmetric_affine-u8`
- **含义**：量化数据类型
- **取值**（官方明确）：
  - `asymmetric_affine-u8` —— 非对称仿射 uint8 量化
  - `dynamic_fixed_point-i8` —— 8bit 动态定点
  - `dynamic_fixed_point-i16` —— 16bit 动态定点

**原理：非对称仿射 vs 动态定点**

1.x 的 `quantized_dtype` 命名不是「权重/激活位宽」，而是「量化数学方式 + 位宽」，两类：

| 方式 | 数学公式 | 参数 | 特点 |
|------|---------|------|------|
| 非对称仿射（asymmetric affine） | `q = round(x/scale) + zero_point` | scale + zero_point | 有零点偏移，能精确表示 0 和数据最小值 |
| 动态定点（dynamic fixed point） | `q = round(x · 2^frac)` | scale（=2^-frac） | 无 zero_point，实现更简单 |

**关键区别——zero_point（零点偏移）**：

- **非对称仿射**（默认）：`zero_point` 让量化能适配**非对称分布**。例如 ReLU 输出范围是 `[0, 6]`（非 `[-3, 3]`），没有 zero_point 的对称量化会浪费一半表示范围；有 zero_point 就能把 `[0, 6]` 精确映射到 `[0, 255]`。
- **动态定点**：假设数据关于 0 对称，**每层根据数据范围动态确定小数位**（scale），无 zero_point。适合对称分布（如 tanh 输出 `[-1, 1]`）。

**动态定点详解——「动态」二字的含义**

「定点」指小数点位置固定、用整数表示小数（区别于浮点用指数让小数点浮动）；「动态」指这个小数的位置（scale）**不是全局固定一个，而是每一层根据自身数据范围动态确定**：

```
scale_i = max(|该层数据|) / 2^(bits-1)              # 每层动态算 scale
q       = round(x / scale_i) = round(x · 2^frac_i)   # 量化，无 zero_point
反量化   = q × scale_i
```

对比三种数值表示：

| 方式 | 小数点位置 | 特点 |
|------|-----------|------|
| 浮点 float32 | 浮动（指数动态） | 范围大，硬件复杂 |
| 静态定点 | 全局固定一个 | 简单，但各层数据范围差异大时精度差 |
| **动态定点** | **每层动态计算** | 每层自适应 scale，实现仍简单（整数运算） |

**核心**：不同层输出范围差异巨大（有的 `[-1,1]`、有的 `[-100,100]`）。静态定点只能取一个折中的小数位，范围小的层浪费精度、范围大的层可能溢出；动态定点让每层各算各的小数位，兼顾精度与简单实现。

**位宽区别**：`i8` 是 8bit（精度一般、体积小），`i16` 是 16bit（精度高、体积大）。

**对称 vs 非对称——术语对照与完整对比**

上文两种方式，本质就是量化里的「对称量化 vs 非对称量化」：

| 术语 | 量化方式 |
|------|---------|
| 非对称仿射（asymmetric affine） | 非对称量化（**有 zero_point**） |
| 动态定点（dynamic fixed point） | 对称量化（**无 zero_point**） |

| 维度 | 对称（动态定点） | 非对称（仿射） |
|------|----------------|---------------|
| zero_point | 无 | 有 |
| 公式 | `q = round(x/scale)` | `q = round(x/scale) + zp` |
| 0 的映射 | `0 → 0` | `0 → zero_point` |
| 假设分布 | 关于 0 对称 `[-a, a]` | 任意 `[min, max]` |
| 实现 | 简单（省 zp 加减） | 多一次 zp 偏移 |
| 适用 | tanh `[-1,1]`、正态分布 | ReLU `[0,6]`、偏置分布 |

**一个反直觉的实测结论**（rk3576 + yolov5n，见 `../quantization/QuantizationAccuracy.md`）：

直觉上非对称能适配非对称分布应更准，但 int16 下对称的 `w16a16i_dfp`（2.x 对应 1.x 的动态定点）反而更优（输出 cos 0.99953 vs 0.99546）。原因是 int16 位宽足够（65536 级），非对称「精确表示 0/最小值」的优势被稀释，而对称的 scale 逐单元自适应、误差项更少。**低位宽（int8/int4）非对称通常更稳，高位宽（int16）对称可能更优，不能一概而论。**

> 关键认知：**非对称仿射（默认）更通用**，能适配 ReLU 这类非对称激活输出；动态定点更适合对称分布的数据。

### 2.5 `quantized_moving_alpha`
- **默认值**：`0.01`
- **含义**：滑动平均 alpha（配合 moving_average 算法）
- **取值**：浮点（0~1），**官方未说明**

### 2.6 `quantized_algorithm`
- **默认值**：`normal`
- **含义**：量化算法（决定 scale/zero_point 的求解方式）
- **取值**（官方明确）：
  - `normal` —— 常规量化（min/max 统计，最快，精度一般）
  - `kl_divergence` —— KL 散度量化（搜截断阈值使量化前后分布 KL 散度最小，抗离群值）
  - `mmse` —— 最小均方误差量化（最小化量化 MSE，精度最好但内存大易 OOM）
  - `moving_average` —— 滑动平均（配合 quantized_moving_alpha）

**详细解释**：

| 算法 | 原理 | 速度 | 精度 | 备注 |
|------|------|------|------|------|
| `normal` | min/max 直接统计量化范围 | 最快 | 一般 | 默认 |
| `kl_divergence` | 尝试多截断阈值取 KL 散度最小（自动舍弃离群值） | 快 | 较好 | 抗长尾分布 |
| `mmse` | 最小化量化前后输出均方误差 | 慢、内存大 | 最好 | 大模型易 OOM |
| `moving_average` | 滑动平均更新量化参数 | 快 | 一般 | 1.x 专属 |

### 2.7 `quantized_divergence_nbins`
- **默认值**：`1024`
- **含义**：KL 散度算法的直方图 bins 数
- **取值**：正整数

### 2.8 `mmse_epoch`
- **默认值**：`3`
- **含义**：mmse 算法的 epochs
- **取值**：正整数

### 2.9 `reorder_channel`
- **默认值**：`None`
- **含义**：重排通道（二进制提示「reorder_channel list size」，为列表）
- **取值**：通道索引列表，**官方未说明**

### 2.10 `need_horizontal_merge`
- **默认值**：`False`
- **含义**：是否合并水平层（inception 类模型可优化性能）
- **取值**：`True` / `False`

### 2.11 `deconv_merge`
- **默认值**：`True`
- **含义**：deconv 与 bn 或 bn+scale 合并
- **取值**：`True` / `False`

### 2.12 `conv_mul_merge`
- **默认值**：`True`
- **含义**：conv 与 mul 合并
- **取值**：`True` / `False`

### 2.13 `quantized_hybrid`
- **默认值**：`False`
- **含义**：混合量化（旧版开关，1.x 的混合量化方式）
- **取值**：`True` / `False`

### 2.14 `output_optimize`
- **默认值**：`0`
- **含义**：优化输出耗时
- **取值**：整数，**官方未说明**（0=关闭）

### 2.15 `remove_tensorflow_output_permute`
- **默认值**：`False`
- **含义**：禁用 TensorFlow 模型输出 permute，保持 NCHW 输出格式
- **取值**：`True` / `False`

### 2.16 `optimization_level`
- **默认值**：`3`
- **含义**：优化级别
- **取值**（二进制明确）：`0` / `1` / `2` / `3`
  - `3`：全优化（默认，性能优先）
  - `2`：精度更一致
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

> 关键认知：**精度优先选 2，性能优先选 3**（默认）。

### 2.17 `target_platform`
- **默认值**：`None`（默认 rk1808）
- **含义**：目标平台
- **取值**（官方明确）：`rk1808` / `rk3399pro` / `rv1109` / `rv1126`

### 2.18 `mean_values`
- **默认值**：`None`
- **含义**：通道均值列表
- **取值**：浮点列表，长度 = 输入通道数

### 2.19 `std_values`
- **默认值**：`None`
- **含义**：通道标准差列表
- **取值**：浮点列表，长度 = 输入通道数

### 2.20 `channel_mean_value`
- **默认值**：`None`
- **含义**：通道均值
- **取值**：列表，**官方未说明**

### 2.21 `force_builtin_perm`
- **默认值**：`False`
- **含义**：非 TensorFlow 模型重置输入 layout 从 NCHW 到 NHWC
- **取值**：`True` / `False`

### 2.22 `do_sparse_network`
- **默认值**：`True`
- **含义**：稀疏网络
- **取值**：`True` / `False`

### 2.23 `merge_dequant_layer_and_output_node`
- **默认值**：`False`
- **含义**：合并 dequant 层与输出节点（加载量化模型时通常需要）
- **取值**：`True` / `False`

### 2.24 `quantize_input_node`
- **默认值**：`False`
- **含义**：合并量化层与输入节点，或用 prior_info 量化输入节点
- **取值**：`True` / `False`

### 2.25 `inputs_scale_range`
- **默认值**：`None`（等价 `[[0, 255]]`）
- **含义**：输入 scale 范围，帮助计算输入节点的 scale/zero_point
- **取值**：列表的列表，每个元素是 `[min, max]` 两元素列表

### 2.26 `model_pruning`
- **默认值**：`False`
- **含义**：模型剪枝
- **取值**：`True` / `False`

---

## 3. 其他 API 参数取值详解

### 3.1 `load_onnx()`

| 参数 | 默认值 | 含义 | 取值 |
|------|--------|------|------|
| `model` | — | ONNX 模型文件路径 | 字符串（路径） |
| `inputs` | None | 指定模型输入节点 | 字符串列表，如 `['data']` |
| `input_size_list` | None | 每个输入 tensor 的 size | 二维列表，如 `[[1,224,224],[3,224,224]]` |
| `outputs` | None | 指定模型输出节点 | 字符串列表 |

### 3.2 `build()`

| 参数 | 默认值 | 含义 | 取值 |
|------|--------|------|------|
| `do_quantization` | True | 是否量化 | `True` / `False` |
| `dataset` | 'dataset.txt' | 量化数据集 txt | 字符串（路径） |
| `pre_compile` | False | 预编译（体积小、加载快，但不能模拟器运行） | `True` / `False` |
| `rknn_batch_size` | -1 | 推理 batch | 整数，`-1` 自动 |

> **精度模式说明**：`do_quantization=False` 即 **fp16 模式**（不量化，整模型 float16 精度），实测体积约为 int8 的 1.91 倍（3868395 B vs 2022348 B，对应 fp16 权重 16bit vs int8 8bit）。1.x 支持「整模型 fp16 / 整模型 int8」二选一，但**不支持层粒度混合**（部分层 fp16 + 部分层 int8，见 3.5 的 hybrid 说明）。

### 3.3 `init_runtime()`

| 参数 | 默认值 | 含义 | 取值 |
|------|--------|------|------|
| `target` | None | 目标平台（None=模拟器） | `RK3399Pro` / `RK1808` / `RV1109` / `RV1126`（大写，与 config 小写不同） |
| `target_sub_class` | None | 目标子类 | `'AICS'`（RK1808 的 AI 计算棒） |
| `device_id` | None | ADB 设备 id | 字符串（多设备连接时指定） |
| `perf_debug` | False | 性能调试 | `True` / `False` |
| `eval_mem` | False | 内存调试 | `True` / `False` |
| `async_mode` | False | 异步模式 | `True` / `False` |
| `rknn2precompile` | False | 转预编译模式 | `True` / `False` |

### 3.4 `hybrid_quantization_step1()`

| 参数 | 默认值 | 含义 | 取值 |
|------|--------|------|------|
| `dataset` | None | 量化数据集 | 字符串（路径） |

### 3.5 `hybrid_quantization_step2()`

| 参数 | 默认值 | 含义 | 取值 |
|------|--------|------|------|
| `model_input` | — | step1 生成的 .model（json） | 字符串（路径） |
| `data_input` | — | step1 生成的 .data | 字符串（路径） |
| `model_quantization_cfg` | — | 量化配置 | 字符串（路径） |
| `dataset` | — | 量化数据集 | 字符串（路径） |
| `rknn_batch_size` | -1 | 推理 batch | 整数，`-1` 自动 |
| `pre_compile` | False | 预编译 | `True` / `False` |

> ⚠️ **实测结论**（rv1126 + rknn-toolkit 1.7.5）：1.x 的混合量化 API 虽然存在，但**标层功能不可用**——把层写进 `customized_quantize_layers` 后，step2 在「插入转换层」阶段报 `AttributeError: 'NoneType' object has no attribute 'is_op'`；且标层值只支持 `float32`（源码硬编码，**不支持 `float16`**）。空 `customized_quantize_layers` 时 step2 能跑通，但等价纯 int8 无混合效果。因此本项目 converter 限制 hybrid 仅 2.x。对比：1.x 支持整模型 fp16（`do_quantization=False`，见 3.2），但做不到层粒度混合 fp16。

### 3.6 `export_rknn()`

| 参数 | 默认值 | 含义 | 取值 |
|------|--------|------|------|
| `export_path` | — | 导出 rknn 模型路径 | 字符串（路径） |

---

## 4. 取值待确认清单

以下参数的**具体取值**官方 docstring 未明确，需自行实测补全（已记入 `TODO.md`）：

| 参数 | 现状 |
|------|------|
| `dtype` | 仅知含 float32/float16/uint8，完整枚举未确认 |
| `quantized_moving_alpha` | 取值范围未说明（推测 0~1） |
| `reorder_channel` | 列表格式与语义未说明 |
| `output_optimize` | 取值含义未说明（0=关闭，其余未明） |
| `channel_mean_value` | 与 mean_values 的区别未说明 |
