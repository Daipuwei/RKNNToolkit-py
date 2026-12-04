# Tools 工具说明

本目录提供 RKNNToolkit-py 的命令行工具，覆盖**模型转换、批量转换、模型诊断、
混合精度层分析**四类。通用约定：

- 运行前先激活对应 RKNN 环境（如 `conda activate rknn-toolkit2-2.3.2`）；
- `--platform` 需与 `--toolkit` 版本匹配（rv1126 属 1.x、rk3588 属 2.x）；
- 转换产物输出到 ONNX 同目录。

---

## 平台 × 精度模式 支持指引

转换前先根据目标平台确定可用的精度模式与参数值（完整矩阵见
[QuantizationSupportMatrix](../docs/quantization/QuantizationSupportMatrix.md)）。

### 1. 平台 ↔ Toolkit 版本对应

| Toolkit | Python | 目标平台 |
|:---:|:---:|:---|
| 1.x（rknn-toolkit） | 3.6 | rv1126 / rv1109 / rk1808 / rk3399pro |
| 2.x（rknn-toolkit2） | 3.8 | rk3588 / rk3588s / rk3576 / rk3568 / rk3566 / rk3562 / rv1103 / rv1106 / rv1126b |

### 2. 平台 × 精度模式 支持矩阵

| 平台 | fp16 | int8 | int16 | int4 | hybrid |
|------|:---:|:---:|:---:|:---:|:---:|
| rv1126 / rv1109 / rk1808 / rk3399pro | ✅ | ✅ | ✅ | ❌ | ❌ |
| rk3588 / rk3588s / rk3568 / rk3566 / rv1103 / rv1106 | ✅ | ✅ | ✅ | ❌ | ✅ |
| rk3576 / rv1126b | ✅ | ✅ | ✅ | ✅ | ✅ |
| rk3562 | ✅ | ✅ | ✅ | ❌ | ✅ |

### 3. 参数设置指引（按平台）

| 目标平台 | `--toolkit` | `--platform` | 可用 quantize_mode（默认 dtype） |
|---------|:---:|:---:|:---|
| rv1126 等 1.x | 1 | rv1126 | fp16；int8（asymmetric_affine-u8）；int16（dynamic_fixed_point-i16） |
| rk3588 等主流 2.x | 2 | rk3588 | fp16；int8（w8a8）；int16（w16a16i 或 w16a16i_dfp）；hybrid（w8a8） |
| rk3576 / rv1126b | 2 | rk3576 | 上述 + int4（w4a16） |
| rk3562 | 2 | rk3562 | 上述 + int8 可选 w8a16 |

### 4. 特殊约束（务必注意）

| 约束 | 说明 |
|------|------|
| **int4（w4a16）** | 仅 rk3576 / rv1126b 支持 |
| **hybrid** | 仅 2.x（1.x 的 hybrid API 存在但标层崩，converter 已限制） |
| **gdq 算法** | 仅 w4a16 / w8a16（即只用于 rk3576 的 int4，或 rk3562 的 w8a16），且仅 channel/group 量化方法 |
| **moving_average 算法** | 仅 1.x |

### 5. 分平台命令示例

**rv1126（1.x）int8**

```bash
python tools/onnx2rknn.py \
    --onnx_model_path ./yolov5n.onnx --input_shape 1 3 640 640 --model_type yolov5 \
    --platform rv1126 --toolkit 1 --quantize_mode int8 \
    --quantized_algorithm normal \
    --quantized_dataset_txt_path ./dataset.txt
```

**rk3588（2.x）int8**

```bash
python tools/onnx2rknn.py \
    --onnx_model_path ./yolov5n.onnx --input_shape 1 3 640 640 --model_type yolov5 \
    --platform rk3588 --toolkit 2 --quantize_mode int8 \
    --quantized_algorithm kl_divergence \
    --quantized_dataset_txt_path ./dataset.txt
```

**rk3576（2.x）int4（gdq）**

```bash
python tools/onnx2rknn.py \
    --onnx_model_path ./yolov5n.onnx --input_shape 1 3 640 640 --model_type yolov5 \
    --platform rk3576 --toolkit 2 --quantize_mode int4 \
    --quantized_algorithm gdq \
    --quantized_dataset_txt_path ./dataset_200.txt
```

---

四个脚本的定位一句话：

| 脚本 | 一句话定位 |
|------|-----------|
| `onnx2rknn.py` | 日常「转一个模型」的入口，一条命令出 rknn |
| `onnx2rknn_multi_precision.sh` | 全组合「摸底测试」，一次跑完多精度×多算法×多 dtype |
| `analyze_rknn.py` | 转换出问题/掉点时，排查「为什么」的诊断入口 |
| `analyze_hybrid_layers.py` | 混合量化前，决策「哪些层该保持 fp16」 |

---

## 1. onnx2rknn.py —— 单模型转换

**价值**：把 `rknn_toolkit.converter` 库的能力封装成一条命令，**不用写 Python 脚本
就能转换**；且在 `config()` 之前做了平台×dtype、算法×dtype 等前置校验，不兼容组合
会直接给出清晰的 `ValueError`（而不是走到 RKNN 内部报晦涩错误）。

**使用场景**：日常转换单个模型（fp16/int8/int16/int4/hybrid 任选）。

### 参数

| 参数 | 默认 | 说明 |
|:---:|:---:|:---|
| `--onnx_model_path` | - | ONNX 模型路径（必填） |
| `--input_shape` | 1 3 640 640 | 输入 shape（N C H W） |
| `--platform` | rk3588 | 目标平台 |
| `--toolkit` | 自动检测 | RKNN Toolkit 版本 1/2/3 |
| `--quantize_mode` | int8 | fp16（不量化）/ int8 / int16 / int4 / hybrid |
| `--quantized_algorithm` | kl_divergence | normal / kl_divergence / mmse / gdq / moving_average(1.x) |
| `--quantized_dtype` | 自动推导 | w8a8 / w4a16 / w16a16i / w16a16i_dfp 等，空=按 quantize_mode 推导 |
| `--quantized_dataset_txt_path` | dataset.txt | 量化校准数据集（int8/int16/int4/hybrid 需要） |
| `--model_type` | yolov5 | 模型类型（决定预处理预设） |
| `--use_accuracy_analysis` | 关 | 转换后做逐层量化精度诊断 |
| `--hybrid_threshold` | None | hybrid 阈值（如 0.9995，非空走阈值分层模式） |
| `--hybrid_fuse_strategy` | per_layer | hybrid 融合策略：per_layer / prefer_fp16 / prefer_int8 |
| `--keep_int8_layers` | auto | hybrid 强制保持 int8 的层：auto / none / 层名列表 |
| `--compress_weight` 等 | 关 | 体积/性能优化参数（compress_weight/model_pruning/single_core_mode/sparse_infer/enable_flash_attention） |

### 命令样例

```bash
# fp16（不量化）
python tools/onnx2rknn.py \
    --onnx_model_path ./model_data/yolov5n.onnx \
    --input_shape 1 3 640 640 --model_type yolov5 \
    --platform rk3588 --toolkit 2 --quantize_mode fp16

# int8
python tools/onnx2rknn.py \
    --onnx_model_path ./model_data/yolov5n.onnx \
    --input_shape 1 3 640 640 --model_type yolov5 \
    --platform rk3588 --toolkit 2 --quantize_mode int8 \
    --quantized_algorithm kl_divergence \
    --quantized_dataset_txt_path ./dataset.txt

# int16（动态定点，精度更高）
python tools/onnx2rknn.py \
    --onnx_model_path ./model_data/yolov5n.onnx \
    --input_shape 1 3 640 640 --model_type yolov5 \
    --platform rk3588 --toolkit 2 --quantize_mode int16 \
    --quantized_dtype w16a16i_dfp \
    --quantized_dataset_txt_path ./dataset.txt

# int4（仅 rk3576 / rv1126b 支持 w4a16）
python tools/onnx2rknn.py \
    --onnx_model_path ./model_data/yolov5n.onnx \
    --input_shape 1 3 640 640 --model_type yolov5 \
    --platform rk3576 --toolkit 2 --quantize_mode int4 \
    --quantized_dataset_txt_path ./dataset.txt

# hybrid（全自动混合量化）
python tools/onnx2rknn.py \
    --onnx_model_path ./model_data/yolov5n.onnx \
    --input_shape 1 3 640 640 --model_type yolov5 \
    --platform rk3588 --toolkit 2 --quantize_mode hybrid \
    --quantized_dataset_txt_path ./dataset.txt
```

---

## 2. onnx2rknn_multi_precision.sh —— 批量转换

**价值**：一次跑完「多精度 × 多算法 × 多 dtype」的全组合，并**二次兜底自动跳过
平台/算法不支持的组合**（不会因单个不兼容组合中断整批）。适合「摸底测试」——
想知道某个模型在某个平台下**所有量化配置的精度/体积差异**，而不是手动一条条跑。

**使用场景**：选型对比、全量量化组合测试。

### 参数

| 参数 | 默认 | 说明 |
|:---:|:---:|:---|
| `--models` | 空（必填） | 模型列表 `"type:onnx type:onnx ..."` |
| `--quantize_modes` | fp16 int8 hybrid | 精度列表 |
| `--quantized_algorithms` | kl_divergence | 算法列表 |
| `--quantized_dtypes` | 空=自动推导 | dtype 列表（显式指定时按平台过滤） |
| `--hybrid_thresholds` | 空=全自动 | hybrid 阈值列表 |
| `--hybrid_fuse_strategies` | per_layer | 融合策略列表 |
| `--keep_int8_layers` | auto | hybrid 强制 int8 层 |
| `--platform` | rk3588 | 目标平台 |
| `--toolkit` | 自动检测 | 版本 1/2/3 |
| `--dataset_txt` | dataset.txt | 量化数据集 |
| `--use_accuracy_analysis` | 关 | int8 附带精度分析 |

### 命令样例

**① 单模型 × 基础精度（fp16 + int8）**

```bash
bash tools/onnx2rknn_multi_precision.sh \
    --models "yolov5:./model_data/yolov5n.onnx" \
    --platform rk3588 \
    --quantize_modes "fp16 int8" \
    --quantized_dataset_txt_path ./dataset.txt
```

**② 全组合摸底（多精度 × 多算法）**

```bash
# fp16/int8/int16/int4 × normal/kl_divergence/mmse，自动跳过不兼容组合（如 int4 不配 gdq 时跳过 gdq）
bash tools/onnx2rknn_multi_precision.sh \
    --models "yolov5:./model_data/yolov5n.onnx" \
    --platform rk3576 \
    --quantize_modes "fp16 int8 int16 int4" \
    --quantized_algorithms "normal kl_divergence mmse" \
    --quantized_dataset_txt_path ./dataset_200.txt
```

**③ 显式指定 dtype 列表（按平台过滤不支持的）**

```bash
# int16 的两个 dtype 变体；不支持的 dtype 会被 filter_dtypes 自动过滤
bash tools/onnx2rknn_multi_precision.sh \
    --models "yolov5:./model_data/yolov5n.onnx" \
    --platform rk3588 \
    --quantize_modes "int16" \
    --quantized_algorithms "kl_divergence" \
    --quantized_dtypes "w16a16i w16a16i_dfp" \
    --quantized_dataset_txt_path ./dataset_200.txt
```

**④ hybrid 混合精度专项（两种用法）**

hybrid 有「全自动」和「阈值分层」两种用法（手动 cfg 模式由 `onnx2rknn.py` 的
`--quant_cfg_path` 支持）：

**全自动**（RKNN 自己提案 fp16 层，无需 error_analysis.txt）：

```bash
bash tools/onnx2rknn_multi_precision.sh \
    --models "yolov5:./model_data/yolov5n.onnx" \
    --platform rk3588 \
    --quantize_modes "hybrid" \
    --quantized_dataset_txt_path ./dataset_200.txt
```

**阈值分层**（按 cos 阈值推荐 fp16 层；需先有 error_analysis.txt，缺失时脚本自动补跑精度分析）：

```bash
# 每个阈值 × 每种融合策略各生成一个 rknn
bash tools/onnx2rknn_multi_precision.sh \
    --models "yolov5:./model_data/yolov5n.onnx" \
    --platform rk3588 \
    --quantize_modes "hybrid" \
    --hybrid_thresholds "0.9995 0.999" \
    --hybrid_fuse_strategies "per_layer prefer_fp16 prefer_int8" \
    --quantized_dataset_txt_path ./dataset_200.txt
```

**阈值分层 + 强制输入保持 int8**（`--keep_int8_layers`）：

```bash
# 只强制输入层 images 保持 int8，输出层允许 fp16
bash tools/onnx2rknn_multi_precision.sh \
    --models "yolov5:./model_data/yolov5n.onnx" \
    --platform rk3588 \
    --quantize_modes "hybrid" \
    --hybrid_thresholds "0.9995" \
    --keep_int8_layers "images" \
    --quantized_dataset_txt_path ./dataset_200.txt
```

**⑤ 多模型 + 精度分析（生成 error_analysis.txt 供 hybrid 决策）**

```bash
bash tools/onnx2rknn_multi_precision.sh \
    --models "yolov5:./model_data/yolov5n.onnx yolov8:./model_data/yolov8n.onnx" \
    --platform rk3576 \
    --quantize_modes "int8" \
    --quantized_algorithms "kl_divergence" \
    --use_accuracy_analysis \
    --quantized_dataset_txt_path ./dataset_200.txt
```

> mmse 大模型/大数据集易 OOM，量化数据集建议 200 张（dataset_200.txt）。

---

## 3. analyze_rknn.py —— 模型诊断

**价值**：官方 `load_rknn` 只返回一个错误码（不告诉你**为什么**失败），这个脚本
补充了官方缺失的诊断能力：

- **加载诊断**：文件完整性 + load_rknn 具体失败原因（版本不匹配 / 文件损坏）；
- **量化参数体检**：解析 `.quantization.cfg`，检出 scale 为 NaN/0/异常大、zero_point 越界；
- **精度漂移对比**：onnx vs rknn 跑同一张图，算余弦相似度/相对误差；
- 逐层精度、时延、内存（后两者需真实板卡）。

**使用场景**：模型转换后**精度掉点 / 加载失败 / 想验证转换正确性**时排查用。

### 参数

| 参数 | 默认 | 说明 |
|:---:|:---:|:---|
| `--rknn_model_path` | - | rknn 模型路径（必填） |
| `--mode` | simulator | simulator（PC）/ board（板卡） |
| `--platform` | None | 目标平台（board 形态必填） |
| `--toolkit` | 自动检测 | 版本 1/2/3 |
| `--use_quant_check` | 关 | 量化参数体检（需 `--quant_cfg_path`） |
| `--use_compare` | 关 | onnx vs rknn 精度对比（需 `--onnx_model_path` + `--dataset_txt`） |
| `--use_accuracy_analysis` | 关 | 逐层量化精度（需 `--dataset_txt`） |
| `--use_eval_perf` | 关 | 时延评估（board 形态） |
| `--use_eval_memory` | 关 | 内存评估（board 形态） |
| `--no_load_check` | 关 | 跳过加载诊断（默认开启） |

### 命令样例

```bash
# PC 模拟器：加载诊断 + 量化体检 + 精度对比 + 逐层精度
python tools/analyze_rknn.py \
    --rknn_model_path ./xxx.rknn --platform rk3588 \
    --quant_cfg_path ./xxx.quantization.cfg \
    --onnx_model_path ./xxx.onnx --dataset_txt ./dataset.txt \
    --use_quant_check --use_compare --use_accuracy_analysis

# 真实板卡：时延 + 内存
python tools/analyze_rknn.py \
    --rknn_model_path ./xxx.rknn --platform rk3588 \
    --mode board --use_eval_perf --use_eval_memory
```

---

## 4. analyze_hybrid_layers.py —— 混合精度层分析

**价值**：混合量化的核心难题是「上百层里，哪几层量化掉点严重、该保持 fp16」。
这个脚本读 accuracy_analysis 的 `error_analysis.txt`（每层的量化精度损失），
**按阈值自动推荐 fp16 层**，并生成 `custom_quantize_layers` 片段供合并进
`.quantization.cfg`。

**使用场景**：混合量化前，先扫一眼掉点分布、决定 cos/euc 阈值；或不想用
converter 的自动阈值模式、想**人工挑选** fp16 层时。

> 注：converter 的 `--hybrid_threshold` 已内置了相同的推荐逻辑（自动推荐 + 转换
> 一气呵成）；本脚本是「手动/独立」版本，用于**先分析、后决策**的场景。

### 参数

| 参数 | 默认 | 说明 |
|:---:|:---:|:---|
| `--error_analysis_txt` | - | error_analysis.txt 路径（必填） |
| `--cos_threshold` | 0.999 | single cos 低于此值的层推荐 fp16 |
| `--euc_threshold` | None | single euc 高于此值的层推荐 fp16（默认仅用 cos） |
| `--top_k` | 30 | 输出前 k 个最差的层 |
| `--output_cfg` | None | 输出 custom_quantize_layers 片段文件 |

### 命令样例

```bash
# 推荐 fp16 层（cos < 0.999），打印前 30 个，并生成 cfg 片段
python tools/analyze_hybrid_layers.py \
    --error_analysis_txt ./snapshot/error_analysis.txt \
    --cos_threshold 0.999 \
    --top_k 30 \
    --output_cfg ./hybrid_fp16.cfg
```

生成的 `hybrid_fp16.cfg` 是 `custom_quantize_layers` 片段，需手动合并进
`hybrid_quantization_step1` 生成的完整 `.quantization.cfg`（保留 `quantize_parameters` 段）。
