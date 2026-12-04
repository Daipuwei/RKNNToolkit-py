# QuickStart

这是 RKNNToolkit-py 的快速开始说明，覆盖环境安装、模型转换、模型诊断与批量转换。
量化参数绑定关系（平台×dtype、算法×dtype 等）详见
[QuantizationSupportMatrix.md](./quantization/QuantizationSupportMatrix.md)。

---

# 1. 环境安装

环境安装与验证详见 [INSTALL.md](./INSTALL.md)，简化为：

```bash
cd RKNNToolkit-py
pip install -e .                      # 基础安装（转换 + 诊断，不含 rknn 包）
# rknn 包（rknn-toolkit / rknn-toolkit2）需从 Rockchip 官方 GitHub 下载 whl 单独安装
```

安装完成后可用以下命令验证：

```bash
python tools/onnx2rknn.py --help
python tools/analyze_rknn.py --help
```

---

# 2. 模型转换（ONNX → RKNN）

`tools/onnx2rknn.py` 为单模型转换入口，核心参数如下（完整取值见
[RKNNToolkitAPI.md](./api/RKNNToolkitAPI.md) 与 [RKNNToolkit2API.md](./api/RKNNToolkit2API.md)）：

| 参数 | 默认值 | 说明 |
|:---:|:---:|:---|
| `--onnx_model_path` | - | ONNX 模型路径 |
| `--input_shape` | 1 3 640 640 | 输入 shape（N C H W） |
| `--platform` | rk3588 | 目标平台（rv1126/rk3588/rk3576 等，与 toolkit 版本匹配） |
| `--toolkit` | 自动检测 | RKNN Toolkit 版本 1/2/3 |
| `--quantize_mode` | int8 | fp16（不量化）/ int8 / int16 / int4 / hybrid |
| `--quantized_algorithm` | kl_divergence | normal / kl_divergence / mmse / gdq / moving_average(1.x) |
| `--quantized_dtype` | 自动推导 | w8a8 / w4a16 / w16a16i / w16a16i_dfp 等，空=按 quantize_mode 推导 |
| `--quantized_dataset_txt_path` | dataset.txt | 量化校准数据集 txt（int8/int16/int4/hybrid 需要） |
| `--model_type` | yolov5 | 模型类型（决定预处理预设，yolov5 家族/yolox/imagenet） |

命令样例：

```bash
# fp16（不量化）
python tools/onnx2rknn.py \
    --onnx_model_path ./model_data/yolov5n.onnx \
    --input_shape 1 3 640 640 \
    --model_type yolov5 \
    --platform rk3588 --toolkit 2 \
    --quantize_mode fp16

# int8（kl_divergence 量化）
python tools/onnx2rknn.py \
    --onnx_model_path ./model_data/yolov5n.onnx \
    --input_shape 1 3 640 640 \
    --model_type yolov5 \
    --platform rk3588 --toolkit 2 \
    --quantize_mode int8 \
    --quantized_algorithm kl_divergence \
    --quantized_dataset_txt_path ./dataset.txt

# int4（仅 rk3576 / rv1126b 支持 w4a16）
python tools/onnx2rknn.py \
    --onnx_model_path ./model_data/yolov5n.onnx \
    --input_shape 1 3 640 640 \
    --model_type yolov5 \
    --platform rk3576 --toolkit 2 \
    --quantize_mode int4 \
    --quantized_dataset_txt_path ./dataset.txt

# hybrid 混合精度（全自动，proposal=True）
python tools/onnx2rknn.py \
    --onnx_model_path ./model_data/yolov5n.onnx \
    --input_shape 1 3 640 640 \
    --model_type yolov5 \
    --platform rk3588 --toolkit 2 \
    --quantize_mode hybrid \
    --quantized_dataset_txt_path ./dataset.txt
```

> 转换产物输出到 ONNX 同目录，命名 `{模型名}_{量化模式}_{算法}_{dtype}_{平台}.rknn`。
> 前置校验（平台×dtype、算法×dtype 等）不满足时会在 config 前直接抛 `ValueError`，
> 避免走到 RKNN 内部报晦涩错误。

---

# 3. 模型诊断

`tools/analyze_rknn.py` 为统一诊断入口，6 个能力用 `--use_xxx` 标志位按需开启，
支持 `--mode simulator`（PC 模拟器，默认）与 `--mode board`（真实板卡）两种形态：

| 能力 | 标志位 | 说明 |
|:---|:---|:---|
| 加载诊断 | `--use_load_check` | 文件完整性 + load_rknn 细化失败原因（默认开启） |
| 量化参数体检 | `--use_quant_check` | scale/zero_point 异常检查（需 `--quant_cfg_path`） |
| 精度漂移对比 | `--use_compare` | onnx vs rknn 最终输出（需 `--onnx_model_path` + `--dataset_txt`） |
| 逐层量化精度 | `--use_accuracy_analysis` | accuracy_analysis 逐层误差（需 `--dataset_txt`） |
| 时延评估 | `--use_eval_perf` | eval_perf（仅 board 形态，需板卡） |
| 内存评估 | `--use_eval_memory` | eval_memory（仅 board 形态，需板卡） |

命令样例：

```bash
# PC 模拟器：加载诊断 + 量化参数体检 + 精度对比 + 逐层精度
python tools/analyze_rknn.py \
    --rknn_model_path ./xxx.rknn \
    --platform rk3588 \
    --quant_cfg_path ./xxx.quantization.cfg \
    --onnx_model_path ./xxx.onnx \
    --dataset_txt ./dataset.txt \
    --use_quant_check --use_compare --use_accuracy_analysis

# 真实板卡：时延 + 内存
python tools/analyze_rknn.py \
    --rknn_model_path ./xxx.rknn \
    --platform rk3588 \
    --mode board \
    --use_eval_perf --use_eval_memory
```

---

# 4. 批量转换（多精度 × 多算法 × 多 dtype）

`tools/onnx2rknn_multi_precision.sh` 一次性生成多个量化组合的模型，
二次兜底自动跳过平台/算法不支持的组合（不会因单个不兼容组合中断整批）：

| 参数 | 默认值 | 说明 |
|:---:|:---:|:---|
| `--models` | 空（必填） | 模型列表 `"type:onnx type:onnx ..."` |
| `--quantize_modes` | fp16 int8 hybrid | 精度列表 |
| `--quantized_algorithms` | kl_divergence | 算法列表 |
| `--quantized_dtypes` | 空=自动推导 | dtype 列表（显式指定时按平台过滤） |
| `--hybrid_thresholds` | 空=全自动 | hybrid 阈值列表（非空=按阈值分层） |
| `--hybrid_fuse_strategies` | per_layer | 混合精度融合策略 |
| `--keep_int8_layers` | auto | hybrid 强制保持 int8 的层 |

命令样例：

```bash
bash tools/onnx2rknn_multi_precision.sh \
    --models "yolov5:./model_data/yolov5n.onnx" \
    --platform rk3576 \
    --quantize_modes "fp16 int8 int16 int4" \
    --quantized_algorithms "normal kl_divergence mmse" \
    --quantized_dataset_txt_path ./dataset_200.txt
```

> 运行前先激活对应 RKNN 环境（如 `conda activate rknn-toolkit2-2.3.2`）。

---

# 5. 混合精度分层分析

`tools/analyze_hybrid_layers.py` 解析 accuracy_analysis 产出的
`error_analysis.txt`，按单层量化精度损失阈值推荐 fp16 层，生成混合量化配置：

```bash
python tools/analyze_hybrid_layers.py \
    --error_analysis ./snapshot/error_analysis.txt \
    --cos_threshold 0.999 \
    --fuse_strategy per_layer \
    --output ./hybrid.cfg
```

融合策略三种：`per_layer`（逐层独立）、`prefer_fp16`（成对升 fp16）、
`prefer_int8`（成对降 int8），语义见
[ARCHITECTURE.md](./ARCHITECTURE.md)。
