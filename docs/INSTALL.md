# INSTALL

本指南从零开始：**创建虚拟环境 → 安装基础依赖 → 安装 rknn 包 → 验证**。
rknn 包（rknn-toolkit / rknn-toolkit2）不在 PyPI，需从 Rockchip 官方 GitHub
下载 whl 单独安装。

> RKNN Toolkit 1.x 与 2.x 的 Python 版本要求不同（1.x 需 Python 3.6，
> 2.x 需 Python 3.8），**需分装到两个独立 conda 环境**，不可共存于同一环境。
> 若使用现成的 rknn 容器（含两个 conda 环境），可跳过第 2 节的 rknn 包安装，
> 容器启动方式见 [docker/README.md](../docker/README.md)。

## 1. 环境要求

| 项目 | 要求 |
|:---:|:---|
| 操作系统 | Ubuntu 20.04+ |
| Python | 1.x 需 3.6；2.x 需 3.8（3.9 亦可） |
| 基础依赖 | numpy / opencv-python / PyYAML / onnxruntime |
| rknn 包 | rknn-toolkit（1.x）或 rknn-toolkit2（2.x），GitHub 下载 whl |
| 板卡形态 | ADB 连接真实板卡（eval_perf / eval_memory 需要） |

## 2. 从零安装流程

### 2.1 创建虚拟环境（按 toolkit 版本分装）

```bash
# 方式一：RKNN Toolkit 1.x（rv1126 / rv1109 / rk1808 / rk3399pro）
conda create -n rknn-toolkit-1.7.5 python=3.6 -y
conda activate rknn-toolkit-1.7.5

# 方式二：RKNN Toolkit 2.x（rk3588 / rk3576 / rk356x / rv110x）
conda create -n rknn-toolkit2-2.3.2 python=3.8 -y
conda activate rknn-toolkit2-2.3.2
```

### 2.2 安装基础依赖（不含 rknn）

```bash
cd RKNNToolkit-py
pip install -e .
```

该命令以可编辑方式安装 `rknn_toolkit` 包并自动安装基础依赖
（numpy / opencv-python / PyYAML / onnxruntime，清单见 `pyproject.toml` 的
`dependencies`），**不安装 rknn 包**。可编辑安装指向源码目录，日常修改代码
无需重新安装。

### 2.3 安装 rknn 包（按 toolkit 版本）

rknn 包从 Rockchip 官方 GitHub 下载对应版本的 whl：

| toolkit | 包名 | 下载地址 |
|:---:|:---:|:---|
| 1.x | rknn-toolkit | <https://github.com/airockchip/rknn-toolkit> |
| 2.x | rknn-toolkit2 | <https://github.com/airockchip/rknn-toolkit2> |

```bash
# 2.x 示例（在 rknn-toolkit2-2.3.2 环境内）
pip install rknn_toolkit2-2.3.2-cp38-cp38-linux_x86_64.whl
```

> 1.x 与 2.x 分别装在其对应的 conda 环境内，转换/诊断脚本通过 `--toolkit`
> 参数（或自动检测）定位当前环境的 rknn 包版本。

## 3. 模型与数据准备

```bash
RKNNToolkit-py/
└── model_data/                 # 模型与数据集
    ├── <模型>.onnx             # 待转换的 ONNX 模型（静态 shape、单/多输出）
    └── dataset.txt             # 量化校准数据集清单（每行一个图片绝对路径）
```

模型转换要求：**静态 shape**；量化校准数据集（int8/int16/int4/hybrid 需要）
为 txt 清单，每行一个 jpg/png/bmp 绝对路径（建议 200 张，mmse 防 OOM）。

## 4. 验证安装

```bash
# 1) 包可导入（不依赖 rknn 的模块）
python -c "from rknn_toolkit.utils.toolkit import normalize_toolkit_version; print('ok')"

# 2) rknn 包版本检测（自动检测当前环境的 toolkit 版本）
python -c "from rknn_toolkit.utils.toolkit import detect_toolkit_version; print(detect_toolkit_version())"

# 3) 命令行入口
python tools/onnx2rknn.py --help
python tools/analyze_rknn.py --help
```

## 5. 常见问题

| 现象 | 原因与处置 |
|:---|:---|
| `ImportError: No module named rknn` | 未安装 rknn 包，见 2.3；或未激活对应 conda 环境 |
| 平台报「与 RKNN Toolkit X.x 不匹配」 | 平台与 toolkit 版本不匹配（rv1126 属 1.x、rk3588 属 2.x），见 [QuantizationSupportMatrix.md](./quantization/QuantizationSupportMatrix.md) |
| dtype 报「不被平台支持」 | 平台×dtype 约束（如 rk3588 不支持 w4a16），前置校验拦截 |
| gdq 报「仅支持 w4a16/w8a16」 | 算法×dtype 约束，gdq 仅支持 int4 权重 |
| mmse 大模型 OOM | mmse 内存大，量化数据集减到 200 张（dataset_200.txt） |
| 1.x 单通道（灰度）量化效果差 | 1.x 单通道量化有已知缺陷，建议复制灰度到 3 通道规避 |
