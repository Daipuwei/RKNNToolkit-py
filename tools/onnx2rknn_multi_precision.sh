#!/bin/bash
# ONNX → RKNN 多精度批量转换脚本（fp16 / int8 / hybrid，命令行参数可配置）
# 注意：运行前请先自行激活对应的 RKNN 环境（如 conda activate rknn-toolkit2-2.3.2），
#       脚本自动检测 toolkit 版本，不负责激活环境。

set -e

# ============ 默认值 ============
DATASET_TXT="./dataset.txt"
TOOLKIT=""                              # 空 = 自动检测（推荐）；也可显式 1/2/3
PLATFORM="rk3588"
INPUT_SHAPE="1 3 640 640"
MODELS_STR=""                          # 格式 "type:onnx type:onnx ..."
QUANTIZE_MODES_STR="fp16 int8 hybrid"  # 格式 "fp16 int8 int16 int4 hybrid"
HYBRID_THRESHOLDS_STR=""               # 格式 "0.9995 0.999"，空=全自动
QUANTIZED_ALGORITHMS_STR="kl_divergence"  # 量化算法列表（空格分隔）：kl_divergence/normal/mmse/gdq
QUANTIZED_DTYPES_STR=""                 # 量化数据类型列表（空格分隔，空=由 quantize_mode 自动推导）
USE_ACCURACY_ANALYSIS=0
HYBRID_FUSE_STRATEGIES_STR="per_layer"    # 混合精度融合策略列表（空格分隔）：per_layer/prefer_fp16/prefer_int8
KEEP_INT8_LAYERS="auto"                   # 混合精度强制保持 int8 的层：auto(默认=输入+输出边界层)/none(不强制)/层名列表(逗号分隔)

usage() {
    cat << EOF
用法：$0 [选项]

  --dataset_txt <path>            量化数据集 txt（默认 ./dataset.txt）
  --toolkit <1|2|3>               RKNN Toolkit 版本（默认自动检测）
  --platform <name>               目标平台（默认 rk3588）
  --input_shape <shape>           输入 shape，如 "1 3 640 640"
  --models <list>                 模型列表 "type:onnx type:onnx ..."
  --quantize_modes <list>         精度列表 "fp16 int8 int16 int4 hybrid"（空格分隔）
  --hybrid_thresholds <list>      hybrid 阈值列表 "0.9995 0.999"（空=全自动；非空=按阈值分层，需先有 error_analysis.txt）
  --quantized_algorithms <list>   量化算法列表 "kl_divergence normal mmse gdq"（空格分隔，默认 kl_divergence）
  --quantized_dtypes <list>       量化数据类型列表 "w8a8 w4a16"（空格分隔，空=由 quantize_mode 自动推导）
  --hybrid_fuse_strategies <list> 混合精度融合策略列表 "per_layer prefer_fp16 prefer_int8"（空格分隔，默认 per_layer）
  --keep_int8_layers <list>       混合精度强制保持 int8 的层 "auto"(默认)/"none"/"images,outputs_int8"（逗号分隔）
  --use_accuracy_analysis          int8 附带精度分析（生成 error_analysis.txt，供 hybrid 分层决策）
  --help                          显示帮助
EOF
}

# ============ 参数解析 ============
TEMP=$(getopt -o "" \
    --long "dataset_txt:,toolkit:,platform:,input_shape:,models:,quantize_modes:,hybrid_thresholds:,quantized_algorithms:,quantized_dtypes:,hybrid_fuse_strategies:,keep_int8_layers:,use_accuracy_analysis,help," \
    -n "$0" -- "$@")
if [ $? != 0 ]; then
    usage >&2
    exit 1
fi
eval set -- "$TEMP"

while true; do
    case "$1" in
        --dataset_txt) DATASET_TXT="$2"; shift 2 ;;
        --toolkit) TOOLKIT="$2"; shift 2 ;;
        --platform) PLATFORM="$2"; shift 2 ;;
        --input_shape) INPUT_SHAPE="$2"; shift 2 ;;
        --models) MODELS_STR="$2"; shift 2 ;;
        --quantize_modes) QUANTIZE_MODES_STR="$2"; shift 2 ;;
        --hybrid_thresholds) HYBRID_THRESHOLDS_STR="$2"; shift 2 ;;
        --quantized_algorithms) QUANTIZED_ALGORITHMS_STR="$2"; shift 2 ;;
        --quantized_dtypes) QUANTIZED_DTYPES_STR="$2"; shift 2 ;;
        --hybrid_fuse_strategies) HYBRID_FUSE_STRATEGIES_STR="$2"; shift 2 ;;
        --keep_int8_layers) KEEP_INT8_LAYERS="$2"; shift 2 ;;
        --use_accuracy_analysis) USE_ACCURACY_ANALYSIS=1; shift ;;
        --help) usage; exit 0 ;;
        --) shift; break ;;
        *) echo "未知选项：$1" >&2; usage >&2; exit 1 ;;
    esac
done

# 字符串转数组
IFS=' ' read -ra MODELS <<< "$MODELS_STR"
IFS=' ' read -ra QUANTIZE_MODES <<< "$QUANTIZE_MODES_STR"
IFS=' ' read -ra HYBRID_THRESHOLDS <<< "$HYBRID_THRESHOLDS_STR"
IFS=' ' read -ra QUANTIZED_ALGORITHMS <<< "$QUANTIZED_ALGORITHMS_STR"
IFS=' ' read -ra QUANTIZED_DTYPES <<< "$QUANTIZED_DTYPES_STR"
IFS=' ' read -ra HYBRID_FUSE_STRATEGIES <<< "$HYBRID_FUSE_STRATEGIES_STR"

# 必填校验
if [ -z "$MODELS_STR" ]; then
    echo "错误：--models 为必填参数" >&2
    usage >&2
    exit 1
fi

# 项目根目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
# 把项目根加入 PYTHONPATH：convert/probe 用绝对路径调用 tools/onnx2rknn.py，
# 其 `import rknn_toolkit` 依赖项目根在 sys.path 中（否则报 ModuleNotFoundError: rknn_toolkit）
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"

# 二次兜底：过滤掉当前平台不支持的 quantized_dtype（平台×dtype 映射表实测），
# 排除不合理选项，避免批量跑时因某个不支持的 dtype 中断整个流程。
# 注意：dtype 列表为空表示「自动推导」（由 quantize_mode 决定默认 dtype），此时跳过过滤；
#       即使这里漏过滤，converter 里的 check_platform_dtype 也会在 config 前报错兜底。
filter_dtypes() {
    # 空列表 = 自动推导，不前置过滤（converter 会按 quantize_mode 推导并校验）
    if [ ${#QUANTIZED_DTYPES[@]} -eq 0 ]; then
        return
    fi
    local filtered=""
    local dt
    for dt in "${QUANTIZED_DTYPES[@]}"; do
        [ -z "$dt" ] && continue
        if python -c "
import sys
sys.path.insert(0, '$PROJECT_DIR')
from rknn_toolkit.utils.toolkit import PLATFORM_DTYPES
supported = PLATFORM_DTYPES.get('$PLATFORM'.lower())
if supported is None:
    sys.exit(0)
sys.exit(0 if '$dt' in supported else 1)
" 2>/dev/null; then
            filtered="$filtered $dt"
        else
            echo "==> 跳过不支持的量化数据类型：$dt（平台 $PLATFORM）"
        fi
    done
    QUANTIZED_DTYPES=($filtered)
}
filter_dtypes

# quantize_mode → 默认 quantized_dtype（与 converter 的 QUANTIZE_MODE_DTYPE_MAP 对齐，2.x 命名）
default_dtype_for_mode() {
    case "$1" in
        int8)   echo "w8a8" ;;
        int16)  echo "w16a16i" ;;
        int4)   echo "w4a16" ;;
        hybrid) echo "w8a8" ;;
        *)      echo "" ;;
    esac
}

# quantized_dtype → 精度模式标签（int8/int16/int4），用于定位 error_analysis.txt
dtype_to_precision() {
    case "$1" in
        w8a8|w8a16|asymmetric_affine-u8|dynamic_fixed_point-i8) echo "int8" ;;
        w16a16i|w16a16i_dfp|dynamic_fixed_point-i16)            echo "int16" ;;
        w4a16)                                                 echo "int4" ;;
        *)                                                     echo "int8" ;;
    esac
}

# 检查「平台×dtype」和「算法×dtype」是否都支持（支持返回 0，不支持返回非 0）
combo_supported() {
    local algo="$1" dt="$2"
    python -c "
import sys
sys.path.insert(0, '$PROJECT_DIR')
from rknn_toolkit.utils.toolkit import PLATFORM_DTYPES, ALGORITHM_DTYPES
p = PLATFORM_DTYPES.get('$PLATFORM'.lower())
if p is not None and '$dt' not in p:
    sys.exit(1)
a = ALGORITHM_DTYPES.get('$algo')
if a is not None and '$dt' not in a:
    sys.exit(1)
sys.exit(0)
" 2>/dev/null
}

convert() {
    local model_type="$1" onnx="$2" quantize_mode="$3" hybrid_threshold="$4" quant_cfg_path="$5" quantized_algorithm="$6" fuse_strategy="$7" quantized_dtype="$8"
    local extra_args=""
    if [ "$quantize_mode" = "hybrid" ] && [ -n "$hybrid_threshold" ]; then
        extra_args="--hybrid_threshold $hybrid_threshold"
    fi
    if [ "$quantize_mode" = "hybrid" ] && [ -n "$quant_cfg_path" ]; then
        extra_args="$extra_args --quant_cfg_path $quant_cfg_path"
    fi
    # hybrid 阈值模式：传混合精度融合策略
    if [ "$quantize_mode" = "hybrid" ] && [ -n "$hybrid_threshold" ] && [ -n "$fuse_strategy" ]; then
        extra_args="$extra_args --hybrid_fuse_strategy $fuse_strategy"
    fi
    # hybrid 阈值模式：传强制保持 int8 的层（auto/none/逗号分隔层名列表）
    if [ "$quantize_mode" = "hybrid" ] && [ -n "$hybrid_threshold" ]; then
        extra_args="$extra_args --keep_int8_layers $KEEP_INT8_LAYERS"
    fi
    # 精度分析：int8/int16/int4 量化模式做，生成 error_analysis.txt，供 hybrid 阈值分层决策
    if [ "$USE_ACCURACY_ANALYSIS" = "1" ] && [ "$quantize_mode" != "fp16" ] && [ "$quantize_mode" != "hybrid" ]; then
        extra_args="$extra_args --use_accuracy_analysis"
    fi
    local toolkit_args=""
    if [ -n "$TOOLKIT" ]; then
        toolkit_args="--toolkit $TOOLKIT"
    fi
    # fp16 不量化，量化算法/数据类型无意义，不传；quantized_dtype 空时由 converter 按 quantize_mode 自动推导
    local algo_args=""
    if [ "$quantize_mode" != "fp16" ]; then
        algo_args="--quantized_algorithm $quantized_algorithm"
        if [ -n "$quantized_dtype" ]; then
            algo_args="$algo_args --quantized_dtype $quantized_dtype"
        fi
    fi
    echo "===== [$model_type] [$quantize_mode] [$quantized_algorithm] [$quantized_dtype] [$hybrid_threshold] [$fuse_strategy] ====="
    # 单个转换失败不中断整个批量流程（用 if 包裹，失败打印警告后继续）
    if ! python "$PROJECT_DIR/tools/onnx2rknn.py" \
        --onnx_model_path "$onnx" \
        --input_shape $INPUT_SHAPE \
        --model_type "$model_type" \
        --platform "$PLATFORM" \
        $toolkit_args \
        --quantize_mode "$quantize_mode" \
        $algo_args \
        --quantized_dataset_txt_path "$DATASET_TXT" \
        $extra_args; then
        echo "==> 转换失败：[$model_type] [$quantize_mode] [$quantized_algorithm] [$quantized_dtype]，继续下一个组合"
    fi
    echo ""
}

# 跑量化精度分析，生成 error_analysis.txt（供 hybrid 阈值分层决策）
# 精度模式（int8/int16/int4）由 quantized_dtype 推导，与 hybrid 量化部分一致
probe_accuracy() {
    local model_type="$1" onnx="$2" quantized_algorithm="$3" quantized_dtype="$4"
    local precision toolkit_args=""
    precision="$(dtype_to_precision "$quantized_dtype")"
    if [ -n "$TOOLKIT" ]; then
        toolkit_args="--toolkit $TOOLKIT"
    fi
    echo "==> 执行 $precision + 精度分析（生成 error_analysis.txt）"
    python "$PROJECT_DIR/tools/onnx2rknn.py" \
        --onnx_model_path "$onnx" \
        --input_shape $INPUT_SHAPE \
        --model_type "$model_type" \
        --platform "$PLATFORM" \
        $toolkit_args \
        --quantize_mode "$precision" \
        --quantized_algorithm "$quantized_algorithm" \
        --quantized_dtype "$quantized_dtype" \
        --quantized_dataset_txt_path "$DATASET_TXT" \
        --use_accuracy_analysis
    echo ""
}

# 确保量化精度分析的 error_analysis.txt 存在（hybrid 阈值模式依赖它，缺失则先跑精度分析）
ensure_error_analysis() {
    local model_type="$1" onnx="$2" quantized_algorithm="$3" quantized_dtype="$4"
    local onnx_dir model_name precision error_txt
    onnx_dir="$(dirname "$onnx")"
    model_name="$(basename "$onnx" .onnx)"
    precision="$(dtype_to_precision "$quantized_dtype")"
    error_txt="$onnx_dir/${model_name}_output/snapshot_${PLATFORM}_${precision}_${quantized_algorithm}_${quantized_dtype}/error_analysis.txt"
    if [ ! -f "$error_txt" ]; then
        echo "==> 未找到 $error_txt，先执行 $precision + 精度分析"
        probe_accuracy "$model_type" "$onnx" "$quantized_algorithm" "$quantized_dtype"
    fi
    if [ ! -f "$error_txt" ]; then
        echo "错误：仍未生成 $error_txt，请确认量化数据集与 $precision 精度分析正常" >&2
        exit 1
    fi
}

run_main() {
    for model in "${MODELS[@]}"; do
        [ -z "$model" ] && continue
        model_type="${model%%:*}"
        onnx="${model#*:}"
        for qmode in "${QUANTIZE_MODES[@]}"; do
            if [ "$qmode" = "fp16" ]; then
                # fp16 不量化，量化算法/数据类型无意义，只跑一次
                convert "$model_type" "$onnx" "$qmode" "" "" "" "" ""
            else
                # 该 qmode 的 dtype 列表：显式指定则用列表，否则用 qmode 默认 dtype
                local dtype_list=()
                if [ ${#QUANTIZED_DTYPES[@]} -eq 0 ]; then
                    dtype_list=("$(default_dtype_for_mode "$qmode")")
                else
                    dtype_list=("${QUANTIZED_DTYPES[@]}")
                fi
                # int8/int16/int4/hybrid：遍历每个量化算法 × 每个量化数据类型
                for algo in "${QUANTIZED_ALGORITHMS[@]}"; do
                    [ -z "$algo" ] && continue
                    for dtype in "${dtype_list[@]}"; do
                        [ -z "$dtype" ] && continue
                        # 二次兜底：跳过「平台×dtype」或「算法×dtype」不支持的组合
                        if ! combo_supported "$algo" "$dtype"; then
                            echo "==> 跳过不支持的组合：$algo + $dtype（平台 $PLATFORM）"
                            continue
                        fi
                        if [ "$qmode" = "hybrid" ] && [ ${#HYBRID_THRESHOLDS[@]} -gt 0 ]; then
                            # hybrid 阈值模式：先确保 error_analysis.txt 存在
                            # （推荐层 + 合并进 step1 cfg 的逻辑在 converter 内部完成）
                            ensure_error_analysis "$model_type" "$onnx" "$algo" "$dtype"
                            for threshold in "${HYBRID_THRESHOLDS[@]}"; do
                                [ -z "$threshold" ] && continue
                                # 遍历每种混合精度融合策略，各自生成一个 rknn
                                for fuse_strategy in "${HYBRID_FUSE_STRATEGIES[@]}"; do
                                    [ -z "$fuse_strategy" ] && continue
                                    convert "$model_type" "$onnx" "$qmode" "$threshold" "" "$algo" "$fuse_strategy" "$dtype"
                                done
                            done
                        else
                            convert "$model_type" "$onnx" "$qmode" "" "" "$algo" "" "$dtype"
                        fi
                    done
                done
            fi
        done
    done
    echo "===== 批量转换完成 ====="
}

run_main
