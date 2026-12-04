# -*- coding: utf-8 -*-
# @Time    : 2026/12/03
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : hybrid_layers.py
# @Software: PyCharm

"""
    这是混合精度量化「推荐 fp16 层」的共享逻辑（converter 与 analyze_hybrid_layers.py 复用）。

    解析 accuracy_analysis 产出的 error_analysis.txt，按单层量化精度损失阈值
    （cos 余弦相似度 / euc 欧氏距离）推荐哪些层应保持 fp16（其余层 int8）。

    支持三种混合精度融合策略（fuse_strategy），针对「卷积-激活」配对 dtype 不一致时的处理：
        - per_layer   ：逐层独立判断，掉点就标 fp16（可能拆散 Conv+激活 融合算子）
        - prefer_fp16 ：一方掉点，配对层也升 fp16（保持融合，但卷积变 fp16）
        - prefer_int8 ：只有配对双方都掉点才 fp16，否则都降 int8（保持融合，卷积留 int8）
"""

import re

# 匹配数据行：层名 + entire cos/euc + single cos/euc
_LINE_RE = re.compile(r'^(.+?)\s+([\d.]+)\s*\|\s*([\d.]+)\s+([\d.]+)\s*\|\s*([\d.]+)')

# 权重层类型：有权重的算子，混合量化 fp16/int8 选择的主体
WEIGHT_LAYER_TYPES = {
    'Conv', 'ConvTranspose', 'Deconv', 'DepthwiseConv',
    'Gemm', 'MatMul', 'Dense', 'FullyConnected',
}

# 激活层类型：无权重、紧跟在权重层之后的激活算子
ACTIVATION_LAYER_TYPES = {
    'exSwish', 'Swish', 'SiLU',
    'ReLU', 'ReLU6', 'LeakyReLU', 'PReLU',
    'Sigmoid', 'Tanh', 'HardSwish', 'HardSigmoid', 'Mish', 'GELU',
}


def parse_error_analysis(txt_path):
    """
    这是解析 error_analysis.txt 的函数
    Args:
        txt_path: error_analysis.txt 路径
    Returns:
        layers: [(层名, 层类型, single_cos, single_euc), ...]（按文件顺序）
    """
    layers = []
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('layer_name') \
                    or line.startswith('-') or line.startswith('|'):
                continue
            m = _LINE_RE.match(line)
            if m:
                name = m.group(1).strip()
                layer_type = None
                # 提取 [类型] 前缀（如 [Conv] /backbone/... → 类型=Conv，层名=/backbone/...）
                if name.startswith('['):
                    end = name.find(']')
                    if end != -1:
                        layer_type = name[1:end]
                        name = name[end + 1:].strip()
                single_cos = float(m.group(4))
                single_euc = float(m.group(5))
                layers.append((name, layer_type, single_cos, single_euc))
    return layers


def build_weight_activation_pairs(layers):
    """
    这是建立「权重层 ↔ 激活层」配对映射的函数（通用，基于层类型 + 顺序相邻，不依赖层名规律）。

    规则：在 error_analysis.txt 的图遍历顺序里，一个权重层（Conv 等）后面紧跟的激活层
    （exSwish/ReLU/Sigmoid 等）视为一对（残差块中 Conv 后紧跟 Swish 等，顺序上严格相邻）。
    遇到其他层（Add/Concat/Resize/MaxPool/exDataConvert/Input 等）则视为线性链结束，清空待配对项。
    Args:
        layers: [(层名, 层类型, single_cos, single_euc), ...]（按文件顺序）
    Returns:
        (weight_to_act, act_to_weight): 两个映射 dict，键为 tensor 层名
    """
    weight_to_act = {}
    act_to_weight = {}
    pending_weight = None
    for name, layer_type, cos, euc in layers:
        if layer_type in WEIGHT_LAYER_TYPES:
            pending_weight = name
        elif layer_type in ACTIVATION_LAYER_TYPES:
            if pending_weight is not None:
                weight_to_act[pending_weight] = name
                act_to_weight[name] = pending_weight
            pending_weight = None
        else:
            # 其他层（Add/Concat/Resize/数据搬运等）：线性链结束，清空待配对项
            pending_weight = None
    return weight_to_act, act_to_weight


def recommend_fp16_layers(layers, cos_threshold, euc_threshold=None, fuse_strategy='per_layer',
                          keep_int8_layers='auto'):
    """
    这是按阈值推荐 fp16 层的函数（不过滤层类型，所有真实层都参与推荐）
    Args:
        layers: [(层名, 层类型, single_cos, single_euc), ...]
        cos_threshold: cos 阈值（低于则推荐）
        euc_threshold: euc 阈值（高于则推荐，None 表示不用）
        fuse_strategy: 混合精度融合策略，针对「卷积-激活」配对 dtype 不一致时的处理：
            - 'per_layer'   ：逐层独立判断，掉点就标 fp16（可能拆散 Conv+激活 融合算子）
            - 'prefer_fp16' ：一方掉点，配对层也升 fp16（保持融合，但卷积变 fp16）
            - 'prefer_int8' ：只有配对双方都掉点才 fp16，否则都降 int8（保持融合，卷积留 int8）
        keep_int8_layers: 强制保持 int8 的层集合（不参与 fp16 推荐）：
            - 'auto'（默认）                    ：自动识别边界层（不带 '/' 前缀 = 输入 + 输出节点）保持 int8
            - 'none'                            ：不强制任何层（边界层也参与 fp16 推荐）
            - 层名列表（空格/逗号分隔字符串或 list/set）：只强制这些层 int8
    Returns:
        recommended: [(层名, single_cos, single_euc), ...]（按 single_euc 降序）
    """
    # 0. 解析「强制保持 int8」的层集合（默认 = 输入/输出边界层）
    if keep_int8_layers is None:
        keep_set = {name for name, _, _, _ in layers if not name.startswith('/')}
    elif isinstance(keep_int8_layers, str):
        if keep_int8_layers == 'auto':
            # auto：自动识别边界层（tensor 名不带路径前缀，如 images / 615_int8 / outputs_int8）
            keep_set = {name for name, _, _, _ in layers if not name.startswith('/')}
        elif keep_int8_layers == 'none':
            keep_set = set()
        else:
            keep_set = {n.strip() for n in keep_int8_layers.replace(',', ' ').split() if n.strip()}
    else:
        keep_set = set(keep_int8_layers)

    # 1. 独立推荐（按阈值，记录层名到 cos/euc 的映射，供配对调整时反查）
    name_to_meta = {}
    recommended = []
    for name, layer_type, cos, euc in layers:
        # 跳过强制保持 int8 的层（默认 = 输入/输出边界层，如 images / 615_int8 / outputs_int8）。
        # 这些是模型边界（输入层、检测头 ConvSigmoid 的输出子节点等），不参与 fp16 推荐，
        # 以保持检测头 int8 量化、模型最终输出为 int8（部署侧按 scale/zero_point 反量化）。
        if name in keep_set:
            continue
        name_to_meta[name] = (cos, euc)
        hit_cos = cos < cos_threshold
        hit_euc = (euc_threshold is not None and euc > euc_threshold)
        if hit_cos or hit_euc:
            recommended.append((name, cos, euc))

    # 2. 按融合策略调整「卷积-激活」配对（保持算子融合）
    if fuse_strategy in ('prefer_fp16', 'prefer_int8'):
        weight_to_act, act_to_weight = build_weight_activation_pairs(layers)
        rec_names = set(n for n, _, _ in recommended)
        if fuse_strategy == 'prefer_fp16':
            # 成对升 fp16：掉点层的配对层也升 fp16，保持 Conv+激活 同 dtype 融合
            for n in list(rec_names):
                for paired in (weight_to_act.get(n), act_to_weight.get(n)):
                    if paired and paired not in rec_names:
                        rec_names.add(paired)
                        if paired in name_to_meta:
                            c, e = name_to_meta[paired]
                            recommended.append((paired, c, e))
        else:  # prefer_int8
            # 成对降 int8：只有配对双方都掉点才保留 fp16；仅一方掉点时，把掉点层也降回 int8，
            # 保持 Conv+激活 同 dtype 融合、卷积尽量留 int8（代价是放弃该层的 fp16 精度优化）
            remove = set()
            for n in list(rec_names):
                paired = weight_to_act.get(n) or act_to_weight.get(n)
                if paired is not None and paired not in rec_names:
                    remove.add(n)
            recommended = [(n, c, e) for n, c, e in recommended if n not in remove]

    # 3. 按 single euc 降序（误差最大的在前）
    recommended.sort(key=lambda x: -x[2])
    return recommended
