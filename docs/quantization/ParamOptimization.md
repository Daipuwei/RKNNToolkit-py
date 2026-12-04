# 参数优化对比结论（rk3588 实测）

本文档记录 rk3588 平台上 5 个体积/性能优化参数的实测对比（对应 TODO 五、参数优化）。

> **实测环境**
> - 平台：rk3588
> - 模型：yolov5n（coco 640×640）
> - Toolkit：rknn-toolkit2 2.3.2
> - 量化：int8 + kl_divergence，dataset_200.txt（200 张）
> - 基线体积：2921400 B

---

## 1. 体积实测结果

| 参数 | compress | multi-core-mode | 权重内存 | 体积 | vs 基线 |
|------|:-------:|:--------------:|---------|------|:-------:|
| baseline | 0 | 7 | 1872.0 KB | 2921400 B | — |
| compress_weight | 1 | 7 | 1871.5 KB | 2921848 B | +0.02% |
| model_pruning | 0 | 7 | 1872.0 KB | 2921400 B | 0% |
| single_core_mode | 0 | 1 | 1872.0 KB | 2748472 B | -5.9% |
| compress_weight+model_pruning | 1 | 7 | 1871.5 KB | 2921848 B | +0.02% |
| single_core_mode+compress_weight | 1 | 1 | 1776.5 KB | 2657528 B | -9.0% |
| enable_flash_attention | 0 | 7 | 1872.0 KB | 2921400 B | 0% |

> `inputs_yuv_fmt` / `sparse_infer` 未列入：前者已弃用改 RGA，后者 rk3588 不支持。

## 2. 核心发现：compress_weight 有效性依赖 single_core_mode

用日志里的「权重内存」指标看得一清二楚：

| 场景 | compress 权重压缩量 |
|------|--------------------|
| 多核模式（multi-core-model-mode=7） | 1872.0 → 1871.5 KB = **-0.5 KB（无效）** |
| 单核模式（multi-core-model-mode=1） | 1872.0 → 1776.5 KB = **-95.5 KB（显著）** |

**机制推断**：rk3588 三核 NPU 默认 `multi-core-model-mode=7`，权重被拆分/复制给多核调度，`compress_weight` 的「去重/共享」压缩在多核权重副本下失效（只压 0.5KB）；`single_core_mode` 把 mode 降到 1（权重单份），压缩才真正生效（-95.5KB）。

所以 **compress_weight 不是无效，而是被多核模式「掩盖」了**——这是本轮最有价值的发现。

## 3. 参数机制拆解

1. **single_core_mode（-5.9%）**：权重内存不变（1872 KB），体积却 -5.9%——去掉的是**多核调度/权重副本冗余**（非权重本身）。本质 `multi-core-model-mode: 7 → 1`，代价是 rk3588 三核只用一核。
2. **compress_weight（单独 +0.02%，配 single_core 后 -3.1%）**：单独开时压缩 -0.5KB 被压缩元数据开销抵消（体积反而 +448 B）；配 single_core 后权重 -95.5KB，净 -90944 B。
3. **model_pruning（0%）**：日志 `model_pruning done` 但权重内存纹丝不动——yolov5n 无权重接近 0 的可剪冗余通道。
4. **enable_flash_attention（0%）**：Flash Attention 针对 Transformer 的 attention 算子（MatMul+Softmax），yolov5n 是纯 CNN 无 attention，转换成功但体积不变，符合预期。

## 4. 结论与建议

1. rk3588 体积优化首选 **`single_core_mode + compress_weight`**（-9.0%），两者机制互补：single_core 砍非权重冗余 + compress 压权重。
2. 单独开 `compress_weight` 无意义（小模型 int8 权重本就紧凑，压缩收益被元数据抵消）。
3. `model_pruning` 对小模型无效，大模型/有冗余通道时才有价值。
4. 代价：`single_core_mode` 是体积换性能，部署前先测单核推理时延是否可接受。

## 5. 遗留（未测）

- 精度影响（accuracy_analysis）：single_core 两项是否掉精度
- 性能影响（eval_perf，需板卡）：单核推理性能损失
- `Unknow dtype to get bits: 0` 警告：model_pruning / single_core+compress 触发，是否影响精度
- 大模型验证：compress_weight / model_pruning 换大模型重验
