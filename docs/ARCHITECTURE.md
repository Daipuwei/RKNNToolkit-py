# 项目架构与模块调用关系

本文档归纳 RKNNToolkit-py 的代码结构、模块间调用关系与解耦机制，
并给出新增模块的即插即用扩展指南（新增模块不改动现有模块的逻辑内容）。

## 1. 总体架构

项目采用「转换器 / 推理引擎 / 预处理 / 诊断器 四块 + 注册器 + 映射表校验」架构：

```
tools/onnx2rknn.py（转换）           tools/analyze_rknn.py（诊断）
        │                                   │
        ▼                                   ▼
build_converter(toolkit)          RKNNAnalyzer（统一入口，use_xxx 按需开启）
        │                                   │
        ▼                          ┌────────┼────────┬─────────┐
RKNNConverter（模板方法）          │ loader │ checker │ profiler │ compare
   convert() 编排七步：            └────────┴────────┴─────────┴─────────┘
   init_engine → config_preprocess │          │（compare 走 engine）
   → load_model → build → export   │          │
   → analyze                        └──────────┴──────────► engine（onnxruntime/rknn）
        │
        ├── preprocess（PREPROCESS_REGISTRY：yolov5/yolox/imagenet）
        └── utils/toolkit（平台×dtype×算法×method 映射表校验）
```

核心思想：**RKNN Toolkit 1.x/2.x/3.x 的版本差异全部收敛在
`RKNNConverter` 内**（用 `toolkit_version` 判断）；各能力（转换/推理/诊断/
预处理）通过注册器解耦，映射表校验把「平台×dtype、算法×dtype、算法×method」
等约束前置到 config 之前。

## 2. 包结构

```
RKNNToolkit-py/
├── rknn_toolkit/                    # 核心库（pip 包）
│   ├── converter/                   # ONNX → RKNN 转换
│   │   ├── base.py                  #   BaseConverter：模板方法（convert 七步编排）
│   │   ├── rknn.py                  #   RKNNConverter：整合 1.x/2.x/3.x 版本差异
│   │   └── build.py                 #   build_converter 工厂
│   ├── preprocess/                  # 预处理（注册机制）
│   │   ├── base.py                  #   PreprocessConfig
│   │   ├── build.py                 #   PREPROCESS_REGISTRY + build_preprocess + 模型映射
│   │   └── model/                   #   各模型预处理（yolov5/yolox/imagenet）
│   ├── engine/                      # 推理引擎（参考 DetectionTrackToolkit-py）
│   │   ├── base_engine.py           #   BaseEngine：节点信息/布局判断/初始化检查
│   │   ├── build.py                 #   ENGINE_REGISTRY + build_engine（惰性注册）
│   │   ├── data.py                  #   load_image / preprocess_image 纯函数
│   │   ├── onnxruntime/             #   ONNXRuntimeEngine
│   │   └── rknn/                    #   RKNNEngine
│   ├── analyzer/                    # rknn 模型诊断（6 能力，use_xxx 按需开启）
│   │   ├── analyzer.py              #   RKNNAnalyzer 统一入口
│   │   ├── loader.py                #   加载诊断（文件完整性 + load_rknn 细化失败）
│   │   ├── checker.py               #   量化参数体检（scale/zero_point 异常）
│   │   ├── compare.py               #   onnx vs rknn 精度漂移对比
│   │   ├── profiler.py              #   官方三件套封装（accuracy/eval_perf/eval_memory）
│   │   └── hybrid_layers.py         #   混合精度 fp16 层推荐（解析 error_analysis）
│   └── utils/
│       ├── toolkit.py               #   版本检测 + 平台/dtype/算法/method 映射表校验
│       └── registry_utils.py        #   Registry 注册器
├── tools/                           # 脚本层（仅依赖 converter/analyzer 与 utils）
│   ├── onnx2rknn.py                 #   转换入口
│   ├── analyze_rknn.py              #   诊断入口
│   ├── onnx2rknn_multi_precision.sh #   批量转换（多精度×多算法×多 dtype）
│   └── analyze_hybrid_layers.py     #   混合精度 fp16 层分析
└── docs/                            # 文档（INSTALL/QuickStart/本文件 + 量化专题）
```

## 3. 模块调用关系

### 3.1 转换链路（模板方法）

```
tools/onnx2rknn.py
    → build_converter(toolkit_version) → RKNNConverter
        → convert()（BaseConverter 模板方法，七步编排）
            1. _init_engine            RKNN(verbose=True)
            2. _config_preprocess      映射表校验 + config()
               ├─ check_platform（平台 × toolkit 版本）
               ├─ check_platform_dtype（平台 × dtype）
               ├─ check_quantized_algorithm（算法 × toolkit 版本）
               └─ check_algorithm_dtype（算法 × dtype，如 gdq 仅 w4a16/w8a16）
            3. _load_model             load_onnx
            4. _build                  分派：
               ├─ fp16              → build(do_quantization=False)
               ├─ int8/int16/int4   → build(do_quantization=True, dataset)
               └─ hybrid            → _build_hybrid（step1 → 推荐 fp16 层 → step2）
            5. _export                 产物命名 {模型}_{模式}_{算法}_{dtype}_{平台}.rknn
            6. _analyze                use_accuracy_analysis / eval_perf / eval_memory 按需
```

### 3.2 诊断链路（能力标志位）

```
tools/analyze_rknn.py
    → RKNNAnalyzer.analyze(use_xxx 标志位)
        ├─ use_load_check        → loader.load（文件完整性 + load_rknn 细化失败原因）
        ├─ use_quant_check       → checker.check_quant_params（解析 .quantization.cfg）
        ├─ use_accuracy_analysis → profiler.accuracy_analysis（逐层误差，官方 API）
        ├─ use_compare           → comparator.compare_models（onnx vs rknn，走 engine）
        └─ use_eval_perf/memory  → profiler.eval_perf/eval_memory（board 形态）
```

### 3.3 依赖方向规则（解耦约束）

```
tools ──► converter / analyzer ──► engine / preprocess ──► utils
   │              │                        │
   └──────────────┴────────────────────────┴────────────────► utils（无上层依赖）
```

- `utils` 不依赖任何业务模块（注册器/校验纯函数）；
- `engine` / `preprocess` 互不引用，只依赖 `utils`；
- `converter` 依赖 `preprocess`（预处理配置）与 `utils`（校验）；
- `analyzer` 依赖 `engine`（compare 的推理）与 `utils`；
- `tools` 只依赖 `converter`/`analyzer` 与 `utils`，不直接触碰 engine/preprocess 内部；
- `engine/data.py`、`analyzer/hybrid_layers.py` 等为无状态纯函数，可脱离类独立测试。

## 4. 解耦机制

1. **Registry 注册器**（utils/registry_utils.py）：名称→对象映射，装饰器/函数调用
   双模式注册，重名显式报错（不用 assert，Python -O 下同样生效）；新增实现只需
   在模块内注册，工厂无需改动（开闭原则）。
2. **映射表前置校验**（utils/toolkit.py）：`TOOLKIT_PLATFORMS`（平台×版本）、
   `PLATFORM_DTYPES`（平台×dtype）、`TOOLKIT_ALGORITHMS`（算法×版本）、
   `ALGORITHM_DTYPES`（算法×dtype）等映射表实测维护，转换前先校验，
   避免走到 RKNN 内部报晦涩错误。
3. **模板方法收敛版本差异**：`BaseConverter.convert` 固定七步编排，
   `RKNNConverter` 用 `toolkit_version` 判断 1.x/2.x/3.x 的差异
   （quant_img_RGB2BGR、hybrid 签名、accuracy_analysis 签名、双文件产物）。
4. **惰性导入**：engine 经注册器按需导入（import converter 不拉起 onnxruntime/rknn
   重库）；`detect_toolkit_version` 按包名顺序检测（3.x → 2.x → 1.x）。
5. **无状态纯函数沉淀**：`engine/data.py` 的 load_image/preprocess_image、
   `analyzer/hybrid_layers.py` 的 parse_error_analysis/recommend_fp16_layers、
   `compare.py` 的 cosine_similarity/relative_error 均为纯函数，可独立单测。
6. **资源释放契约**：engine 基类声明空 `release()`，脚本侧统一调用释放。

## 5. 扩展指南（即插即用）

以下所有扩展场景，**现有模块的逻辑内容均无需修改**；仅标注「唯一触点」处
需追加一行（注册触发约定），其余零改动。

### 5.1 新增预处理风格

1. 新建 `rknn_toolkit/preprocess/model/<name>.py`：
   - 定义工厂函数并以 `@PREPROCESS_REGISTRY.register()` 注册（返回 PreprocessConfig）。
2. 若模型类型与预设名不同，在 `preprocess/build.py` 的 `_MODEL_PREPROCESS_MAP`
   登记映射（如 `'yolox': 'yolox'`）。
3. **唯一触点**：`preprocess/model/__init__.py` 追加一行 `from . import <name>`。

### 5.2 新增推理引擎

1. 新建 `rknn_toolkit/engine/<name>/`，含 `<name>_engine.py`：
   - 继承 `BaseEngine`，实现 `inference`（可选覆写 `release`）；
   - 工厂函数 `@ENGINE_REGISTRY.register()` 注册。
2. **唯一触点**：`engine/build.py` 的 `_ENGINE_MODULE_MAP` 或白名单登记（仅此例外）。

### 5.3 新增诊断能力

1. 新建诊断类（参考 loader/checker/compare/profiler 的形态，构造函数接收
   logger/engine 等依赖）。
2. 在 `analyzer/analyzer.py` 的 `RKNNAnalyzer.analyze` 增加一个 `use_xxx` 标志位，
   并在对应分支调用新能力。
3. **唯一触点**：`analyzer.py` 的 analyze 方法（追加一个分支）。

### 5.4 新增量化平台/算法/dtype 约束

- 在 `utils/toolkit.py` 的映射表（`TOOLKIT_PLATFORMS`/`PLATFORM_DTYPES`/
  `TOOLKIT_ALGORITHMS`/`ALGORITHM_DTYPES`）追加一行，转换前校验自动生效；
- **零触点**：纯追加，不改任何既有校验函数。

## 6. 新增模块约定清单

| 项 | 约定 |
|----|------|
| 命名 | 类内私有方法用前导下划线（模板钩子 `_xxx`）；公开函数/工厂不带下划线；注册名全小写 |
| 工厂 | 每模块一个工厂函数，签名与既有工厂对齐（logger/cfg/**kwargs 或位置参数+**kwargs） |
| 参数 | 家族/版本差异参数化，不为单一模型写死；缺省值与 RKNN API 原生缺省一致 |
| 注释 | docstring 采用「这是…的函数/类」句式 + Args/Returns 分节；行内注释说明形状与公式 |
| 校验 | 前置校验用显式 `raise ValueError`（不用 assert），错误信息含候选值 |
| 资源 | 原生资源在 `release()` 释放（置空引用），脚本统一调用 |
| 配置 | 新参数同步 `docs/` 对应 API 文档与映射表，注释写明缺省与语义 |
