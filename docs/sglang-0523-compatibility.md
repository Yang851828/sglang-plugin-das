# SGLang 0.5.23 插件兼容候选

用途：记录 `compat/sglang-v0.5.23` 分支的接口迁移、复制实现和验证边界。本文对应源码适配阶段，模型服务与发布验收另行记录。

## 输入与范围

| 项目 | 固定输入 |
| --- | --- |
| 日期与需求 | 2026-12-02，用户要求在新分支修改 plugin 以适配 SGLang 0.5.23 |
| 官方目标 | `release/v0.5.23` / `297e54fd105e974cdf401e5b4d20253a22c16f90` |
| plugin 起点 | `main` / `e26ad625a233cb55f1b26a70e0320bd3be3db46f`，包含 2026-11-30 未完成的兼容候选 |
| 分支 | `compat/sglang-v0.5.23` |
| adapter/kernel | `cf9ca3787ba5f916f00c7ab7f1ff93b519ed26b5`，配对 wheel 构建戳 `2611301710.gcf9ca3` |
| Python 与 SDK | Python 3.12.12、DTK 26.10、Torch 2.13.0、Triton 3.7.0、Transformers 5.19.0 |
| 运行方式 | 先在 `$VALIDATION_ROOT/site` 和 `wheel-site` 隔离验证，随后按用户要求升级容器全局包；旧 0.5.22 已归档备份 |
| 产物 | `0.3.2.dev78+hcu.261202.ge26ad6.dirty`，声明依赖 `sglang==0.5.23`；wheel 已完成隔离复验 |

三仓浅历史不用于推断完整祖先关系。源码基点、工作区差异和 wheel 哈希分别保存；安装成功和 Hook 数量不能代表模型数值正确。

## 迁移与处置

| ID / 原维护面 | 0.5.23 的变化与处理 | 实现 owner 与退出条件 | 验证 |
| --- | --- | --- | --- |
| C01 DSA 导入与转导出 | index cache、kpool metadata、量化入口和 CP helper 移动；集中恢复已核对的旧引用，指向同一规范模块对象，保留已有包装 | `compat/sglang_0523.py`、`compat/dsa_index_cache.py`；消费者完成直接导入迁移后移除旧别名 | 轻量导入、依赖错误传播、重复安装和包装保留回归；真实入口 |
| C02 DSV4 KV 与 metadata | cleanup、KV writer、FP4 writer、attention metadata 和 dequant 目标移到实际 owner；dequant 新旧参数及布局参数一致 | `compat/dsv4_kv.py`、`current_v4/hcu_backend/integration.py`；上游 HCU owner 满足布局与数值要求后退出 | 注册目标解析、实际 apply；完整 KV round-trip 尚待模型范围验证 |
| C03 旧 compressor 计划 | `compress_old` 被删除；旧计划的 int32 seq_lens / 四个 uint32 字段不能替换为新版带物理 slot 的计划 | 插件自有 `legacy_compress.py`、`legacy_compress_triton.py`；与新版 `compress.py` 的计划类独立 | C4/C128 decode 输出和状态对拍、计划原地 copy、CPU/设备端 prefill 计划、Norm/RoPE Graph |
| C04 legacy native 资源 | 保留旧执行路径需要的源文件；HCU CPU 计划使用独立 C++ 编译单元，设备端计划使用等价的 Triton 索引构造；非 HCU 旧 JIT 资源单独命名以免缓存冲突 | `hcu_backend/csrc/legacy_compress*` 等资源；RLC/旧调用者全部迁移到新计划后移除 | 源文件和 wheel 包含性核对；CPU planner 实际编译及数学测试 |
| C05 已删除的注册目标 | 删除旧 SparsePrefillWorkspace、旧 compressor 两个 metadata/mixin seam、生产树中删除的 FP4 read helper 的 REPLACE；删除已无生产模块的三个 quant_k_cache 兼容导出。插件内部实现和调用者仍保留 | `integration.py`；这些目标不在 0.5.23 生产树中，不创建空目标迎合 Hook | 迁移前后目标差异与真实加载，目标合同固定本版本 |
| C06 compressor 独立 Hook | 旧 `compress_hip` 独立 softmax-pool consumer 已删除，退役其 Hook；Norm/RoPE Hook 迁移到实际 `dsv4.rope` owner | `layers/attention/dsv4_compressor.py` | 无旧路径跳过；Graph 数学测试 |
| C07 模型与 DSpark 绑定 | 模型取消 MoE helper 和 `_is_hip` 的若干转导出；从实际 owner 显式导入，保留 DSpark `_required_globals` 的缺项报错 | `execution/core.py`、`speculative_dspark_worker.py` | 完整 general plugin 注册；未执行 DSpark 模型或 PP 推理 |
| C08 P/D 与打包 | zmq 直接导入；版本依赖固定到 0.5.23；native 资源继续通过既有 `csrc/*` 规则打包 | `disagg/transport_mooncake.py`、`pyproject.toml` | wheel metadata、资源、隔离父进程加载 |
| C09 其他维护面 | 顶层 register 的其他模型、registry、named resolution、JIT overlay 和 adapter 组合接线保留。未逐条执行所有模型分支 | 原有各模块；完整服务和质量矩阵通过前不晋升 last-good | 入口覆盖与具名 seam 验证仅覆盖加载合同 |
| C10 FP8 dense mxscale | 原有 `fp8_mxscale.register_hooks` 检测到上游已具备八项配置/状态符号及 `_maybe_prepare_dense_mxscale`，沿其既有 guard 返回；因此不再注册 `aiter_w8a8_block_fp8_linear` 的额外 wrapper | 仍使用上游实际配置与 GEMM consumer；未修改 provider 选择，未据加载宣称性能接管验收 | 源码及同 plugin 基点的跨版本目标差异；该 GEMM 模型数值/性能待测 |

旧压缩源文件来自固定 0.5.22 基础镜像中 SGLang 包，原文件哈希和修改方式见 `hcu_sglang/models/deepseek/current_v4/hcu_backend/csrc/legacy_compress.source.json`。原来源文件中的声明和注释保留，未补造来源版权头；许可沿用 `licenses/sglang-das.LICENSE`。旧 CUDA JIT 分支和 legacy online-c128 尚未完成本分支验收。

## 验证矩阵与复现

| 行 | 选择原因与实际配置 | 命令 / 证据 | 状态 |
| --- | --- | --- | --- |
| V01 | 轻量别名层不能导入厂商栈、不能吞外部依赖错误或覆盖已有包装 | `python3 -m unittest discover -s tests -p test_sglang_0523_compat.py -v` | passed，3 项 |
| V02 | 真实 entry point、完整顶层 register、实际 Hook apply、零缺失目标跳过 | `$VALIDATION_ROOT/validate_import.py`、`logs/import-06.log` | passed，777 registered / 777 applied，无 fatal/skip |
| V03 | legacy 与当前计划 ABI 独立、C4/C128 数学及状态写回、Graph 重放使用新输入 | `python3 tests/runtime/sglang_0523.py -v`；在完整插件 apply 后重复执行，`logs/source-07.log` | passed，4 个测试，无错误/失败；数学阈值 rtol/atol 均为 5e-5，状态写回逐元素一致 |
| V04 | native CPU/设备端 prefill planner，4x/128x、带 prefix、Graph padding | 同 V03；`logs/runtime-*.log` 保留修复前编译失败 | passed，CPU/设备端各覆盖 4x/128x 与 padding 开关；未跑 legacy online-c128 |
| V05 | Python 语法、来源合同与运行时闭包 | `python3 ci/l0_gate.py`、`git diff --check`、`tools/build_guide.py --check` | passed；导览另检查桌面/390px 窄屏截图、横向表格容器、搜索/无结果、目录、移动菜单、复制反馈与历史返回 |
| V06 | wheel 的依赖、native 源码资源和实际导入来源 | wheel 解包后使用 `$VALIDATION_ROOT/wheel-site`，排除源码路径；`wheel-result.json`、`logs/wheel-validate.log` | passed，777/777，5 个具名回调；严格目标合同与 4 项运行时回归通过 |
| V07 | 全模型、KV 生命周期、TP/PP/EP、Graph 全链、准确率、性能 | 需要具体 checkpoint、部署配置和负载 | pending，未执行，不属于本次加载通过结论 |
| V08 | 方法工具全套 CPU unittest | Windows 执行 `unittest discover -s tests -v` | 未完成：符号链接用例报错，后续临时 Git 子进程长时间未结束，已停止本任务的全套运行；不记全套通过。V01 定向用例另行通过 |

同一 plugin 基点在容器原 0.5.22 栈完整加载为 783/783；按照 C05/C06 退役五个不存在的目标，按 C10 沿既有上游能力 guard 减少一个额外 wrapper，并映射已搬迁的目标，得到 777 个预期目标。该独立映射与源码、wheel 的实测集合逐项相同；合同为 `tests/contracts/hcu_sglang_0523_targets.json`。原 0.5.22 来源合同未改写其旧目标，新增版本索引指向本合同。

本次 wheel 为 `hcu_sglang_plugin-0.3.2.dev78+hcu.261202.ge26ad6.dirty-py3-none-any.whl`，3599068 字节，SHA-256 为 `662376cf90595745fb3d9a0d1266ba232cf607bb4b654fd0be8eb77a10739aab`。`dirty` 表示该 wheel 构建时源码尚未提交；后续 Git 提交不改变既有 wheel 标签。已核对 wheel 中的 24 个本轮运行时文件与候选源码摘要一致，摘要保存在 `$VALIDATION_ROOT/inputs/candidate-files.json`。

数学覆盖：decode batch=2，C4/head_dim=128 与 C128/head_dim=512；Norm/RoPE Graph 为 batch=2、head_dim=128、RoPE dim=64，并在 replay 前更新输入和计划。未将这些范围外推到所有 dtype、模型或并行组合。冷启动的 adapter 仍有 FLA/RMSNormOp/SwiGLU 接线告警，属于后续模型部署前需核查的组合兼容项；本次不修改 adapter 仓库，也不把 general plugin 加载通过解释为其全部分支正常。

使用与基础镜像一致的 DTK/Torch 和 CPython ABI 复用现有 adapter/kernel 与 SGLang wheel，不在验证目录拉取公网 CUDA Torch。日志、版本、原来源哈希和测试范围与本次源码差异配对；未验证的 lane 不继承历史结果。

## 容器全局升级（2026-12-02）

用户明确要求将 NMZ-16 容器全局升级到 0.5.23，并授权推送适配分支。已核验四个 wheel 的哈希和配对关系，备份旧四包的 11489 个文件后统一卸载，使用 `--no-index --no-deps` 离线安装。旧包归档为 `$VALIDATION_ROOT/global-install/before/old-packages.tar.gz`，68342755 字节；版本及文件清单同目录保留。

| 全局包 | 安装后版本 |
| --- | --- |
| SGLang | `0.5.23` |
| hcu-adapter / sgl-kernel | `0.0.0+dtk2610.torch2130.2611301710.gcf9ca3`，严格配对 |
| hcu-sglang-plugin | `0.3.2.dev78+hcu.261202.ge26ad6.dirty` |

Torch、Triton、Transformers 的安装版本与升级前一致。全局复验清除 `PYTHONPATH` 和 `HCU_ADAPTER_HOST` 覆盖，从 `/usr/local/lib/python3.12/site-packages` 加载四个组件，同一目标合同下 777/777 Hook、5 个具名回调、4 项运行时回归均通过。附加 SiLU×Mul 的最大绝对误差为 `9.5367431640625e-07`，输入保持不变；SGLang Rust TreeCore `.so` 导入通过。结果记录为 `$VALIDATION_ROOT/global-result.json` 和 `logs/global-validate.log`。首次附加 SiLU 探针误将输入/输出参数顺序写反，失败日志另存 `logs/global-validate-01.log`；探针已按 `silu_and_mul(input, out=...)` 修正，不修改已安装算子来迎合测试。

本分支仅承诺已执行矩阵覆盖的范围。未发布镜像，未启动模型服务；原 0.5.22 归档及 2026-11-30 的失败记录保留，未将安装与加载通过声明为模型服务 last-good。
