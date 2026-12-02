# GLM5.4 LoopLM 的 HCU 接入与验证

> **本文用途**：记录 SGLang 0.5.23 下 GLM5.4 的模型接入、权重与状态契约、实际验证范围。已完成小规模验证与完整 checkpoint 的 TP8 启动和部分固定子集评测；各项结论以对应版本和范围为准。

## 输入与实现边界

固定 SGLang `297e54fd105e974cdf401e5b4d20253a22c16f90`、adapter `cf9ca3787ba5f916f00c7ab7f1ff93b519ed26b5`、plugin 基点 `28a27a7ec5ebe1baf79861ed2735f7f7a63aebb1`。来源为用户提供的 `sglang-glm-5.4-1129.patch`，其 SHA-256 为 `a15d6f017956a47341838a9b4c6e086d6854f4406a16f4c526887d22e1ed7b07`；补丁基线为 `d3bc4d8b0f63f0eee46bfa69e460073a00b04591`，不能直接覆盖当前引擎。

本轮采用插件自有 config、模型、加载辅助函数和 attention 后端，复用已有 HCU GLM5-Next 的投影、MoE、RoPE 与缓存接口。官方引擎及 adapter 源码没有修改；两份原始补丁保持原样。复制函数与许可的来源见 `hcu_sglang/models/glm_loop/source.json`。NVIDIA 专用 GEMV、FlashMLA 双 bank JIT、TRTLLM/MegaMoE 优化和补丁中其他模型的变化没有导入。

真实模型为 Channel-FP8 checkpoint，索引含 118980 个 tensor、142 个 shard，逻辑 tensor 总字节数为 757154457988。配置 SHA-256 为 `722cd87052a9115d1899d7ec248e345a9261282ca81e889dbeb0919f62d2d3ae`，索引 SHA-256 为 `26634db6d0c86fdfcd3d29abf2c353647db897bf81202a18dcc62af81274458e`。未对全部权重正文计算哈希，也未将私有模型路径或权重加入仓库。

| 模块 | 本轮实现与 shape 契约 |
| --- | --- |
| 配置/模型入口 | `glm_loop`、`glm_loop_text`、`glm_loop_vision`；模型为插件自有 `GlmLoopForConditionalGeneration` |
| 层位 | 26 + 28 + 24 = 78 个物理层；26 + 2×28 + 24 = 106 个执行层位；54..81 分别复用 26..53 的参数，物理 coda 54..77 映射到执行 82..105 |
| Attention | 实际配置 64 heads，Q 非 RoPE/RoPE 维度 192/64，KV latent 512，输出 value 256；吸收后的 query 为 `[tokens, local_heads, 576]`，缓存行为 `[slots, 576]` |
| MLA 吸收权重 | Channel-FP8 `kv_b_proj` 按通道 scale 直接解码为 BF16，再拆为 K/V 的 BMM 权重；保留原 FP8 投影参数，不做逐张量重数量化 |
| 共享权重 | 独立 layer/attention/KV 对象，共用 Parameter；只对首轮所有者做量化后处理，再重绑别名的参数、scale/buffer、router correction bias 和 MLA 派生张量 |
| Top-K | 保留 checkpoint 的 full/shared 模式；首轮每个循环层位保存实际使用的 Top-K，后轮按相同 offset 读取，避免被相邻新 anchor 覆盖；每个 forward 结束清空状态 |
| Damp gate | 每轮独立 `[1, hidden_size]` weight 和 `[1]` bias；无参数 RMSNorm → sigmoid → `x + beta * (z - x)`；循环边界先物化 residual 和 FFN reduction |
| 双 KV bank | 首轮对应层的 Top-K + 后轮本层最近 128 个因果位置；两个 bank 中相同 token 位置保留为不同 key，通过一次联合 softmax 归一化 |
| 缓存 | 当前使用 BF16 KV 与标准 full-length 池，106 个执行层位均有独立缓存；后轮读取仍限制 128。尚未接入补丁的 28 层 Hybrid SWA 容量优化 |
| HCU 双 bank | PyTorch 正确性路径以 4 个 query 为块，FP32 累积并转换回 query dtype，避免一次物化全部 prefill 的候选 KV；不是性能优化或速度结论 |

当前限定 `index_topk=2048`、`index_kpool=1`；其他 Top-K 在启动前拒绝。当前 BF16 KV 限制独立于 FP8 权重格式。启用 `fp8_e4m3` KV 不在本轮支持范围，后端会明确报错。

## 运行与复验

对应 Skill 为 [hcu-plugin-dev](../skills/hcu-plugin-dev/SKILL.md)，输入为上述固定源码、模型配置/索引、容器与设备，交付边界为插件接入和下述验证。完整模型、MTP、并行或性能应单独追加验收。

在已装配套 adapter/kernel 和 SGLang 0.5.23 的 HCU 环境使用以下变量；`HCU_SLIMQUANT=0` 避免 adapter 与 plugin 同时注册 SlimQuant provider，`SGLANG_USE_LIGHTOP_CHANNEL_FP8=1` 选用本次实际对拍的 channel-FP8 GEMM。

```bash
export HCU_SLIMQUANT=0
export SGLANG_PLUGINS=hcu
export SGLANG_USE_LIGHTOP_CHANNEL_FP8=1
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export HCU_PLUGIN_RUN_GPU_TESTS=1
export GLM_LOOP_CONFIG="$MODEL_PATH/config.json"
# $PLUGIN_ROOT 指向本分支的完整源码；$MODEL_PATH 为只读 checkpoint。
cd "$PLUGIN_ROOT"
python3 tests/runtime/glm_loop.py -v
python3 tests/runtime/glm_loop_engine.py --output-dir "$VALIDATION_ROOT/tiny-channel-fp8" --verify-dispatch
```

`HCU_PLUGIN_RUN_GPU_TESTS` 未显式启用时，GPU 用例跳过，不能记作 GPU 验证通过。正式安装后的服务不依赖源码 `PYTHONPATH`；候选源码测试必须核对其模块来源，避免实际读到已安装的旧 plugin。

## 单机 8 卡服务脚本

启动入口为 [launch_tp8.sh](../examples/glm54-fp8/launch_tp8.sh)。按 [hcu-plugin-install](../skills/hcu-plugin-install/SKILL.md) 的入口约定，在已安装 SGLang 0.5.23 和本轮 plugin 的 HCU 容器内执行。按用户要求，模型路径、8 个卡号、Python、端口及所有启动参数均直接填入脚本；不读取 `.env`，不使用变量或追加参数。

dev80 交付脚本清除源码 `PYTHONPATH`，使用已安装的新版 plugin。模型挂载到 `/models/GLM-5.4-1119-Channel-FP8`，部署目录挂载到 `/workspace/glm54-deploy`；不依赖开发机路径。此前按用户要求指定共享源码的启动方式保留在历史开发记录，其验证不能直接作为新 wheel 的加载证据。

```bash
bash examples/glm54-fp8/launch_tp8.sh
```

脚本为 TP8、EP1、PP1、DP1、attention CP1，BF16 KV、text-only、page size 64、上下文 1048576、prefill chunk 8192、最大运行请求 64、静态显存比例 0.80、AITER MoE、NCCL all-reduce；总 KV 容量由框架自动预算，indexer workspace 为 0.25 GiB。关闭 shared-expert fusion 与 CUDA Graph，不启用 MTP。权重量化由 checkpoint 的 compressed-tensors 配置决定，模型仍要求 Top-K=2048、index_kpool=1。监听 `0.0.0.0:30000`，日志通过 `tee -a` 保存到部署目录。配置 1M 上下文不是完整 1M 输入的容量承诺。

脚本没有条件判断、卡号检查、命令打印或 DRY_RUN；运行即启动服务。当前交付只调整挂载路径和源码覆盖，模型参数来自已执行的 TP8 配方。完整 TP8 的历史源码验证见文末；新 wheel 的构建与隔离加载结果单独记录。满上下文、64 并发负载和性能仍未验收。

## 验证记录（2026-12-02）

固定环境为 DTK 26.10、gfx938、Python 3.12.12、HIP Torch `2.13.0+dtk2610.2611161236.g6ac259`、Triton `3.7.0+dtk2610.torch2130.2611112110.g9fffd4`、Transformers `5.19.0`。测试使用用户任务选定的空闲 HCU，不停止其他进程。

| 验证 | 已执行结果 |
| --- | --- |
| 定向回归 | 19 项，通过且无跳过；覆盖 CPU 状态/接口、HCU 数学、Graph 与真实 tokenizer/权重片段 |
| 全量插件注册 | 783/783，新增目标与 0.5.23 基础合同的并集严格匹配 |
| 真实配置与入口 | AutoConfig、ModelConfig 的 MLA 形状及自有模型入口解析通过；78/106 层与 28 对共享关系符合实际 config |
| CPU 契约 | checkpoint 层名/coda/MTP 排除、配置往返、Top-K 配对/清理、gate 数学/缺失拒绝、参数重绑、窗口归属、联合 softmax 与全 mask 行均通过 |
| HCU 数学/Graph | BF16 query `[2,8,576]`、latent value 512、128 窗口；与独立 FP64 参考对拍，Graph 更新 query、位置、Top-K 与当前 bank 后重放通过 |
| 真实 Channel-FP8 片段 | 读取物理层 26 的 `kv_b_proj.weight` `[28672,512]` 与每输出通道 scale `[28672,1]`，经 native compressed-tensors 建参/后处理/实际 GEMM，与独立解码计算对拍通过 |
| 缩小模型完整前向 | 候选源码与全局 wheel 均通过；Channel-FP8、TP1、text-only、Top-K=2048：131 token 冷缓存与命中 128 token 的请求均生成 `[50,50,50]`，输出 logprob 完全一致（断言阈值 0.01）；CPU trace 实际记录 6 次双 bank 调用 |

数学阈值：FP32 joint attention 对 FP64 参考为 rtol=2e-5/atol=2e-6；BF16 Graph 为 rtol=0.015/atol=0.008；channel-FP8 原生投影沿用已建立的 per-token/per-channel 量化 GEMM阈值 rtol=atol=0.025。

小模型执行同时修复了旧包装与 0.5.23 的接口差异：NPU communicator 改为按实际平台加载；Indexer 接收并校验 config；MoE helper 直接导入现 owner，TopK 使用已解析的 SharedExpertsConfig 并绑定 runner；KVCacheConfigurator 转发新增 draft layout，LM-head 转发新增输出缓冲 `out`；ScheduleBatch 快照沿用原生字段并保留插件的 DP/CP 状态；前缀缓存 gate 使用新 owner，遍历交回原生实现，仅扩展 full-only validator。GLM Loop 当前强制分离 shared expert，尚未验收 shared-expert fusion。

RoPE 的 HIP JIT 路径保留 FP32 sin/cos 缓存，显式 LightOp 分支继续使用其自身 dtype 契约。未据此声称 NPU 或其他模型完整服务已经验收。

缩小 fixture 为 hidden=128、4 个物理层/6 个执行层位、4 个 routed experts，序列长 131，生成 3 token。Triton MoE 使用 fixture 目录内的显式配置 M/N/K=16/32/64、4 warps、1 stage，通过原生 `SGLANG_MOE_CONFIG_DIR` 加载；该配置仅覆盖 E=4、N=256，不是完整 GLM5.4 的调优结果。测试保留真实 Top-K=2048，未将其缩为 8；Top-K=8 的试验在 FP8 和 BF16 下均产生冷/热缓存不一致，当前集成明确拒绝这一未支持形状。原默认 Triton 配置在 gfx938 需要 144 KiB shared memory，超过 64 KiB 上限；LightOp 对此缩小 shape 未给出配置，两项失败均保留，未声称其验收通过。

## 未验收与回退

- 用户要求完整模型稍后测试，本轮不加载完整 757 GB checkpoint，不声称真实模型答案、准确率、吞吐或 TP8 已通过。
- MTP/draft、PP/CP/DCP、P/D 分离、HiSparse、缓存层切分及 two-batch overlap 未接入本模型，启动校验明确拒绝相应组合；多模态端到端协议、TP/EP、完整 checkpoint 加载与全模型 Graph 仍需验收。
- 当前 full-length 池的容量不同于来源补丁的 Hybrid SWA 配方，不据此复用其可容纳 token 数或性能数字。BF16 KV、短上下文、关闭全模型 Graph 是后续首次模型验证的起点。
- 关闭插件会回到 SGLang 0.5.23 当前有效基线，该基线没有本模型入口；不能把“停用插件”写成 GLM5.4 仍可运行的回退。安装制品替换前保留已验证 plugin wheel。

当前目标索引的 `0.5.23` 指向 GLM Loop 扩展合同；`0.5.23+compat_only` 保留此前 777 目标的兼容基线，旧合同内容不改写。

原始过程、失败与最终结果保存到任务的 `$VALIDATION_ROOT`；真实模型 config/index 与结果没有作为共享测试 fixture 入库。

## 容器安装复验

已在本轮指定的 NMZ-16 容器全局安装 `hcu-sglang-plugin==0.3.2.dev79`；SGLang 保持 0.5.23，adapter/kernel、Torch、Triton 和 Transformers 版本不变。wheel 为 3642521 字节，SHA-256 为 `50bc84bb67758fdf841a2eee9f0551b78e704c09fb7373ebd188e7d0e40da723`。wheel 的 1003 个运行时文件已与候选源码和实际安装目录逐字节比较；本地源码另做 Windows 换行归一化比对。

清空 `PYTHONPATH` 后，新进程从 `/usr/local/lib/python3.12/site-packages/hcu_sglang` 加载，783/783 Hook 与 19 项回归均通过、无跳过；同一小模型生成、128-token prefix 命中、logprob 一致性与 6 次双 bank dispatch trace 也通过。全局结果为 `global-validation-result.json`、`global-tiny-channel-fp8-final/result.json`、`installed-versions.json` 和 `wheel-manifest.json`，位于任务证据目录，原始日志与 trace 不纳入 Git。最终打包只清理了两个源码文件末尾多余空行，已核验 AST 不变，并对最终 wheel 再次执行同范围全局复验。

旧 plugin 文件/metadata 已备份，旧 dev78 wheel 保留为安装回退；回退只恢复此前 0.5.23 插件兼容基线，不提供本轮 GLM5.4 模型入口。本轮没有启动持久服务或更改其他节点的软件。

## NMZ-16 完整 TP8 固定配方冒烟（2026-12-02）

本节为用户后续授权的完整模型验证，区别于以上小规模与 wheel 安装阶段。实际从用户指定的共享源码工作树加载 plugin，保留已安装 dev79 的入口元数据。启动时修复 `distributed_backend.py` 的旧 NPU 参数与导入，使通信组构造 ABI 对齐固定 0.5.23；14 项相关回归通过。官方 SGLang、adapter 与 kernel 未修改，已安装 wheel 未重建，本次源码补丁未提交。

固定配方为 TP8/EP1/PP1/DP1、text-only、AITER MoE、BF16 KV、DSA、总缓存 8192 token、上下文配置 4096，关闭 CUDA Graph。完整 142 个权重分片加载完成，日志所列各 rank 权重内存约 90.17 GB，BF16 KV 池约 0.98 GB；北京时间 17:38:17 就绪。该数据来自实际日志，不作为其他配置容量估计。

| 验证项 | 本次结果 |
| --- | --- |
| 健康与模型身份 | `/health` 为 200，`/v1/models` 返回本次模型名 |
| 短请求 | 算术冷/重复请求均返回 `2`；中文首都问题返回 `北京` |
| SSE 与长于窗口的输入 | 两次 157-token 输入均流式返回 `HCU54`，正常 `[DONE]` 和 `stop` |
| 前缀复用 | 重复请求日志记录命中 128-token 前缀缓存，最终答案一致 |
| 服务状态 | 最终采样仍健康，按用户要求保留运行 |

预热中存在 allocator OOM 分配警告，随后完成预热并通过这 5 个功能请求；本次不认定满上下文、并发负载、长期稳定性、完整准确率或性能通过。早期 SIGPIPE 和 NPU 导入失败、两轮资源等待均保留原始证据，不用最终成功覆盖历史失败。

原始请求、响应、SSE、实际配置、源补丁和日志在本次私有 bench 证据目录保存，`service-summary.json` 为汇总；节点实际位置由工程环境记录提供。源码模式与此前 wheel 字节身份分别记录，不将本次 TP8 结果归入未包含该通信组修复的 wheel。

## 扩大配置后的固定子集评测（2026-12-02）

用户指定模型上下文上限 1048576、prefill 8192 和最大运行请求 64。新增配置预热先在 indexer 临时缓冲申请处失败，降低物理 KV 占比与缓冲大小后，进一步暴露 AITER 首次 forward 重排替换 Parameter 后的循环别名断开。修复与验证步骤见 [开发记录](hcu-sglang-development.md#2026-12-02-glm54-aiter-延迟重排与循环参数共享)。仅同步重排后的权重对象和布局标志，不改变权重量化格式、scale、Top-K、双 bank softmax 或 KV 契约。

| 分支或检查 | 本轮证据与边界 |
| --- | --- |
| AITER W8A8 FP8/INT8 延迟重排 | 原生 quant-info → 自有 AITER 权重消费者；CPU 回归覆盖首轮/后轮先执行及三个执行层，Parameter 身份一致、两份权重各重排一次、原存储释放。shuffle 数学使用替身，不作为 vendor 数值对拍 |
| 已有 GLM 数值/状态测试 | 20 项零失败、零跳过，包含现有 GPU/Graph 和真实 checkpoint Channel-FP8 MLA 投影；不扩展为完整 MoE shape 覆盖 |
| 本次完整 TP8 | attempt-07 于 19:28:58 就绪，新算术请求正确正常 stop，实际参数核对通过；物理 KV 173440 token / 20.601 GiB，逻辑 1M 上限不代表单次完整 1M 输入可运行 |
| 固定子集 | GSM8K / HumanEval / MATH-500 Level 3 各 100，AA-LCR 30，WikiText v2 test 62 个文档；官方源 revision、样本 ID、哈希、请求与响应保存在任务私有评测目录 |
| NV 参考 | 缺原始配置、样本 ID、运行库哈希与 judge，用户授权先做非配对参考；不能据分数差异作 kernel 精度归因 |

OpenCompass 0.5.5 安装在独立 CPU 评测环境，服务的 HCU Torch 与 Transformers 保持原版本。生成使用 temperature=0、top_p=1、seed=31、reasoning_effort=low、每题一次、最大输出 32768 token；输入不截断。原始 content 保留，评分按固定后处理移除最后一个闭合 `</think>` 之前的推理。AA-LCR 按用户选择仅生成答案，待统一 judge 后评分；HumanEval 在无网络、无 GPU、只读、受 CPU/内存/PID 限制的容器内评分，正负控制验证通过。WikiText 用原生输入 logprob 衔接固定 lm-eval v2 的预处理和 word/byte 聚合，小请求输运已验证。

本轮评测随后按用户要求停止并关闭服务。固定 100 道 MATH-500 Level 3 题的原生得分为 96%，GSM8K 原生得分为 90%；这两项均完整保存。GSM8K 未命中项的提取差异仅作补充诊断，不改写原生分数。HumanEval 未完成，AA-LCR 尚未生成；WikiText 的前缀长度探针仍有待归因差异，不作精度对齐结论。NV 缺少同样本与同评分配置，以上仅为非配对参考。预热仍有 allocator OOM 重试警告；64 请求负载、完整 1M 输入、长期稳定性及完整模型数值对齐均待后续专项验证。
