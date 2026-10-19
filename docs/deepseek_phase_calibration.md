# DeepSeek 分阶段校准（v8）

v7 的空回复和请求长尾已定位到阶段预算未区分、默认高强度推理，以及读取超时不等于请求总时限。另一个可修复的负迁移路径是检索把通用类名 `Model` 当作相似性证据。

新协议为 `replay-ordered-fp32-ieee-v8`，公平运行配置显式设置 `llm_policy=phase-v1`；旧 v7 数据、缓存和 memory 保留，不回填。以下预算在四组中相同，M+/O+ 开关只决定哪些阶段实际发生。

| 阶段 | 输出 token 上限（含推理） | 推理 | 单次请求总时限 |
| --- | ---: | --- | ---: |
| 生成 | 65536 | low | 240 秒 |
| 优化 | 65536 | low | 240 秒 |
| 修正 | 32768 | low | 180 秒 |
| 瓶颈分析 | 8192 | 关闭 | 90 秒 |
| 反思 | 4096 | 关闭 | 45 秒 |
| 生成测试 | 8192 | 关闭 | 90 秒 |

这些是实验预算，不是 API 上限。官方允许的 max_tokens 上限为 393216；默认开启 thinking/high，短回复也可能先消耗推理预算。[官方参数](https://api-docs.deepseek.com/api/create-chat-completion/)和[推理模式](https://api-docs.deepseek.com/guides/thinking_mode/)是本次参数依据。

请求使用可取消的异步 HTTP 操作；总时限包含 SDK 重试及等待，超时后取消并关闭 client，不遗留后台请求线程。连接时限最多 15 秒，读取空闲时限最多 60 秒；最多一次传输重试，仍受同一个总时限约束。四候选继续并发调用，不因空回复或错误代码偷偷增加采样。HTTP 总时限受更小的 `llm_timeout_s` 进一步限制，生成/优化阶段本身的外层进程时限继续生效。

`LLMResponse` 和缓存现在保留 `response_id`、`finish_reason`、`elapsed_s`、阶段及请求预算。每个 arm 的 `llm_request_events.jsonl` 保存实际请求的结束元数据或错误类型；cache event 标记命中并携带原始请求元数据，避免把回放当成一次真实请求。日志不再打印整个回复对象或推理内容。

## memory 适用性

`Model`/`ModelNew` 不再获得类名相似加分。相同环境本身不足以证明任务相关；检索要求具体算子重合或源程序相同，忽略仅 reshape/transpose/cat/normalization 的泛化重合。有性能测量、转换标签且匹配同一已知瓶颈的非失败动作仍可跨算子迁移。无合适证据时允许空检索，继续写入本任务证据，不能为了“用上 memory”填入不相关经验。

回归验证拒绝 GEMM/无算子提示经验流入 LayerNorm，同时保留不同任务间的 conv 经验。另对 v7 真实 store 做了独立的仅先前任务回放：task 40 不再检索 task 1/5，task 83 仍可检索 task 82，结果在校准目录的 `retrieval_replay.json`。该筛选减少明显不适用的引用，不保证消除负迁移或提升平均 speedup，仍需新批次四组对照。

## 运行校准

```bash
# 仅运行固定提示 API 校准；不是 16 任务实验，更不会启动全量。
python scripts/calibrate_deepseek.py \
  --batch runs/l1_2x2_pilot_v7_20261019T031942Z_41082 \
  --output runs/<fresh-calibration>
# 可加 --verify-task97 --gpu-id 3；要求四次、间隔 60 秒的连续空闲样本。
# --resume 仅复用同一提示、同一策略的已完成案例，不重抽样。
```

校准包含原始 attention/task64 生成提示、v7 LayerNorm/池化优化提示、真实瓶颈分析提示和真实反思提示。9 条真实响应均非空、finish_reason=stop；代码样本均通过 Python/FP32 源码约束检查，分析与反思 JSON 可解析。生成/优化用时 37.7–154.3 秒；分析 5.2 秒，反思 5.7 秒。此前 attention 的失败没有在此次四个新回复中重现。小样本不构成空回复率为零或长期可靠的证明。

校准目录：`runs/deepseek_phase_calibration_20261019`，保存原始提示、回复、逐案例元数据和 GPU 测试日志。GPU 正确性结果保存在该目录最终 `report.json`：四个原始 attention 候选中 3 个通过，候选 0 因共享内存需求 663680 字节超过 A30 的 166912 字节上限被拒绝。未修改失败候选或增加采样。脚本严格检查所有 GPU 候选，所以本次退出码为 1，表示并非四个候选全部通过；API 预算/结束状态检查全部通过。生产生成流程按既定候选顺序可选到候选 1，本次不声称每个生成候选都正确。

**173 项相关回归通过**。独立回归覆盖空正文和 finish_reason 的缓存往返、不同推理参数的缓存隔离、超时取消且无残留任务、错误不缓存、环境策略隔离、无关经验筛除及相关经验保留。v8 的 16 任务诊断入口仍是 `scripts/run_l1_2x2_pilot.sh`；新协议必须用新 batch，不能把校准样本混入 v7 的对照结果。尚未重跑新协议的完整 16 任务四组对照，未启动全量实验。
