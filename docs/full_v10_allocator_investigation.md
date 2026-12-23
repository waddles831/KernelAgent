# V10 全量实验：基线计时显存碎片

源批次：`runs/l1_2x2_full_v10_20261020T022739Z_2743523`。

O−M− 的 task38、39、87 均通过 5/5 正确性测试，但 `torch.compile`
基线在 Triton `do_bench` 的时间估计循环中 OOM。失败位置为
`triton/testing.py:160`，不是首次预热调用 `:149`。

首次预热释放大输出后，`:152` 分配 256 MiB 清缓存缓冲区。分配器可能将
8 GiB 的空闲块切分，留下 7.75 GiB 无法释放的余块，无法满足下次连续的
8 GiB 输出分配。这是评测侧资源管理缺陷，不能计作候选数值错误。

在当前 M+ 子任务完成后，隔离原 GPU 上的正式工作，使用原任务定义、
原尺寸、FP32 IEEE 和原 `torch.compile` 基线，分别在全新进程中测试：

| 任务 | 预热后分配缓冲区 | 预热前分配缓冲区 |
| --- | --- | --- |
| 38 L1Norm | OOM | 通过 |
| 39 L2Norm | OOM | 通过 |
| 87 Pointwise Conv2d | OOM | 通过 |

原始证据位于该批次的 `allocator_probe/`：`task{ID}_{after,before}.json`
保留各阶段 allocated/reserved/inactive-split 统计，`conclusion.json` 汇总结论。
本次验证只证明执行和分配结果，不提供正式 speedup。正式 runner 已自动恢复。
`boundary.json` 记录约 292.49 秒调度暂停，其中一部分与正在完成的正式子任务重叠；
成本报告应单独列出该暂停，不能把全部暂停时间直接从任务耗时扣除。

修复选项为 `evaluate_one --benchmark-cache-policy preallocate`：在任何计时
预热前分配正常的 Triton 清缓存缓冲区，并在全部交替计时中复用它。
保持基线、候选、原尺寸、清缓存操作和计时算法一致。默认值 `legacy` 不改变
正在进行的 V10 实验。单元测试覆盖预分配顺序、缓冲区复用、异常后恢复驱动
以及 legacy 路径不分配缓冲区。

修复已通过原候选的完整评测补测。独立批次为
`runs/l1_2x2_full_v10_20261020T022739Z_2743523_cache_prealloc_supplement_v1`，
使用原始候选与任务文件的字节副本，哈希与原评测记录一致，模型 API 调用为 0。

| O−M− 任务 | 正确性 | 交替计时样本 | 补测 speedup |
| --- | --- | --- | --- |
| 38 | 5/5 | 基线、候选各 3 次，取中位数 | 0.974616× |
| 39 | 5/5 | 基线、候选各 3 次，取中位数 | 1.007955× |
| 87 | 5/5 | 基线、候选各 3 次，取中位数 | 1.558650× |

`audit.json` 核对正确性、计时中位数、speedup 比值、FP32 设置和文件哈希，
未发现问题。其余三组的对应 9 项补测在计划中保持 pending，等待源任务产物；
尚不能声称完成四组修复后对比。该补测另一次调度暂停记录在源批次
`allocator_probe/supplement_boundary_*.json`，正式 runner 已自动恢复。

补测应保存为独立批次，引用原候选哈希，采用相同修复覆盖四组相应任务，
不覆盖原始失败记录。只修测量而不重新运行 M+ 轨迹时，后续 memory 仍来自
原始测量；报告须保留此限制，不能宣称已获得修复后完整的自进化轨迹。

task76 的失败另行保留：其候选包含 `BLOCK_M=64` 的配置，却没有通道维度
分块，最多写入 128 个输出通道中的 64 个。最终仅通过 1/5 正确性测试。
不能手工修候选后替换固定协议的失败结果。运行时实际选择的 autotune 配置
尚未独立复现，代码覆盖缺陷与数值失败均已有原始证据。

## 优化器路径修复与恢复批次

2026-10-20 19:46 UTC，原 O+M− 在 task38 的初始候选计时触发相同碎片
问题，监控正常停止该组和调度器。O+M+ 当时尚未启动。最终评测器的显式
补测选项不会自动改变优化器，因此现在将同一预分配策略覆盖优化器的
独立候选计时进程及通用 `do_bench` 路径。原 task38 初始候选在修复后的
真实 GPU 优化器计时路径得到有限正延迟 34.4182 ms；未生成新候选。

恢复批次为 `runs/l1_2x2_full_v10_cachefix_20261021T025623Z`，协议标识
`replay-ordered-fp32-ieee-v10-cache-prealloc-v1`，四组显式设置
`benchmark_cache_policy=preallocate`。继续一次重复、三轮优化、固定升序
100 任务、同一 FP32/正确性/LLM 预算。原批次及其后缀结果全部保留。

- O−M− 保留全部原候选，采用已验证补测修复 38/39/87 的测量，保留 task76
  的失败和其余性能退化；无需重新生成或优化这些候选。
- O−M+ 继承任务 1–37，从任务 38 重跑后续轨迹，使修复后的测量正确进入
  后续 memory。不是仅把补测结果贴到旧 memory 轨迹上。
- O+M− 继承已完成的任务 1–37（逐项验证均完成三轮优化），从任务 38 继续。
- O+M+ 从独立空 memory 开始全部 100 项。

O−M+ 的 memory 使用原始 JSONL 的字节前缀重建，不包含任何 task38+
证据。重建内容哈希 `2bd92571efec17bf` 与原 task38 检索前记录的版本
完全一致。这证明恢复的是当时的状态，而非借用最终 memory。检索历史的
同任务/未来任务排除规则继续生效。

`resume_prefix_dir` 仅用于新的修复运行目录：要求聚合记录与逐任务产物
一致，且任务 ID 是当前固定任务顺序的连续前缀。继承任务只读复用，不再次
生成、优化、计时或写入 memory；后续任务正常执行。恢复批次的
`launch_provenance.json`、`prefixes/` 与 memory 校验证据记录完整来源。
成本报告需区分继承历史、重跑后缀、补测和诊断开销，不能把继承记录重复
计作新 API 调用。

2026-10-21 03:41 UTC，修复批次已完成 task38–40 的三轮优化和最终评测，
随后 task41 的优化 API 请求达到原定 240 秒绝对时限，未返回可用结果。
监控停止该组，未将未完成的优化阶段作为有效 O+ 数据。该事件属于基础设施
请求中断，不是新的 OOM、候选数值错误，也没有据此增加 token 或时间预算。
直接 API 连通性检查返回 HTTP 200 后，使用同一配置建立恢复目录
`runs/l1_2x2_full_v10_cachefix_resume_20261021T034703Z`，精确继承 O+M−
任务 1–40，从 task41 继续。其他组保持原计划；M+ 的历史检查点哈希仍为
`2bd92571efec17bf`。原中断记录与成本保留在父批次，不能选择性删除或当作
一次正常成功的优化结果。

### Task57: unused reference self-test rejected by optimizer

The continuation `l1_2x2_full_v10_cachefix_resume_20261021T034703Z`
stopped at task57 because the optimizer's whole-file PyTorch scan rejected
`import torch.nn as nn`. The saved candidate also contained an unused reference
`Model`, input factories and standalone self-test; its `kernel_function` performs
Triton computation. Generation used the project contract successfully, while
optimizer initial verification rejected the unrelated harness before executing it.

In fair-comparison mode the static scan now omits only unused conventional
reference/test definitions and their unused nn imports. Dependencies referenced
by the implementation remain checked, including indirect calls. Module-level
computation, decorated definitions and import-time defaults remain checked.
The executed source, candidate fingerprint, numerical contract, timing protocol,
API budgets and optimization rounds are unchanged. Legacy scanning is unchanged.
Tests cover valid unused harnesses and prohibited direct/indirect reference calls,
PyTorch computation and import-time side effects.

The identical task57 candidate (SHA256
`e89ea79dbbb89c630e12af8b9ac8e2ef9c74fde56747f669125b8893cc6cfe5a`)
passed the saved optimizer project-contract test on physical GPU3 after repair.
Evidence is in the stopped batch's `task57_verifier_repair/audit.json`.
Recovery imports only O+M− tasks1–56; task57's failed optimization is excluded
from the valid prefix. Other arm prefixes and the byte-preserved M+ task37
checkpoint remain unchanged. The stopped run and diagnostic overhead are retained
for the final provenance/cost audit.

The first recovery exposed another standalone harness name, `run_tests`, which
kept its otherwise unused reference Model in the conservative dependency scan.
It was added to the conventional harness set; called harnesses still remain
prohibited. Verification now exercises the actual `NvidiaVerifier` entry point
on both saved variants, rather than relying only on a direct contract-test call.

That recovery also regenerated task57 through Fuser, producing a different
starting source despite the shared response cache. It is excluded from the
primary trajectory. The next recovery pins task57 to the *first* saved candidate
using the existing `starting_kernel_root` mechanism, with only task57 present in
that directory. This prevents a pipeline retry from selecting a new candidate.
The original generation cost and both failed recovery costs remain auditable;
tasks58 onward use normal generation. No candidate source is hand-edited.

### Task58: alias dependency exposed incomplete harness filtering

Task57 subsequently completed all three optimization rounds. Task58 then hit
another static false positive: its unused standalone `run_tests` function was
bound by `test_kernel = run_tests`. The earlier filter treated that binding as
an executable root and retained the self-test's PyTorch reference computation.
The name-based repair was incomplete.

The fair-mode scan now follows dependencies from `kernel_function` and all
module-load executable statements. Unused inert function/class definitions and
bare-name aliases are omitted from the scan, without relying on test function
names. Reachable aliases and indirect helpers remain checked. Decorators,
module-load computations, calls in defaults/annotations/class bases and main
guards with executable else branches remain conservatively scanned. Executed
candidate source is unchanged. Tests include alias chains, arbitrary self-test
names, prohibited reachable reference calls and import-time computation.

Recovery retains the valid O+M− prefix through task57, pins task58 to its first
saved source, and reruns optimization plus final evaluation with the same three
rounds and budgets. Evidence lives in the stopped batch's
`task58_verifier_repair`, including an audit through the actual optimizer
verification entry point and a static scan of the existing primary candidates.
