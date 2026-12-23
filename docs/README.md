# KernelAgent-memory-v5 文档入口

当前工作目录：`/data/root/work/KernelAgent-memory-v5`。Python：
`/data/root/venvs/kernelagent/bin/python3.10`。尚未证明跨任务自进化；旧全量只是历史基线。

## 当前只需先读这些

| 用途 | 入口 |
|---|---|
| 当前交接、进程定位和冻结约束 | [当前交接](SESSION_HANDOFF_20261103_RELATED.md) |
| 当前有界行为诊断（已完成，覆盖门失败） | [parent-relative-v1 预注册](PARENT_RELATIVE_BEHAVIOR_PREREG_20261104.md) |
| 已准备的分阶段主实验（未获预算／launch批准） | [400-outcome预注册修订](../runs/accumulative_primary_20261110/PREREG.md) |
| 协议身份及历史版本区别 | [协议索引](ACTIVE_PROTOCOLS.md) |

工作区实时状态在 `runs/active_memory_development.json` 和
`runs/active_memory_v5_ablation.json`；实际运行以进程、有效配置、health和controller
记录为准。这里不复制不断变化的任务进度。已有实验禁止重复启动，全量仍需独立证据审查。

## 按问题查阅

| 问题 | 文档 |
|---|---|
| 运行隔离、命名空间与恢复 | [memory_run_isolation](memory_run_isolation.md) |
| 评测语义 | [semantic-v3](evaluation_semantics_v3.md)、[显式状态协议](explicit_state_phase_v2.md) |
| memory案例、采用与不确定性 | [quality-v5](memory_semantics_v5.md) |
| 实际编译资源与循环结构观察 | [编译资源反馈](COMPILER_RESOURCE_FEEDBACK_V1_20261103.md)、[循环结构](LOOP_STRUCTURE_OBSERVATIONS_20261103.md) |
| 通用架构背景 | [架构](KERNELAGENT_ARCHITECTURE.md)、[memory集成入口](MEMORY_INTEGRATION_NOTES.md) |

背景文档可能描述较早实现；运行事实以该次实验冻结源码、配置和
`effective_protocols.json`为准。不要用新文档追认旧实验。

## 历史研究证据

| 阶段 | 主要入口 |
|---|---|
| 最初在线隔离消融交接 | [2026-10-31交接](SESSION_HANDOFF_20261031.md) |
| 经验假设消融及预算修复 | [预注册](MEMORY_FACTS_FACTORIAL_PREREG_20261102.md)、[修订](MEMORY_FACTS_BUDGET_V3_AMENDMENT_20261102.md) |
| 开发／留出负面及异质性结果 | [留出结果](MEMORY_FACTS_HOLDOUT_RESULTS_20261103.md) |
| task66因素干预 | [干预设计](TASK66_FACTOR_INTERVENTIONS_20261102.md)、[结果](TASK66_FACTOR_RESULTS_20261102.md) |
| 来源是否有用、迁移机会是否存在 | [来源57复测](SOURCE57_UTILITY_PREREG_20261103.md)、[迁移机会审查](TRANSFER_OPPORTUNITY_REVIEW_20261103.md) |
| task65失败机制与局部干预 | [编译诊断](TASK65_COMPILATION_DIAGNOSTIC_20261103.md)、[限额探针](TASK65_FIXED_HISTORY_PROBE_PREREG_20261103.md)、[循环干预](TASK65_UNROLL_SINGLE_FACTOR_20261103.md) |
| 已停止的探索性全量 | [原设计](UNIFIED_FULL_SOURCE_FEEDBACK_PREREG_20261103.md)，停止状态见当前交接 |

保留的早期交接只用于历史定位，不是当前指令。预注册、修订、结果和失败
记录保留，原始数据及详细分析在各自`runs/`目录；这些运行数据通常不提交Git。

## 已清理的历史说明

2026-11-03 删除9份不再参与当前工作的旧文档：v7–v10诊断与解析／精度修复、
phase-v1校准、v10显存分配调查、quality-v2内容审查、quality-v4规范及semantic-v2验证报告。
完整原文可用 `git show cecf53a:docs/<文件名>` 查看；不另建归档副本。
对应原始实验数据、失败记录及冻结源码均未删除。历史结果不升级为当前协议证据。

其中semantic-v2的8个固定候选验证发现：task20/28/32/33的旧M+候选违反别名／
状态等语义契约，对应M−候选通过；这不是全L1验证。早期内容审查只支持来源、
记录及交付检查，不证明memory收益。v8/v9中止与v10分配问题也不计作有效全量。
当前规范、研究预注册和关键负面研究结果继续保留。

## 维护规则

- 阶段结束时整理；持续工作时每周检查一次入口、失效链接和重复说明。
- 更新已有当前交接和入口，不为每次回复新增文档。临时巡检细节放运行产物。
- 失效或重复的交接、草案、环境说明直接删除，不另建归档副本；必要时从Git历史回溯。
- 删除前检查引用；实验运行期间不改动其必需文档、冻结源码或证据。
- 保留预注册、关键结果、原始失败证据和版本边界；过时说明或历史报告可在保留结论、数据定位和Git回溯入口后删除。
- 必须保留的旧规范标明适用版本；不要让旧路径或启动命令冒充当前操作指南。
