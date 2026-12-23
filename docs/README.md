# KernelAgent 跨任务经验实验

在 KernelAgent 的题内优化之外，本分支加入跨任务经验提炼、检索、目标适配和验证回退。分阶段主实验已完成 400 个结果，其中 394 个有效，40 个留出配对全部有效。留出题延迟点估计为记忆分支高 0.95%，95% 区间从快 4.76% 到慢 8.00%。主实验未证实稳定的累积收益。

## 框架与协议

- [KernelAgent 架构](KERNELAGENT_ARCHITECTURE.md)和[经验集成](MEMORY_INTEGRATION_NOTES.md)。
- [经验与测量证据](memory_semantics_v5.md)、[版本化评测语义](evaluation_semantics_v3.md)和[运行隔离](memory_run_isolation.md)。
- [主实验预注册](../runs/common_start_reused_baseline_20261124/PREREG.md)、[任务划分](ACCUMULATIVE_SPLIT_241109.json)、[迁移机会图](ACCUMULATIVE_OPPORTUNITY_MAP_241109.json)和[功效计划](ACCUMULATIVE_POWER_PLAN_241109.json)。

## 实验结果

- [主实验分析](../runs/common_start_reused_baseline_20261124/stage4_analysis.json)、[完成记录](../runs/common_start_reused_baseline_20261124/stage4_completed.json)和[观测调用与 token 摘要](../runs/common_start_reused_baseline_20261124/observed_cost_summary.json)。
- [直接执行适配改动的小试](../runs/common_start_literal_trial_20261129/capture_repair/F2_H2_REVIEW.json)、[独立空记忆搜索校准](../runs/common_start_independent_blank_20261126/CALIBRATION_RESULT.json)和[权重布局消融](../runs/task73_split_verification_transfer_20261130/RESULTS.json)。
- 探索阶段保留 [medium 结果](../runs/stratified_medium_20261105/FINAL_REPORT.md)、[advisory 小试](../runs/advisory_blocked_pilot_20261107/FINAL_REPORT.md)和[自动经验闭环](../runs/automatic_experience_loop_20261109/REPORT.md)。

公开分支保留主要实验协议、结果摘要和代表性验证证据。逐次请求、执行日志、临时 kernel 与运行快照保存在原实验工作区。结果记录中的绝对路径对应原实验机器。

## 答辩材料

- [放映 PDF](defense/innovation_practice_defense.pdf)和 [Beamer 源稿](defense/innovation_practice_defense.tex)。
