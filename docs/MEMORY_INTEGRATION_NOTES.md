# 当前memory集成入口

`kernel_memory/`负责跨任务经验；是否启用以该次运行配置为准。
`memory_mode=off`关闭长期记录、提炼、检索和交付，当前任务短期优化反馈仍可用。

当前组件：

- 每条轨迹从独立空库开始，只读本轨迹此前任务；恢复仅继承自己的有效前缀。
- `task_results`、`attempts`和`retrieval_log`保留真实测量、失败、代码变化与曝光。
- LLM根据带来源的事实提炼条件假设；引用正确不等于机制或迁移收益成立。
- 语义选择检查目标语义、形状、布局、精度及变换前提，允许拒绝或未知。
- 编译资源和循环语法是观察，不自动推断动态流量、实际展开或通用优化规则。
- 可选`complete-selected-v1`把已选完整来源代码与适配计划一起交付；沿用原预算，整项省略并记录，默认关闭。
- 采用声明、实际实现、性能变化分开审查；尚未证明稳定跨任务自进化。

规范与实现边界：

- [运行隔离与恢复](memory_run_isolation.md)
- [quality-v5案例和采用协议](memory_semantics_v5.md)
- [LLM事实提炼研究协议](MEMORY_FACTS_FACTORIAL_PREREG_20261102.md)
- [编译资源反馈](COMPILER_RESOURCE_FEEDBACK_V1_20261103.md)
- [循环结构与提示预算](LOOP_STRUCTURE_OBSERVATIONS_20261103.md)

实际版本以运行的冻结源码、配置和`effective_protocols.json`为准。
当前状态见[文档入口](README.md)，不要用旧说明重新启动已有实验。
