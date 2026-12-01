# Sia 原始实现审计

基线为 SOSP 2023 官方制品 `siasosp23/artifacts@aaf7a0de7b6cb5eab06ea020467ede5d2fd18e70`，与本机 `Sia/official-artifacts` 的 HEAD 和官方远端 HEAD 一致。用户指定的 `liuyang12-bb/Sia` 远端 HEAD 为 `2b4090cfcc23b0e4cee89f3be9e63ab63121a3fd`，同目录工作树当前指向 MELD 冻结分支的 `aed2691`。CAMP 独立克隆从官方提交建立。CAMP 指定远端在检查期间返回 `Repository not found`。 [Sia 官方制品](https://github.com/siasosp23/artifacts/tree/aaf7a0de7b6cb5eab06ea020467ede5d2fd18e70)

| 路径 | 每轮行为 |
| --- | --- |
| `multi_simulator.py` | 读取 workload，构造策略和 `Cluster`，调用 `populate_valid_configs`，按 interval 调用 `Cluster.step`，最后从日志提取 JCT。 |
| `cluster.py` | 先推进训练，然后筛出已到达未完成作业，构造 JobInfo 和按 GPU 类型分组的 NodeInfo，执行 `policy.optimize`。 |
| `sia.py` | `optimize_mip` 构造 goodput 矩阵、checkpoint 约束，调用 `__solve_mip_rescaled`。实际使用 CBC，即使配置文件默认字符串为 glpk。 |
| `job.py` | `migrate` 和 `reallocate` 转换每节点 GPU 数、更新 Batch Size 并设置恢复计时。训练推进扣除恢复时间后，用当前 batch 与 trace 计算每秒进度。 |
| `goodput.py` | Goodput 为吞吐率乘统计效率。弹性候选 batch 搜索使用 50 个几何间隔的总 Batch Size 候选，再转换成 atomic batch 和梯度累积。PMP 使用独立计算路径。 |

MIP 每个作业至多选择一个配置。未选中为 `None`。Adaptive 向量的列索引映射到 `(gpu_type, logical_nodes, gpus)`，rigid 向量仅选择 GPU 类型，数量来自目标 replicas。MIP 按 GPU 类型检查总容量。Adaptive 配置表对单节点列出 1、2、4 或 8 张卡，多节点均为整节点，并通过规模单元、replicas 上下限和可模拟物理节点上限筛选。Rigid 以 `ceil(gpus / GPUs_per_node)` 给出逻辑节点数，原始 fast 支持整节点加剩余尾部。PMP 以每 replica 的 stage 数作为 scale unit。

物理分配在 `Cluster.allocations` 保存为 `job -> (gpu_type, [node_id, ...])`，每个 ID 出现一次代表一张 GPU。Job 只保存每个节点的 GPU 数。Fast 按 GPU 数降序，优先扫描完整空节点，余量按照循环节点指针消耗，可能切分逻辑单节点作业，也可能改变未变配置的位置。Smart 先保留类型与数量未变的旧节点，对大配置从高节点 ID 分配整节点，对小配置 best-fit。它可以为腾出整节点驱逐旧单节点位置。源码还存在两个边界，smart 的排序表达式捕获外层 `jobname`，以及其大作业分支按节点数填满全部节点，无法表达 rigid 的非整节点尾部。官方默认使用 fast。

Checkpoint 通过 `Cluster.get_sia_multi_job_info` 把 `rescale_time > 0` 写入 `scaling_underway`。原始 Sia 锁住 adaptive 配置索引或 rigid 的已选类型，并锁住选中状态。Fast 自身缺少物理节点锁。GPU 类型改变调用 `migrate`，同类型调用 `reallocate`。后者按节点计数形状判断是否产生重启。停用清空 placement 和 atomic batch。原始 JCT 为完成时间减提交时间。大规模时 Cluster 可将超出 trace 上限的形状折叠为模拟形状。

MIP 生成的 allocation 没有 Batch Size 字段。初始 effective batch 由 `Job.update_local_bsz` 在知道物理形状后决定，按 `atomic_bsz * (accum_steps + 1) * replica_count` 得到，PMP 的 replica count 为 GPU 数除以 stage 数。每个训练 step 内也可能重新调优。CAMP 在原始放置完成后读取原始 MIP 配置和 placement，以未应用的作业副本预演原始 batch 规则，再用最终状态验证 batch 和原始决定一致。训练期间按实际生效 batch 匹配画像。默认 Sia 入口仍走原始放置和训练路径。
