# CAMP 架构与运行

CAMP 在 Sia 完成选中作业、GPU 类型、GPU 数、逻辑节点形状及原始物理放置后介入。它沿用原始 Job 方法获取实际 Batch Size。调度主入口为 `camp_schedule(cluster_state, sia_decision, profiles, config)`。Sia 模拟器使用 `CampPolicy.finalize_placements` 和 `CampCluster` 接入。

```text
Cluster.step → 原生训练推进 → Sia MIP → Sia 物理放置 → 原生 batch 预演
    → 配置与画像检查 → 稳定放置底稿 → 敏感性与贪心配对 → 节点内配额
    → 独立审计 → 原生作业状态转换 → batch 与配额复审 → 发布
```

`CampCluster` 在模拟器进程内串行执行调度。Sia 求解器历史、作业转换、物理分配和 CPU/RAM 配额在副本上执行。审计后一次替换本轮状态。异常取消本轮调度提交，调用者收到具体错误。每轮前已完成的原始训练推进属于前一分配。该事务边界适用于模拟器内存状态。实际集群的节点级 CPU/RAM 执行、内存观察和跨节点提交需要部署适配。

`Job.step` 仍按 Sia trace、梯度统计、checkpoint 与恢复计时推进。模拟器只在实际 global batch 与有效画像键一致时用联合响应倍率调整训练 goodput。作业内部调参变更 batch 后，本轮用倍率 1，调度边界再次查询精确画像。新配置的最低配额只能在下一轮重审。

运行环境使用 Python 3.10、NumPy 1.23.5、SciPy 1.10.1、pandas 1.5.3、CVXPY 1.3.2、CyLP 0.91.6、CBC 和上游依赖。工作目录为 `sia-simulator`。容量文件将分区标识映射为每节点 `[CPU cores, RAM GiB]`，应覆盖 `simulator_config.cluster_nnodes` 中的每个分区。

```powershell
python -m pip install -r requirements-camp.txt
python -m unittest discover -s tests -v
python multi_simulator.py workload.csv --policy camp --policy_p_val -0.5 --mip_lambda_a 0.01 --mip_lambda_n 1.1 --camp-capacities capacities.json --camp-profiles profiles.json --output camp.jsonl
python camp_experiment.py ../experiments/camp12-reproduction
```

省略 `--camp-profiles` 时使用精确画像缺失回退。默认 CAMP 模式为 D，使用 v1.1 配对和 v1 节点内算法。可通过 `--camp-local-allocator v2` 选择增量式分配，或在 Python 中传入 `CampConfig` 调整配对阈值与候选上限。每轮日志中 `camp` 包含配置、画像来源、配额、逐候选节点的 before/after Goodput 与配额变动、回收和各阶段用时。拒绝的候选可通过 `rejection_reason` 解释。

- [Sia 源码审计](SIA_BASELINE_ARCHITECTURE.md)
- [算法](CAMP_ALGORITHM.md)
- [数据结构](CAMP_DATA_STRUCTURES.md)
- [画像设计](RESOURCE_PROFILE_DESIGN.md)
- [资源单位审计](CAMP_RESOURCE_UNIT_AUDIT.md)
- [复杂度](CAMP_COMPLEXITY.md)
- [实验方案与结果](CAMP_EXPERIMENT_PLAN.md)
