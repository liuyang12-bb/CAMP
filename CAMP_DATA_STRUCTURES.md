# CAMP 数据结构

| 类型 | 内容 |
| --- | --- |
| `GPUConfig` | GPU 类型、数量、实际 global batch、并行类型。与作业 ID 共同构成画像键。 |
| `SiaDecision` | 选中作业的配置及 Sia 原生物理放置。JobDecision 另外包含逻辑节点数、scale unit、类别、基准 goodput、checkpoint 和服务承诺。 |
| `ClusterState` | 物理节点和 per-node GPU/CPU/RAM 容量、上轮节点列表、配额、RAM 使用、历史敏感性和受保护作业。 |
| `ResourceProfile` | 单节点作业总量的比例、最低及最优配额，以及联合矩阵、RAM 单位、输入作用域、画像来源、置信度、版本和投影误差。 |
| `ResourceSensitivity` | 分类、两维 Δ、归一化增量、受控性能收益和分类原因。 |
| `PairingResult` | 互补对的作业、节点、两份配额、互补得分、绝对及相对收益。PairingDiagnostics 提供配对率、搭档和节点检查数、前后节点与第三方资源快照、拒绝原因和耗时。 |
| `PlacementResult` | 从作业到物理节点元组的映射及逐作业原因。同一节点重复一次代表一张 GPU。 |
| `ScheduleResult` | 原配置、物理放置、每个 `(job, node)` 的 CPU/RAM 配额、分类、配对和审计用诊断。 |

节点键为 `(gpu_partition, node_index)`。Sia 下未选中作业只出现在原始 Allocation 日志中。CPU 用核数。RAM 使用节点声明的 GiB 或 Synergy 仿真名义单位。配额字典与配置、放置映射以只读视图交付。Oracle 的局部枚举使用同一联合查询和合法下限。
