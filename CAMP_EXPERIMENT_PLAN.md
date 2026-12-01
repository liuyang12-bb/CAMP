# CAMP 实验方案

## v1.1

| 数据组 | 数据与目标 |
| --- | --- |
| 原始 Sia 回归 | 取 `workloads/saturn/workload-1.csv` 前 12 行，保留源到达时间。用 600 秒间隔依次比较原版 Sia、CAMP 原始放置模式及严格稳定模式。验证共享 GPU 决策、原生 batch、逐轮进度、重启、JCT 和 0/12 画像回退。 |
| 官方 V100 模板 | 12 个固定单 GPU 作业，两个 V100 分区、每分区两台 4 卡节点，种子固定为 0–7。每种子捕获一次原始 Sia Allocation；各组共享 GPU、Batch Size、响应表和基准资源。 |
| 合成机制 | 四类敏感性、节点资源压力、三作业同节点和第三方损失拒绝，共 9 个案例。输出均带 `synthetic_debug_only`。 |

官方模板场景以每 GPU 配额给出。S1 为 `3 核 / 125 RAM`，模拟 CPU 紧张。S2 为 `6 核 / 62.5 RAM`，模拟相对 RAM 紧张。S3 为 `3 核 / 62.5 RAM`，同时保留 CPU 和 RAM 需求差异的约束。每个场景跑全部 8 个种子。

实验臂 A 为原始放置和比例，B 为原始放置和 LocalAllocator-v1，C 为修正版配对放置和比例，D 重放完整历史 v1，E 为修正版配对和 LocalAllocator-v2。R 用修正版配对和 LocalAllocator-v1，B2 用原始放置和 LocalAllocator-v2。F 分别在各臂的固定节点上用带比例 Goodput 保底的离散 Oracle 求上限。C 对 A 的 Oracle 差异估计位置潜力，R 对 B 和 E 对 B2 估计两种节点内算法下的放置边际收益。B2 对 B 隔离节点内算法。

三种负对照分别使用相同曲面、足够让官方模板饱和的配额、在比例点已饱和的平坦响应。固定种子全量保存，另对 S3 使用 1%、2%、5% 配对阈值。输出包含每作业速率、模拟 JCT、每节点资源配额、GPU 空闲、配对判定、回收、耗时和 Oracle。记录逐种子结果及均值、最小、最大、总体标准差。 [v1.1 结果](CAMP_SYNERGY_SIMULATION_REPORT.md)

## v1 首轮记录

四个模式使用同一次 Sia CBC 求解得到的 12 个 rigid 作业配置。集群由两个 4-GPU T4 节点与两个 8-GPU RTX 2080 Ti 节点组成。容量参数为每 GPU 3 核、4 GiB，作用是构造 CPU/RAM 共置压力。批次包含 CIFAR-10、DeepSpeech2、ImageNet 和 BERT，所有作业在时刻 0 到达。实验冻结首次配置并沿用 Sia 的训练推进直到作业结束，以控制配置差异。

| 模式 | 放置 | CPU/RAM |
| --- | --- | --- |
| A | Sia 原始 fast | GPU 比例 |
| B | Sia 原始 fast | 基于 Synergy 画像最优点的节点内约束优化 |
| C | CAMP 稳定互补放置 | GPU 比例 |
| D | CAMP 稳定互补放置 | 完整节点优化与回收 |

合格画像实验只接受精确硬件和 batch 配置的测量，或记录目标验证和误差的曲面。缺失画像覆盖率时，回退场景验证四组基准等价。另运行合成四类曲面检查分支、共置及配额行为。合成结果只作为算法调试证据。

实验记录可比较的初始 aggregate goodput、实际推进率、均值及 P95/P99 JCT、makespan、CPU/RAM 逐作业配额、GPU 空闲和 checkpoint 时间、物理迁移、配对、回收、决策耗时。物理迁移从作业启动后的节点变化计数。固定配置队列的空闲时间为总 GPU 时间减去作业占用时间，checkpoint 算占用时间。启动时改变新作业预定位置单独计数。

对每种模式的各节点运行同位置 Oracle。其点集由离散画像网格、比例点和合法下限组成。对相同 CPU/RAM 前缀和保留最高总效用，相当于在给定离散空间的精确联合枚举。该 Oracle 衡量分配差距。它固定物理位置。

已完成的结果、复现和验证范围见 [CAMP_TEST_AND_EXPERIMENT_REPORT.md](CAMP_TEST_AND_EXPERIMENT_REPORT.md)。真实性能评价需要按实际 Sia 配置测量 T4 与 RTX 2080 Ti 的 CPU/RAM 联合响应，并核验缓存和 RAM 使用。下一组实验可在保持同一输入 trace 的条件下加入分批到达，以观测回收和稳定放置。

使用 Synergy 官方单 V100 联合曲面的补充实验覆盖两种 CPU/RAM 比例与八种作业排列，并以固定位置 Oracle 衡量放置贡献。 [Synergy 曲面模拟报告](CAMP_SYNERGY_SIMULATION_REPORT.md)
