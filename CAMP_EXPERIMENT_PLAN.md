# 第一轮 12 作业实验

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
