# CAMP v1.1 CPU/RAM 单位审计

审计基线为 CAMP `a717fbb8378f249a3c657ea7cfeeb944a4e956ba`，Synergy 源文件固定在 `1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c`。v1 的通用测量路径实际用作业总量，但公开模板读取的坐标是每 GPU。v1 的 12 作业模板实验全部为单 GPU，两种数值恰好相同。

## Synergy 源码

- `simulator/jobs/job.py` 的 `cpu_val` 轴为 `1,2,3,4,5,6,9,12,24`，`mem_val` 轴为 `20.83,62.5,125,187.5,250`，是仿真内的名义 RAM 配额。
- `simulator/opt_algo/synergy_opt.py` 的 `SolveFirstLP` 明确把矩阵坐标当作每 GPU，并乘 `job_gpu_demand` 进入节点容量方程。其吞吐查找将作业配额除以 GPU 数。
- `simulator/jobs/model.py` 的 `use_scores_from_tput` 对不同 GPU 数使用 `*_1` 模板。CAMP 官方模板实验采用每作业 1 GPU，使用源 Batch Size。多卡硬件的真实响应还需要同配置数据。
- `default_cluster.ini` 与 `cluster_6.ini` 的每节点容量分别为 24/48 核、500 RAM、8 GPU，比例点为 `(3,62.5)` 与 `(6,62.5)`。公开模板中的名义 RAM 与硬件 GiB 用不同标签。 [原始模板、单位源码及 SHA-256](experiments/camp-v1.1/synergy-source/provenance.json)

Synergy 的离线 profiler 是独立输入。它把指定 CPU 和 RAM 容器配额交给单次作业运行和缓存模型。CAMP 接收单节点作业总 CPU 核，RAM 由经过验证的缓存容量与进程工作集以 GiB 合成。每 GPU 表转换与离线 profiler 转换各使用对应入口。 [固定版本离线 profiler](https://github.com/msr-fiddle/synergy/blob/1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c/src/profiler/offline_profiler.py)

## CAMP 数据契约

| 层级 | 计算和存储 |
| --- | --- |
| 每 GPU | 官方模板原始坐标。节点比例为 `Node.capacity / Node.gpus`。 |
| 作业总配额 | `make_profile(quantity_scope="per_gpu")` 用精确配置 GPU 数把每个网格点、最低量和比例参考转换一次。输入已是 `job_total` 则直接使用。 |
| 单节点 | `Node.capacity` 是整个节点总容量。`Node.proportional(g)` 为每 GPU 节点份额乘节点实际分配的 `g`。结果键为 `(job, node)`，值是该作业在该节点的实际配额。 |
| 集群 | 同单位的节点容量可汇总为集群容量用于统计。调度可行性由各节点分别决定。 |

例如每 GPU 为 3 核、16 GiB 时，1、2、4、8 GPU 对应 `(3,16)`、`(6,32)`、`(12,64)`、`(24,128)`。6 GPU rigid 作业在两个 4 卡节点的配额分别为 `(12,64)` 与 `(6,32)`。跨节点使用逐节点比例配额。整卡数、形状和每个节点容量由 `AllocationAuditor` 独立复核，空闲节点的配额余量无法抵消其他节点超额。

画像查询要求 `job_id`、GPU 类型、数量、Batch Size、并行类型严格一致。使用前还验证单节点完整 GPU 配置、RAM 单位和比例参考。模板和合成曲面的测量置信度留空，只有显式启用的模拟实验加载。真实的投影画像需要目标配置验证与误差元数据。匹配失败在日志记录原因并走比例回退。当前 T4/RTX 两套 12 作业检查的目标画像覆盖均为 0/12。
