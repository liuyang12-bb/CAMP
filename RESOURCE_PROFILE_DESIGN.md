# CPU/RAM 联合画像

Synergy 的 `src/profiler/offline_profiler.py` 在高内存配额下按 CPU 数运行训练。首次点重复预热，后续根据运行时间跳至更小 CPU 配额。CPU 轮得到 epoch time。内存轴以数据集缓存比例表示。对每个 CPU 和缓存比例组合，`estimate_speed` 根据内存和磁盘读取耗时计算数据传输时间，并与 CPU 轮得到的训练耗时取最大值。输出 JSON 数组保存迭代耗时、联合 epoch time 矩阵，以及存储吞吐矩阵。CAMP 直接读取中间的联合矩阵，用 epoch time 的倒数作为相对速率。 [Synergy 固定版本 profiler](https://github.com/msr-fiddle/synergy/blob/1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c/src/profiler/offline_profiler.py) · [OSDI 论文](https://www.usenix.org/conference/osdi22/presentation/mohan)

缓存估算假设加载器能提供可预测的 cache hit rate，cache 空间与训练进程工作集也需要区分。Sia 的 application trace 只有训练吞吐、形状与收敛数据，缺少对应缓存模式、磁盘读带宽和进程实际 RAM。Synergy 仿真制品的公开默认配置为 V100，且 `simulator/jobs/model.py` 的 `use_scores_from_tput` 可对不同 GPU 数统一选用单 GPU 曲面。Sia 的 T4 与 RTX 2080 Ti 工作负载需要独立标定。当前实验证据集因此包含 0 条合格 CPU/RAM 曲面。 [Sia traces](https://github.com/siasosp23/artifacts/tree/aaf7a0de7b6cb5eab06ea020467ede5d2fd18e70/sia-simulator/traces) · [Synergy 制品说明](https://github.com/msr-fiddle/synergy/blob/1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c/ae-readme.md) · [Synergy simulator model](https://github.com/msr-fiddle/synergy/blob/1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c/simulator/jobs/model.py)

查找键为作业 ID 与 `(gpu_type, gpu_count, batch_size, parallelism_type)`。v1 将完整响应仅用于单节点、scale unit 为 1 的作业，同时要求画像比例参考与该节点的比例配额一致。跨节点和 PMP 使用每节点 GPU 份额回退。采集端保证应用、加载器、Batch Size、并行方式与运行环境匹配。

联合矩阵为 CPU cores、RAM GiB 的矩形网格。查询在格内双线性插值，超出最高点时使用边界率。最低合法值由采集端给出，并独立参与容量审计。最优点默认为相对最高响应 1% 容差内所需归一化资源最小的点。固定 batch 时，CAMP 用配额与比例点的联合速率比乘 Sia goodput。对低置信或不匹配配置使用比例配额，已有观测 RAM 与 checkpoint 配额会继续接受审计。

画像清单为 JSON 对象，字段 `profiles` 是记录数组。每条记录提供 `job_id`、`config`、`baseline`、`minimum` 和 `provenance`。配额写成 `[CPU, RAM]`。`config` 的字段为 `gpu_type`、`gpu_count`、`batch_size`、`parallelism_type`，后者使用 `dp` 或 `pmp`。`provenance` 包括 `kind`、`source`、`confidence`、`version`，其中 `kind` 的取值决定矩阵读取方式。

| 种类 | 记录附加字段 |
| --- | --- |
| `measured` | `matrix` 为 `[CPU, RAM, rate]` 点数组。 |
| `synergy` | `artifact` 为相对于清单的 profiler JSON。另有 `dataset_gib`、`working_set_gib`、`cache_validated`。物理 RAM 为工作集加缓存空间。 |
| `validated-projection` | `matrix` 是目标配置网格。provenance 需要 `validation` 和 `relative_error`，值来自目标配置测量。 |
