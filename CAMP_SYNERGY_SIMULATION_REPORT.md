# 基于 Synergy 官方曲面的 CAMP 消融

**节点内配额优化在 16/16 次对照中提高了归一化总吞吐。当前贪心放置可以找到有收益的节点调整，但结果随初始排布而变。在 6 核/GPU 场景，固定位置的 Oracle 上限有 3/8 次提高、1/8 次下降。**

## 数据和实验边界

直接读取 Synergy 官方制品提交 `1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c` 的七种单 GPU 模型。12 个作业由 ResNet-18、MobileNet、M5、Transformer、AlexNet、DeepSpeech 和 ShuffleNet 组成。使用每个模型文件的联合 `tput` 表、`batch` 和 `iter_time_base`。CPU 与 RAM 轴来自 `simulator/jobs/job.py`。吞吐表的数值直接用于实验，最低合法配额采用网格首点。RAM 沿用 Synergy 仿真的名义内存配额单位。 [Synergy 官方制品](https://github.com/msr-fiddle/synergy/tree/1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c) · [OSDI 论文](https://www.usenix.org/conference/osdi22/presentation/mohan)

集群模型为 4 个 4-GPU 节点，分为两个同为 V100 的调度分区，以便在 Synergy 曲面的原始 GPU 族内评估跨节点放置。每 GPU CPU/RAM 比例取官方 `default_cluster.ini` 的 `3/62.5` 和 `cluster_6.ini` 的 `6/62.5`。与 Synergy 官方 8-GPU 节点相比，本实验按每 GPU 资源比例缩为 4-GPU 节点。每个比例固定相同的作业组合，按种子 0–7 打乱顺序，由原版 Sia CBC 生成并记录一次选中作业、分区、GPU 数与原始放置。每个种子的四组复用该输出，作业 Batch Size 沿用源模型。默认配置产生 CPU 敏感、双敏感、低敏感三类。6 核/GPU 配置同时覆盖 RAM 敏感。

归一化吞吐汇总为各作业在联合表中的吞吐之和。任务完成时间按每作业 3,600 个归一化工作单位除以该作业速率计算。所有作业一次到齐，配置保持到完成。该时间指标反映曲面上的固定工作量对照，实验范围限于单轮新作业放置和节点内配额优化。

## 结果

| 资源配比 | B 对 A 节点内优化 | D 对 C 节点内优化 | C 对 A 固定位置 Oracle | D 对 B 实际吞吐 |
| --- | ---: | ---: | ---: | ---: |
| 3 核/GPU | **+15.21%**，8/8 提高 | **+15.21%**，8/8 提高 | 0.00%，0/8 提高 | 0.00%，0/8 提高 |
| 6 核/GPU | **+18.52%**，8/8 提高 | **+17.63%**，8/8 提高 | **+0.36%**，3/8 提高 | **−0.74%**，3/8 提高 |

A 是 Sia 放置加 GPU 比例配额。B 沿用 Sia 放置，执行节点内优化。C 是 CAMP 互补放置加 GPU 比例配额。D 是完整 CAMP。表中的百分数为各场景内 8 个逐种子相对变化的均值。Oracle 在各自物理位置上枚举合法离散 CPU/RAM 配额，并要求每个作业达到其比例吞吐。C 对 A 的 Oracle 差值衡量放置位置本身造成的优化空间变化。

- **3 核/GPU。** C 和 D 平均找到 1.125 对已共置的互补作业，8 个排列的物理节点均与 A 相同。B 和 D 的平均模拟 JCT 都从 3,600 秒降至 3,298 秒。
- **6 核/GPU。** C 和 D 平均配对 3.5 组，每组实验平均改变 1.875 个新作业的初始节点。固定位置的 Oracle 差异在 −2.70% 至 +2.12% 之间。完整 CAMP 相对 B 的实际吞吐差异在 −7.08% 至 +2.12% 之间。A、B、D 的平均模拟 JCT 分别为 2,673、2,441 和 2,457 秒。
- **放置正例与反例。** 种子 4 中，CAMP 调整一个 DeepSpeech 作业的节点，固定位置 Oracle 和 D 实际吞吐都提高 2.12%。种子 2 中，CAMP 调整了三个初始节点，固定位置 Oracle 下降 2.70%，D 实际吞吐下降 7.08%。局部配对收益通过了准入检查，但不足以保证整批作业的配额结果更好。

在这些模拟条件下，节点内优化的收益可重复。放置的收益目前取决于初始排布和 CPU 供给。硬件性能外推、混合 GPU 架构、动态到达和回收收益留待其他实验验证。

## 复现

使用 `requirements-camp.txt` 指定的 Python 3.10 环境，并准备包含上述提交的 Synergy 官方 Git 克隆。从 CAMP 的 `sia-simulator` 目录执行。

```powershell
python camp_synergy_experiment.py ../experiments/synergy-reproduction --synergy-root ../../Sia/research_sources/Synergy --seeds 8
python -m unittest discover -s tests -v
```

本次共运行 64 组调度，输出 768 条逐作业结果。再次执行后，配置、配额、放置、配对和性能指标全部一致。两次运行均复核了共享 Allocation 和每节点 GPU/CPU/RAM 容量。28 项测试通过。输出记录源文件 SHA-256、共享 Allocation 摘要、模拟 JCT、Oracle 和实际决策耗时。 [汇总 JSON](experiments/synergy-official-v1/summary.json) · [逐轮决策 JSONL](experiments/synergy-official-v1/decisions.jsonl)
