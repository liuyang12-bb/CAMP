# 基于 Synergy 官方曲面的 CAMP 消融

## v1.1 三场景结果

使用归档的 7 种单 V100 官方模板，覆盖 12/12 个模板作业。真实 T4/RTX 响应覆盖为 0/12。S1、S2、S3 各运行 8 个固定种子。主实验 168 组，负对照 168 组，阈值分析 24 组，另有 32 次 12/40 作业的调度耗时检查。模板、原始坐标、预设资源比例与文件 SHA-256 均归档。 [固定版本来源](experiments/camp-v1.1/synergy-source/provenance.json) · [实验臂定义](CAMP_EXPERIMENT_PLAN.md)

下表均是逐种子相对变化的均值，范围为最小到最大，标准差以百分点计。

| 场景 | 配额 v1 对比例 B/A | 固定位置 Oracle C/A | 同为 v1 的放置 R/B | 同为 v2 的放置 E/B2 |
| --- | ---: | ---: | ---: | ---: |
| S1 CPU 紧 | +23.54% | +0.78% | +1.20% | +3.30%，范围 0–15.53%，标准差 5.03 |
| S2 RAM 紧 | +18.52% | +1.95% | +1.92% | +2.19%，范围 0–4.67%，标准差 1.21 |
| S3 CPU 与 RAM 紧 | +15.21% | +0.75% | +0.36% | +0.56%，范围 0–4.49%，标准差 1.49 |

在固定原始放置上，以 B2 对 B 比较增量优化本身。S1、S2、S3 分别平均提升 +5.85%、+0.24%、+9.93%，共 17 次提升、7 次持平。S2 有一次平均模拟 JCT 增加 0.16%。v2 仍保留为可选实现。B2 的 Oracle 平均差距在 S1、S2、S3 分别约为 2.3%、0% 和 2.0%。同为 v2 的 E 对 B2 分别有 4、7、1 次收益，其余持平。完整 E 对 B 的改善同时包含节点内算法变化和放置变化。

历史 D 在 S2 相对 B 的最差总吞吐下降 7.08%，三次下降。新匹配器 R 在 S2 的八个排列相对 B 有六次提升、两次持平。新旧匹配器直接比较时，S1 仍有一个排列 R 比 D 低 2.59%，另一个高 2.50%。这是不同搜索和准入路径产生的局部方案差异，完整种子与诊断均保留。S3 的 1%、2%、5% 阈值本轮恰好产生相同配对及总吞吐。

三种负对照的配对数和位置 Oracle 差异均为 0。在相同曲面的控制中，v2 仍可利用原有空闲 CPU，因此相对 v1 可能提高局部吞吐。资源饱和与完全平坦的控制在 A/B/C/D/E/R/B2 吞吐均一致。静态模板运行中的资源回收为零，v2 回收和 RAM 使用保护由测试覆盖。

结论限于公开单 V100 模板及本轮 24 个资源/顺序组合。配对放置在其中一半有同 allocator 的额外收益，S3 最少出现。真实异构硬件和动态到达下的收益尚待验证。 [所有种子、指标及标准差](experiments/camp-v1.1/synergy/summary.json) · [逐候选节点日志](experiments/camp-v1.1/synergy/decisions.jsonl)

## v1 两配比历史对照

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

v1 共运行 64 组调度，输出 768 条逐作业结果。两次运行均复核了共享 Allocation 和每节点 GPU/CPU/RAM 容量。当前测试数量见 [测试报告](CAMP_TEST_AND_EXPERIMENT_REPORT.md)。 [v1 汇总 JSON](experiments/synergy-official-v1/summary.json) · [v1 逐轮决策 JSONL](experiments/synergy-official-v1/decisions.jsonl)
