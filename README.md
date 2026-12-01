# CAMP

**Configuration-Aware Multi-resource Placement for Heterogeneous GPU Clusters** 是一个接在原始 Sia GPU Allocation 后的模拟调度器。CAMP 使用配置匹配的联合 CPU/RAM 响应修正新作业放置，分配节点内 CPU/RAM 配额，并对 GPU 决策、配额上限、checkpoint 和提交原子性执行独立审计。

## v1.2 的 80 作业实验

本轮包含 80 作业、20 个 4-GPU 节点、T4／RTX 2080 Ti／V100 三个 Sia 分区、两种工作负载、四档资源压力及十个预设种子。CAMP 用 Sia GPU 模型乘以共享的 Synergy 公开曲面倍率。固定状态和动态闭环分别记录。 [实验报告](CAMP_80JOB_EXPERIMENT_REPORT.md) · [工作负载与容量](CAMP_80JOB_WORKLOAD_DESIGN.md) · [Synergy 目录](SYNERGY_PROFILE_CATALOG.md)

## v1.1

- 每个作业最多评估 8 个搭档。每对最多评估 4 个 GPU 相容节点。一个节点收益不足时可继续尝试后续候选。
- 配对同时验证双方的比例 Goodput、目标节点和所有受影响节点的总 Goodput，记录常驻作业的配额及收益变化。
- 画像输入有显式作用域和 RAM 单位。默认只使用匹配当前配置的测量画像或经过验证的投影。公开模板与合成曲面由实验入口启用。
- 节点内默认保留 v1，可选 v2 增量式边际分配。公开 V100 模板的三档资源压力各有 8 个作业排列。相同 v2 allocator 下，配对放置提高了 12/24 个排列的总吞吐，其余持平。真实 T4/RTX 画像覆盖为 0/12，动态稳定放置仍有 GPU 碎片化限制。

## 运行

使用 Python 3.10，并确保 CBC 通过 CVXPY 可用。

```powershell
cd sia-simulator
python -m pip install -r requirements-camp.txt
$env:OPENBLAS_NUM_THREADS = '1'
python -m unittest discover -s tests -v
python camp_sia_regression.py ../experiments/repro-sia
python camp_v11_experiment.py ../experiments/repro-synergy --seeds 8
python camp_mechanism_experiment.py ../experiments/repro-mechanisms.json
```

复现 v1.2。已有输入保存在 `experiments/camp-v1.2/inputs`。

```powershell
python -m camp80.experiment ../experiments/repro80-precheck --precheck
python -m camp80.experiment ../experiments/repro80 --workers 3
python -m camp80.experiment ../experiments/repro80 --append-controls --workers 1
python -m camp80.verify ../experiments/repro80
python -m pip install matplotlib==3.10.9
python -m camp80.plots ../experiments/repro80
```

默认公开模板从仓库内固定版本归档读取并检查 SHA-256。调度集成入口为 `multi_simulator.py --policy camp`，容量文件按 GPU 分区提供每节点 CPU 核和 RAM GiB。通过 `--camp-local-allocator v2` 切换节点内版本。完整示例见 [架构与 CLI](CAMP_ARCHITECTURE.md)。

## 文档与数据

- [算法及准入规则](CAMP_ALGORITHM.md) · [资源单位审计](CAMP_RESOURCE_UNIT_AUDIT.md) · [画像清单](RESOURCE_PROFILE_DESIGN.md)
- [测试与回归](CAMP_TEST_AND_EXPERIMENT_REPORT.md) · [实验设计](CAMP_EXPERIMENT_PLAN.md) · [Synergy 结果](CAMP_SYNERGY_SIMULATION_REPORT.md) · [复杂度与开销](CAMP_COMPLEXITY.md)
- [v1.1 原始结果](experiments/camp-v1.1) · [Sia 原始制品](https://github.com/siasosp23/artifacts/tree/aaf7a0de7b6cb5eab06ea020467ede5d2fd18e70) · [Synergy OSDI 制品](https://github.com/msr-fiddle/synergy/tree/1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c)
