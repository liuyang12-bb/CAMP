# CAMP v1.2 测试与数据校验

从远端核对 v1.1 提交 `7b1f75ce00c4eae9ed135ad3f6849323d4f97895`，在独立 v1.2 分支执行。原始 Sia GPU 求解、训练曲线和 Job 转换实现沿用该基线。

- **41 项测试通过。** 原 38 项回归通过，另覆盖共享模板在异构节点之间保持固定执行参考、离散 Oracle 纳入真实插值配额、80-GPU 拓扑和 W2 的四类实际响应分类。
- **640 个正式方法运行和 40 个负对照方法运行完成。** 对 25 份运行归档逐行核对 4,694 条调度记录。固定状态的 A/B/C/D 使用完全相同的 Sia Allocation 散列和有效 GPU 配置。每个闭环方法均记录 80 个 JCT。
- **6,836 条配对提交记录通过复核。** 核查 PairGain 阈值、双方与第三方 Goodput 和节点配额。此计数含固定和闭环及不同方法，重复轮次中的同一对可出现多次。113 条不可提交的闭环调度保留了错误与 Allocation 散列。
- **两个种子 0 复跑一致。** W1 与 W2 的预检和正式结果在排除墙钟时间后，所有决策及指标一致。Synergy 目录与固定 Git blob 重提取的矩阵和 SHA-256 一致。

## 复现

在 `sia-simulator` 中运行，Python 使用 `requirements-camp.txt`，绘图使用 Matplotlib 3.10.9。默认输入使用项目归档。可选 Synergy Git 克隆用于重新核对来源。下列目录应为新目录。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -m unittest discover -s tests -v
python -m camp80.experiment ../experiments/repro80-precheck --precheck
python -m camp80.experiment ../experiments/repro80 --workers 3
python -m camp80.experiment ../experiments/repro80 --append-controls
python -m camp80.verify ../experiments/repro80 --synergy-root ../../Sia/research_sources/Synergy
python -m camp80.plots ../experiments/repro80
```

决策日志是 UTF-8 JSON Lines，经 gzip 压缩。各次 JCT 与资源时间均可从同名 JSON 和日志核对。矩阵源版及 SHA-256 归档见 [Synergy 目录](experiments/camp-v1.2/inputs/synergy_catalog.json)。历史 v1 与 v1.1 归档保留。
