# CAMP v1.2 的 80 作业工作负载

实验固定 80 个作业、20 个物理节点和 80 张模拟 GPU。选用 Sia 官方运行时支持的 `aws` T4、`rtx` RTX 2080 Ti 与 `azure` V100，分别配置 7、7、6 个节点。每节点 4 张卡。RTX 与 Azure 的官方输入按 8 卡节点采集，本实验读取实际单节点单卡的 Sia 数据，在拓扑中将 GPU 插槽减至 4。禁止跨 GPU 类型配对。主实验为 rigid 单卡作业，GPU 类型由实际 Sia CBC 求解，GPU 数由 rigid 承诺确定，实际 Batch Size 由上游 Job 放置转换计算。

## 应用及透传假设

| Synergy CPU/RAM 源模板 | Sia GPU 性能模型 | 请求 Batch Size |
| --- | --- | ---: |
| ResNet-18 | `cifar10` | 128 |
| ResNet-50、AlexNet、MobileNet、ShuffleNet | `imagenet` | 200 |
| DeepSpeech、M5 | `deepspeech2` | 320 |
| BERT、Transformer、GNMT | `bert` | 128 |

表中 `application` 为 Sia GPU **性能代理**。例如 M5 使用官方 M5 的 CPU/RAM 曲面和 Sia `deepspeech2` 的 GPU 模型。代理适用于构造实验任务。每个位置都以 Sia 原生 Goodput 乘源响应对固定参考点 `(3,62.5)` 的倍率。四个方法共用该乘积，同一个作业迁换节点时不会重设响应分母。模板映射跨 Sia GPU 类型、代理应用和有效 Batch Size，主实验统一记录 `shared_normalized_template` 和空硬件置信度。 [源模板及限制](SYNERGY_PROFILE_CATALOG.md)

## 工作负载

| 组合 | CPU 敏感 | RAM 敏感 | 双敏感 | 低敏感 |
| --- | ---: | ---: | ---: | ---: |
| W1 Natural | 7 | 10 | 13 | 50 |
| W2 Opportunity-rich | 24 | 24 | 16 | 16 |

分类以同一个设计参考点 `(6 核, 62.5 RAM)` 和原始联合响应计算。运行时使用实际节点比例配额重新分类。W1 以固定组合种子从十种合格模板等概率抽取 80 个作业，再打乱顺序。W2 的每波使用 6 个 ResNet-18、6 个 M5、4 个 AlexNet/ShuffleNet、4 个 BERT/DeepSpeech/Transformer/GNMT，波内顺序由种子决定。两套工作负载都在 0、120、240、360 秒各到达 20 个作业。种子 0 的两份 CSV 和各次原始记录保存完整作业目录。 [输入文件](experiments/camp-v1.2/inputs)

## 资源容量

对每个族独立生成有相反 CPU/RAM 偏移的节点。7 节点与 6 节点序列的偏移均值均为 1。容量以 80 个作业的最优资源需求之和为参考，经压力比例、节点偏移和取整计算，同时保留 4 个 GPU 槽位最低合法资源。W1 的最低、源比例及最优 CPU/RAM 总量分别为 `(80,1666.4)`、`(240,5000)`、`(406,5979.08)`。W2 为 `(80,1666.4)`、`(240,5000)`、`(576,8499.96)`。RAM 为 Synergy 名义单位。

| 场景 | CPU 占总最优 | RAM 占总最优 | 比较目的 |
| --- | ---: | ---: | --- |
| P1 | 100% | 100% | 总预算较充足 |
| P2 | 70% | 100% | CPU 压力 |
| P3 | 100% | 70% | RAM 压力 |
| P4 | 85% | 85% | 双维压力 |

分区内部节点容量各异，以上比例是集群总量设计。满 GPU 快照中空闲槽位稀缺，前几波允许新到作业在多个同类型节点间放置。验证阶段记录每个作业在 Sia 原始方案和 CAMP 方案下的合法节点、容量差异、候选数和实际收益审计通过数。 [固定场景配置](experiments/camp-v1.2/inputs)
