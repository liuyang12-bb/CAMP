# Synergy 公开画像目录

源版本为 `msr-fiddle/synergy@1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c`。目录文件收录 33 张原始矩阵、源路径、原始文件 SHA-256、源 GPU 数、声明的 Batch Size、可确认的轴、归一化参考点和使用范围。提取器只读取固定 Git blob 中的字面量。 [机器可读目录](experiments/camp-v1.2/inputs/synergy_catalog.json) · [源制品](https://github.com/msr-fiddle/synergy/tree/1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c) · [许可证](experiments/camp-v1.1/synergy-source/LICENSE.md)

| 可用于本实验的 12 张单 GPU 表 | 文件 | 源 Batch Size |
| --- | --- | ---: |
| AlexNet | `alexnet_1.py` | 512 |
| BERT | `bert_1.py` | 20 |
| DeepSpeech | `deepspeech_1.py` | 20 |
| GNMT | `gnmt_1.py` | 128 |
| LSTM | `lstm_1.py` | 20 |
| M5 | `m5_1.py` | 512 |
| MobileNet | `mobilenet_1.py` | 512 |
| ResNet-18 | `res18_1.py` | 512 |
| ResNet-50 | `res50_1.py` | 512 |
| ShuffleNet | `shufflenet_1.py` | 512 |
| Transformer | `transformer_1.py` | 128 |
| VAE | `vae_1.py` | 20 |

单 GPU 表的 CPU 轴为 `[1,2,3,4,5,6,9,12,24]` 核，RAM 轴为 `[20.83,62.5,125,187.5,250]` 个 Synergy 名义单位，参考为 `(3,62.5)`。多 GPU 文件可能缺列或具有零占位值，目录原样保留并标注，当前实验采用单 GPU，避免猜测其列映射。官方模拟器的 `use_scores_from_tput()` 自身选用单 GPU 模型作为默认模板。 [Synergy 模拟器模型选择](https://github.com/msr-fiddle/synergy/blob/1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c/simulator/jobs/model.py)

论文的 optimistic profiling 在高缓存下测 CPU 伸缩，再通过缓存命中、内存与磁盘吞吐估计较低 RAM 配额时的联合响应。公开矩阵没有逐格测量标识，本实验按官方发布模板使用，真实硬件验证需独立性能画像。 [Synergy OSDI 论文](https://www.usenix.org/conference/osdi22/presentation/mohan)

映射模式为 `exact_template`、`shared_normalized_template` 与 `synthetic_debug`。主实验采用第二种，同一个源表按 `(3,62.5)` 响应归一化后映射至所选 Sia GPU 配置。只按实际配置 GPU 数转换配额单位。Sia 原生吞吐模型单独提供 GPU、Batch Size 与应用的基准 Goodput。共享曲面跨 GPU 和 Batch Size 的有效性是仿真假设，硬件置信度留空。
