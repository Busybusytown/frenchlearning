# 数据目录说明

本目录只保留适合 Git 协作的轻量数据。

## 已包含

- `sample_group_1.csv`、`sample_group_2.csv`：两组均衡抽样清单。
- `sample_group_1_annotations.csv`、`sample_group_2_annotations.csv`：人工标注结果。
- `sample_groups_summary.txt`：抽样分桶统计。
- `weak_label_candidate_summary.txt`：弱标签候选池摘要。
- `ref/*.json`：ASR 推理结果引用文件。

项目根目录还包含：

- `training_dataset.csv`：当前监督训练主数据集。
- `weak_label_candidate_pool.csv`：弱标签补标候选池。

## 未包含

为保持项目轻量，以下数据没有纳入本精简版：

- 原始 wav 音频。
- 本地 wav2vec2 模型权重。

如需完整复现实验，请从原始项目或共享盘补充：

```text
data/voice/
models/wav2vec2-large-xlsr-53-french-local/
```
