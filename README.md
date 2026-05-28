# 法语朗读智能评分与错误诊断

这是从 `D:\fayu\franch_scoring` 重新整理出的精简协作版项目，保留核心代码、可提交数据、实验报告和结果图表，适合放入 Git 仓库与他人协作。

## 项目内容

本项目面向法语朗读教学辅助诊断，完成两类任务：

1. 多标签错误识别：预测 10 类朗读错误，包括鼻化元音错误、r 发音错误、浊辅音清化、发音错误、联诵与连音错误、词尾辅音弱化/脱落、漏读、替换、长停顿、自我修正与重复。
2. 三维评分回归：预测 `accuracy_score`、`fluency_order_score`、`smoothness_score` 三个 0-5 分评分维度。

当前最优错误识别方案为 `Selective Fusion`：

- 10 标签 Macro-F1：0.6021
- 4 个弱标签平均 F1：0.4269
- 评分回归最佳 MAE 约：accuracy 0.86，fluency 0.90，smoothness 0.87

## 目录结构

```text
frenchlearning/
  scripts/                      核心代码
  data/                         精简标注数据、抽样清单、ASR 结果引用
  results/
    reports/                    实验报告与中文总结
    figures/                    分析图与最终结果图
  docs/                         项目任务书、项目概述图、标注工具说明
  training_dataset.csv          监督训练数据集，200 条样本
  weak_label_candidate_pool.csv 弱标签补标候选池
```

## 核心脚本

| 脚本 | 作用 |
| --- | --- |
| `scripts/build_balanced_samples.py` | 从 ASR 结果和参考文本中按质量分桶抽样，生成标注清单。 |
| `scripts/audio_labeler_desktop.py` | 桌面标注工具，支持播放音频、三维评分和 10 类错误标签标注。 |
| `scripts/train_error_baselines.py` | 构建 `training_dataset.csv` 并训练传统特征基线。 |
| `scripts/train_wav2vec_baseline.py` | 提取 wav2vec2 embedding，训练 embedding-only 错误识别模型。 |
| `scripts/train_selective_fusion.py` | 最终多标签错误识别方案，按标签类型选择不同特征组合。 |
| `scripts/train_score_baselines.py` | 三维评分分类/回归基线实验。 |
| `scripts/train_score_regression_optimized.py` | 优化版评分回归实验。 |
| `scripts/analyze_results_and_plot.py` | 生成 `analysis_figs` 阶段性分析图，包括标签分布、评分分布、标签共现热力图等。 |
| `scripts/plot_final_results.py` | 生成最终结果图表。 |
| `scripts/draw_project_overview.py` | 生成项目概述图。 |

## 数据说明

本精简版包含可提交的小型数据与结果：

- `training_dataset.csv`：200 条人工标注样本。
- `weak_label_candidate_pool.csv`：1477 条弱标签补标候选。
- `data/sample_group_*.csv`：两组均衡抽样清单。
- `data/sample_group_*_annotations.csv`：两组人工标注结果。
- `data/ref/*.json`：ASR 推理结果引用文件。

为保持仓库轻量，以下内容未纳入：

- 原始 wav 音频。
- wav2vec2 模型权重。
- `build/`、`dist/`、`.exe` 等构建产物。

如果需要完整复现实验，请把原始项目中的音频和模型放回对应位置：

```text
data/voice/
models/wav2vec2-large-xlsr-53-french-local/
```

## 环境安装

建议使用 Python 3.10+。

```powershell
cd D:\fayu\frenchlearning
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

如需运行 wav2vec2 相关脚本，还需要安装与你的 CUDA/CPU 环境匹配的 PyTorch。

## 推荐运行顺序

完整数据齐全时：

```powershell
python scripts/train_selective_fusion.py
python scripts/train_score_regression_optimized.py
python scripts/analyze_results_and_plot.py
python scripts/plot_final_results.py
```

只查看结果时：

- 阅读 `results/reports/final_summary.txt`
- 查看 `docs/项目概述图.png`
- 查看 `results/figures/final/`
- 查看 `results/figures/analysis/`

## Git 协作建议

本目录已按轻量协作项目整理，可以直接初始化 Git：

```powershell
git init
git add .
git commit -m "Initial lightweight french learning project"
```

后续协作建议每个功能单独开分支，例如：

```powershell
git checkout -b feature/score-regression
git checkout -b feature/weak-label-improvement
```

不要把原始音频、模型权重、exe、build 缓存直接提交到 Git。大文件可使用网盘、Git LFS 或 DVC 单独管理。
