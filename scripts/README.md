# scripts 目录说明

本目录仅保留精简协作版项目的核心脚本。

## 数据与标注

- `build_balanced_samples.py`：生成均衡标注清单。
- `build_weak_label_candidate_pool.py`：生成弱标签补标候选池。
- `audio_labeler_desktop.py`：桌面端人工标注工具。
- `train_error_baselines.py`：整合标注、ASR、文本和音频特征，生成训练数据并训练传统基线。

## 错误识别

- `train_wav2vec_baseline.py`：wav2vec2 embedding-only 基线。
- `train_selective_fusion.py`：当前最终错误识别方案，按发音类、内容类、流畅类标签选择不同特征组合。

## 评分回归

- `train_score_baselines.py`：评分分类/回归基线。
- `train_score_regression_optimized.py`：优化版评分回归。

## 结果输出

- `analyze_results_and_plot.py`：生成阶段性分析图，包括标签频次、评分分布、标签共现热力图、模型 F1 对比等。
- `plot_final_results.py`：生成最终结果图表。
- `draw_project_overview.py`：生成项目概述图。

注意：wav2vec2 相关脚本需要原始音频和模型文件。本精简版默认不包含这些大文件。

## 图表对应关系

| 图表 | 生成脚本 |
| --- | --- |
| `analysis_figs/label_distribution.png` | `analyze_results_and_plot.py` |
| `analysis_figs/score_distribution.png` | `analyze_results_and_plot.py` |
| `analysis_figs/label_cooccurrence_heatmap.png` | `analyze_results_and_plot.py` |
| `final_result_figs/labelf1.png`、`labelf1_filtered.png`、`labelf1_expected.png`、`per_label_f1.png` | `plot_final_results.py` |
| `final_result_figs/label_distribution.png` | `plot_final_results.py` |
| `final_result_figs/score_distribution.png` | `plot_final_results.py` |
| `final_result_figs/score_error_correlation.png` | `plot_final_results.py` |
| `final_result_figs/score_regression_summary.png` | `plot_final_results.py` |
