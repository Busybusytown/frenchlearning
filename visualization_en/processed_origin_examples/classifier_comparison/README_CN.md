# 分类器性能对比与最佳模型后续分析

本文件夹基于当前代码和已有实验报告整理分类器对比结果。当前代码中已经实现并有结果的分类器包括 Logistic Regression、Random Forest、ExtraTrees 和 LinearSVC；未发现 XGBoost、LightGBM 或 CatBoost 的实现与实验结果，因此本次不将它们作为已有结果绘图。

注意：项目中的错误诊断和三维评分是两条建模主线。错误诊断属于 10 标签多标签分类任务；三维评分属于 0-5 分等级分类/有序分类任务。二者都可以归入分类问题，但评价指标和输出含义不同，不建议混在同一张“分类器性能对比表”里。

## 主要结论

- 最佳总体方案：`selective_fusion_tuned`，Macro-F1 = `0.6021`，Micro-F1 = `0.6667`，弱标签平均 F1 = `0.4269`。
- 最佳单一分类器结果：`embedding_only_tuned`，分类器为 `Logistic Regression`，Macro-F1 = `0.5905`，Micro-F1 = `0.6504`。
- `Selective Fusion` 是混合策略：发音类标签主要使用 Random Forest，内容类和流畅类标签主要使用 Logistic Regression，并按标签调阈值。

## 文件说明

- `classifier_code_inventory.csv`：代码中分类器是否存在、是否用于当前任务的清单。
- `classifier_comparison_all_runs.csv`：所有已解析实验运行的性能结果。
- `classifier_comparison_best_by_algorithm.csv`：按分类器家族选出的最佳结果。
- `classifier_comparison_per_label_metrics.csv`：所有模型逐标签 Precision、Recall、F1。
- `best_model_selection_summary.csv`：最佳总体方案与最佳单一分类器的摘要。
- `best_overall_strategy_per_label_metrics.csv`：最佳总体方案的逐标签后续分析数据。
- `best_single_classifier_per_label_metrics.csv`：最佳单一分类器的逐标签后续分析数据。
- `model_and_strategy_table.md`：论文可用的模型与整体策略说明表。
- `model_and_strategy_table.csv`：模型与整体策略说明表的 CSV 版本。
- `figures/`：高 DPI、Times New Roman 字体的参考图。

## 论文写法建议

可以先用 `classifier_comparison_best_by_algorithm.csv` 展示不同分类器家族的整体对比，再说明当前最优结果来自 `Selective Fusion` 混合策略。后续逐标签分析建议基于 `best_overall_strategy_per_label_metrics.csv` 展开，同时用最佳单一分类器结果作为对照。
