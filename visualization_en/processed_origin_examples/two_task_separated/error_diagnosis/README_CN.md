# 错误诊断任务绘图说明

任务定义：10 标签多标签分类任务。

评价方式：主指标使用 Macro-F1，以避免高频标签主导整体判断；Micro-F1 反映总体样本级表现；weak_avg_f1 单独观察 omission、substitution、long_pause、repetition 四类弱标签。

最佳当前方案：`selective_fusion_tuned`，Macro-F1 = `0.6021`，Micro-F1 = `0.6667`，弱标签平均 F1 = `0.4269`。

## 数据文件

- `error_diagnosis_model_comparison.csv`：错误诊断完整模型对比数据。
- `error_diagnosis_simplified_model_comparison.csv`：论文主文推荐使用的简化模型对比数据。
- `error_diagnosis_feature_selection_comparison.csv`：输入特征选择对比数据。
- `error_diagnosis_classifier_selection_comparison.csv`：分类器选择对比数据。
- `error_diagnosis_prediction_model_metrics.csv`：已有逐样本预测文件中的模型性能汇总。
- `error_diagnosis_best_available_sample_predictions.csv`：当前可用最佳逐样本预测结果。
- `error_diagnosis_best_available_prediction_distribution.csv`：当前可用最佳模型的逐标签预测分布。
- `error_diagnosis_per_label_metrics.csv`：所有错误诊断模型逐标签 P/R/F1。
- `error_diagnosis_best_model_per_label.csv`：最佳错误诊断模型逐标签分析数据。

## 图像文件

- `figures/error_diagnosis_model_comparison.png`
- `figures/error_diagnosis_feature_selection.png`
- `figures/error_diagnosis_classifier_selection.png`
- `figures/error_diagnosis_sample_prediction_distribution.png`
- `figures/error_diagnosis_label_prediction_distribution.png`
- `figures/error_diagnosis_best_model_per_label.png`
