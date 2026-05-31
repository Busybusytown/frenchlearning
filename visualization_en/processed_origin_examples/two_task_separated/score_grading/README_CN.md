# 三维评分等级分类任务绘图说明

任务定义：0-5 分有序等级预测任务，同时比较分类模型与回归模型。

评价方式：主指标使用 Quadratic Weighted Kappa（QWK），因为它能体现 0-5 等级之间的有序距离；MAE/RMSE 用于解释平均偏差；Exact Accuracy 和 ±1 Accuracy 用于说明模型在实际评分容忍范围内的可用性。

各评分维度当前最佳模型（按 QWK 优先、MAE 次序选择）：

- `accuracy_score`：`regression/et_reg`，QWK = `0.2827`，MAE = `0.8903`，±1 Accuracy = `0.8214`。
- `fluency_order_score`：`regression/et_reg`，QWK = `0.2415`，MAE = `0.9430`，±1 Accuracy = `0.8571`。
- `smoothness_score`：`regression/ridge`，QWK = `0.3040`，MAE = `0.8701`，±1 Accuracy = `0.8750`。

## 数据文件

- `score_grading_classification_model_comparison.csv`：评分等级分类模型对比数据。
- `score_grading_ordinal_model_comparison.csv`：分类与回归模型统一后的有序评分对比数据。
- `score_grading_simplified_model_comparison.csv`：论文主文推荐使用的简化模型对比数据，保留 Logistic Regression、Random Forest、Ridge、RF Regressor、ExtraTrees Regressor 等具体模型。
- `score_grading_best_model_by_dimension.csv`：每个评分维度的最佳有序预测模型。
- `score_grading_confusion_matrix_long.csv`：评分等级混淆矩阵长表，包含 classification/regression/optimized_regression。
- `score_grading_grade_error_summary.csv`：等级误差摘要，包含 Exact Accuracy 与 ±1 Accuracy。

## 图像文件

- `figures/score_grading_best_qwk_by_dimension.png`
- `figures/score_grading_simplified_model_comparison.png`
- `figures/score_grading_best_mae_by_dimension.png`
- `figures/score_grading_best_within_one_by_dimension.png`
- `figures/score_grading_macro_f1_comparison.png`：仅保留作为分类模型补充图。
- `figures/score_grading_accuracy_comparison.png`：仅保留作为分类模型补充图。