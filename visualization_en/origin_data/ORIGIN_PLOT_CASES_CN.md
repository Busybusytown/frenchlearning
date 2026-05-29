# Origin 绘图数据说明

本目录中的 CSV 文件已经整理为英文列名和英文图例文本，适合直接导入 Origin 绘图。整体思路是：Origin 负责柱状图、折线图、散点图、分组柱状图等常规论文图；矩阵型热力图由 Python 直接生成，并在 `../python_figures/` 中保存高 DPI 图片。

## 一、原始数据分析类图

1. `origin_label_distribution_bar.csv`
   - 推荐图型：柱状图。
   - X 轴：`label_display`。
   - Y 轴：`positive_count` 或 `positive_rate`。
   - 用途：展示 10 类朗读错误标签的样本不均衡情况。

2. `origin_score_distribution_grouped_bar.csv`
   - 推荐图型：分组柱状图。
   - X 轴：`score_value`。
   - 分组字段：`score_dimension`。
   - Y 轴：`sample_count`。
   - 用途：比较三个评分维度在 0-5 分上的分布。

3. `origin_score_summary_column_bar.csv`
   - 推荐图型：带误差线柱状图。
   - X 轴：`score_dimension`。
   - Y 轴：`mean`。
   - 误差线：`std`。
   - 用途：概括三个评分维度的均值和离散程度。

4. `origin_score_vs_error_scatter.csv`
   - 推荐图型：散点图。
   - X 轴：`error_label_count`。
   - Y 轴：`accuracy_score`、`fluency_order_score` 或 `smoothness_score`。
   - 用途：观察错误标签数量与人工评分之间的关系。

5. `origin_dataset_speaker_profile.csv`
   - 推荐图型：排序柱状图。
   - X 轴：`speaker_id`。
   - Y 轴：`sample_count`、`mean_error_label_count` 或三个均值评分列。
   - 用途：分析不同说话人的样本量、平均错误数量和平均评分。

6. `origin_dataset_text_profile.csv`
   - 推荐图型：排序柱状图或折线图。
   - X 轴：`text_id`。
   - Y 轴：`mean_wer_proxy`、`mean_word_overlap_ratio` 或 `mean_duration_sec`。
   - 用途：比较不同朗读文本的 ASR 对齐难度和平均时长。

7. `origin_dataset_error_count_vs_score.csv`
   - 推荐图型：多折线图或分组柱状图。
   - X 轴：`error_label_count`。
   - Y 轴：三个 `mean_*_score` 字段。
   - 用途：展示错误种类数量增加时，三个评分维度的平均变化。

8. `origin_dataset_feature_score_correlation_long.csv`
   - 推荐图型：分组柱状图。
   - X 轴：`feature`。
   - 分组字段：`score_dimension`。
   - Y 轴：`pearson_r`。
   - 用途：展示声学/文本特征与人工评分之间的相关性。

## 二、分类模型与预测结果类图

9. `origin_model_overview_all_methods.csv`
   - 推荐图型：分组柱状图。
   - X 轴：`method`。
   - Y 轴：`macro_f1`、`micro_f1`，可选 `weak_avg_f1`。
   - 用途：比较不同分类方案的整体性能。

10. `origin_model_per_label_metrics_long.csv`
   - 推荐图型：可筛选分组柱状图。
   - 筛选字段：`method` 或 `label_group`。
   - X 轴：`label_display`。
   - Y 轴：`precision`、`recall`、`f1`。
   - 用途：分析不同模型在每个错误标签上的识别能力。

11. `origin_model_weak_label_overview.csv`
   - 推荐图型：排序柱状图。
   - X 轴：`method`。
   - Y 轴：`weak_avg_f1`。
   - 用途：重点比较漏读、替换、长停顿、重复这 4 个弱标签的识别效果。

12. `origin_selective_fusion_precision_recall_f1.csv`
   - 推荐图型：分组柱状图或折线-符号图。
   - X 轴：`label_display`。
   - Y 轴：`precision`、`recall`、`f1`。
   - 用途：展示最终 Selective Fusion 方案在各标签上的性能。

13. `origin_prediction_label_confusion_metrics.csv`
   - 推荐图型：堆叠柱状图或分组柱状图。
   - X 轴：`label_display`。
   - Y 轴：`tp`、`fp`、`fn`、`tn`，或 `precision`、`recall`、`f1`。
   - 用途：从预测结果角度分析误报、漏报和正确识别情况。

14. `origin_score_prediction_model_metrics.csv`
   - 推荐图型：分组柱状图。
   - X 轴：`model`。
   - Y 轴：`mae`、`rmse`、`exact_round_accuracy`、`within_one_accuracy`。
   - 筛选字段：`task`。
   - 用途：比较不同评分预测模型在三个评分任务上的误差。

15. `origin_score_prediction_scatter_and_residuals.csv`
   - 推荐图型：预测散点图或残差图。
   - X 轴：`y_true`。
   - Y 轴：`y_pred` 或 `error`。
   - 用途：观察评分预测是否存在系统性偏高或偏低。

## 三、弱标签候选池分析类图

16. `origin_weak_candidate_risk_summary.csv`
   - 推荐图型：带误差线柱状图。
   - X 轴：`risk_dimension`。
   - Y 轴：`mean`。
   - 误差线：`std`。
   - 用途：比较不同弱标签风险指标的整体水平。

17. `origin_weak_candidate_top100_combined_risk.csv`
   - 推荐图型：排序柱状图。
   - X 轴：`rank`。
   - Y 轴：`combined_risk`。
   - 用途：展示最值得优先复核/补标的前 100 条样本。

18. `origin_weak_candidate_combined_risk_bins.csv`
   - 推荐图型：直方图式柱状图。
   - X 轴：`combined_risk_bin`。
   - Y 轴：`candidate_count`。
   - 用途：展示弱标签候选样本的风险分布。

## 四、Python 直接生成的热力图

以下矩阵型图已经由 Python 生成高 DPI PNG，位于 `../python_figures/`：

- `label_cooccurrence_heatmap_counts.png`：标签共现次数热力图。
- `label_conditional_heatmap_rates.png`：标签条件共现比例热力图。
- `model_label_f1_heatmap.png`：模型-标签 F1 热力图。
- `feature_score_correlation_heatmap.png`：特征-评分相关性热力图。

对应的矩阵数据也保存在本目录中，便于追溯或二次绘图：

- `python_source_label_cooccurrence_count_matrix.csv`
- `python_source_label_conditional_rate_matrix.csv`
- `python_source_model_label_f1_matrix.csv`
- `python_source_feature_score_correlation_matrix.csv`

## 五、建议的论文/汇报图组合

如果需要做一组完整结果图，建议优先选择：

1. 标签分布柱状图，说明数据不均衡。
2. 评分分布分组柱状图，说明评分任务的数据基础。
3. 模型总体性能对比图，说明不同方案的整体差异。
4. Selective Fusion 逐标签 P/R/F1 图，展示最终方案优势和短板。
5. 模型-标签 F1 热力图，展示不同分类器对不同错误类型的适配差异。
6. 评分预测 MAE/RMSE 对比图，说明评分回归表现。
7. 弱标签候选池风险分布图，说明下一轮补标策略。
