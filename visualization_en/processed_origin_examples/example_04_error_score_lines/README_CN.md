# Example 04：错误数量与评分均值折线图数据

本文件夹是 `example_04_error_count_vs_score_lines.png` 对应的专用绘图数据，已经从原始训练集聚合处理完成，可以直接导入 Origin 绘制折线图。

## 文件说明

- `example_04_error_score_lines_wide.csv`
  - 宽表格式，推荐用于 Origin 的多 Y 折线图。
  - `Error_Count`：X 轴，表示一条样本中被标为正例的错误标签数量。
  - `Sample_Count`：该错误数量分组下的样本数。
  - `Accuracy_Mean`：该组样本的 accuracy 平均分。
  - `Fluency_Order_Mean`：该组样本的 fluency/order 平均分。
  - `Smoothness_Mean`：该组样本的 smoothness 平均分。
  - `X_Label`：带样本数的辅助横轴标签。

- `example_04_error_score_lines_long.csv`
  - 长表格式，适合在 Origin 中按 `Score_Dimension` 分组绘图。
  - `Error_Count`：X 轴。
  - `Score_Dimension`：评分维度。
  - `Mean_Score`：Y 轴。
  - `Sample_Count`：该分组样本数。

## Origin 推荐画法

优先使用宽表：

1. 导入 `example_04_error_score_lines_wide.csv`。
2. 设置 `Error_Count` 为 X 列。
3. 设置 `Accuracy_Mean`、`Fluency_Order_Mean`、`Smoothness_Mean` 为 Y 列。
4. 选择 `Plot > Basic 2D > Line + Symbol`，绘制三条折线。
5. Y 轴范围建议设置为 `0` 到 `5`。
6. 图例建议改为：
   - Accuracy
   - Fluency / Order
   - Smoothness

## 图形含义

该图用于展示：随着样本中错误标签数量增加，人工评分整体呈下降趋势。其中 `Error_Count=7` 的样本数只有 1 条，解释时应注意样本量过小。
