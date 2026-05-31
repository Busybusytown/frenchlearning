# 双任务分开绘图与结果说明

本目录将项目结果拆成两个独立任务：

1. `error_diagnosis/`：错误诊断，多标签分类任务，输出 10 类朗读错误。
2. `score_grading/`：三维评分，0-5 分有序等级预测任务，输出 accuracy、fluency/order、smoothness 三个等级。

评价选择：

- 错误诊断是多标签分类，主指标采用 Macro-F1，补充 Micro-F1 与弱标签平均 F1。
- 评分任务是有序等级预测，主指标采用 Quadratic Weighted Kappa（QWK），补充 MAE、RMSE、Exact Accuracy 与 ±1 Accuracy。

这样组织后，论文中可以先介绍错误诊断模型对比，再单独介绍评分等级预测模型对比，最后在系统层面说明两者共同构成教学辅助诊断输出。
