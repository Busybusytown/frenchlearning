# 特征与标签表格说明

本文件夹用于存放论文可用的特征与标签说明表。

## 文件

- `feature_label_description_table.md`
  - Markdown 版本，适合直接复制到论文草稿、开题报告或附录中。

- `feature_label_description_table.csv`
  - CSV 版本，适合导入 Excel、WPS、Origin 或 Word 后进一步排版。

## 内容范围

表格覆盖 `training_dataset.csv` 中的全部 52 个字段，包括：

- 样本元信息：音频路径、说话人、文本编号、ASR 来源。
- 文本与 ASR 对齐特征：词数、词重合率、WER proxy、CER proxy 等。
- 语速与时长特征：每秒词数、每秒字符数、音频时长。
- 声学特征：RMS、峰值、过零率、幅度分布、频谱质心、频谱带宽、MFCC 等。
- 停顿特征：静音比例、停顿次数 proxy、长停顿比例 proxy。
- 评分标签：accuracy、fluency/order、smoothness 三个 0-5 分维度。
- 错误诊断标签：10 类二分类朗读错误标签。

## 论文使用建议

如果正文篇幅充足，可以将 Markdown 表格压缩后放入“数据与特征工程”章节；如果正文篇幅有限，建议正文只列特征类别与代表字段，将完整字段说明表放入附录。
