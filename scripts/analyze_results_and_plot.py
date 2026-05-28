from __future__ import annotations

import ast
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


APP_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = APP_DIR / "training_dataset.csv"
WEAK_REPORT_PATH = APP_DIR / "weak_label_experiment_report.txt"
W2V_REPORT_PATH = APP_DIR / "wav2vec_baseline_report.txt"
PRED_PATH = APP_DIR / "weak_label_predictions.csv"
OUT_DIR = APP_DIR / "results" / "figures" / "analysis"
SUMMARY_PATH = APP_DIR / "results" / "reports" / "result_analysis_summary_cn.md"

LABEL_MAP = {
    "nasal_vowel_error": "鼻化元音错误",
    "r_error": "r 发音错误",
    "devoicing_of_voiced_consonants": "浊辅音清化",
    "mispronunciation": "发音错误",
    "liaison_enchainement_error": "联诵与连音错误",
    "final_consonant_omission": "词尾辅音弱化/脱落",
    "omission": "漏读",
    "substitution": "替换成别的词",
    "long_pause": "明显长停顿",
    "repetition": "自我修正与重复",
}

SCORE_MAP = {
    "accuracy_score": "读得准不准",
    "fluency_order_score": "读得顺不顺",
    "smoothness_score": "读的流畅程度",
}

WEAK_LABELS = ["omission", "substitution", "long_pause", "repetition"]
LABELS = list(LABEL_MAP.keys())

METHOD_NAME_MAP = {
    "scalar_only_default": "传统特征\n默认阈值",
    "scalar_only_tuned": "传统特征\n调阈值",
    "embedding_only_default": "wav2vec2\n默认阈值",
    "embedding_only_tuned": "wav2vec2\n调阈值",
    "fusion_tuned": "融合特征\n调阈值",
    "embedding_only_rf_oversample_tuned": "wav2vec2 + RF\n过采样+调阈值",
    "embedding_only_logreg_oversample_tuned": "wav2vec2 + LR\n过采样+调阈值",
}


def configure_style() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 140


def ensure_out_dir() -> None:
    OUT_DIR.mkdir(exist_ok=True)


def parse_wav2vec_report(text: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith(("scalar_only_", "embedding_only_", "fusion_")):
            continue
        if "macro-F1" not in line:
            continue
        name_match = re.match(r"\[(.+?)\]", line)
        f1_match = re.search(r"macro-F1=([0-9.]+)", line)
        if name_match and f1_match:
            metrics[name_match.group(1)] = float(f1_match.group(1))
    return metrics


def parse_weak_report(text: str) -> tuple[pd.DataFrame, dict[str, dict[str, dict[str, float]]]]:
    rows = []
    per_method: dict[str, dict[str, dict[str, float]]] = {}
    current_method = None

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        method_match = re.match(
            r"^\[(.+?)\]\s+macro_f1=([0-9.]+)\s+micro_f1=([0-9.]+)\s+weak_avg_f1=([0-9.]+)$",
            line,
        )
        if method_match:
            current_method = method_match.group(1)
            rows.append(
                {
                    "method": current_method,
                    "macro_f1": float(method_match.group(2)),
                    "micro_f1": float(method_match.group(3)),
                    "weak_avg_f1": float(method_match.group(4)),
                }
            )
            per_method[current_method] = {}
            continue

        if current_method is None:
            continue

        label_match = re.match(
            r"^\s+([a-z_]+): precision=([0-9.]+) recall=([0-9.]+) f1=([0-9.]+)$",
            line,
        )
        if label_match:
            per_method[current_method][label_match.group(1)] = {
                "precision": float(label_match.group(2)),
                "recall": float(label_match.group(3)),
                "f1": float(label_match.group(4)),
            }

    summary_df = pd.DataFrame(rows)
    return summary_df, per_method


def plot_label_distribution(df: pd.DataFrame) -> None:
    counts = df[LABELS].sum().sort_values(ascending=False)
    labels_zh = [LABEL_MAP[c] for c in counts.index]

    plt.figure(figsize=(10, 6))
    ax = sns.barplot(x=counts.values, y=labels_zh, palette="Blues_r")
    ax.set_title("图1 标签频次分布")
    ax.set_xlabel("正例数量")
    ax.set_ylabel("")
    for idx, value in enumerate(counts.values):
        ax.text(value + 1.0, idx, str(int(value)), va="center")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "label_distribution.png", bbox_inches="tight")
    plt.close()


def plot_score_distribution(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, col in zip(axes, SCORE_MAP.keys()):
        counts = df[col].value_counts().sort_index()
        sns.barplot(x=counts.index.astype(str), y=counts.values, ax=ax, color="#5B8FF9")
        ax.set_title(SCORE_MAP[col])
        ax.set_xlabel("评分")
        ax.set_ylabel("样本数")
        for idx, value in enumerate(counts.values):
            ax.text(idx, value + 1.0, str(int(value)), ha="center")
    fig.suptitle("图2 三个评分维度分布", y=1.02, fontsize=14)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "score_distribution.png", bbox_inches="tight")
    plt.close()


def plot_label_cooccurrence(df: pd.DataFrame) -> pd.DataFrame:
    matrix = pd.DataFrame(index=LABELS, columns=LABELS, dtype=float)
    for a in LABELS:
        for b in LABELS:
            matrix.loc[a, b] = int(((df[a] == 1) & (df[b] == 1)).sum())
    matrix.index = [LABEL_MAP[c] for c in matrix.index]
    matrix.columns = [LABEL_MAP[c] for c in matrix.columns]

    plt.figure(figsize=(10.5, 8.5))
    sns.heatmap(matrix, annot=True, fmt=".0f", cmap="YlOrRd")
    plt.title("图3 标签共现热力图")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "label_cooccurrence_heatmap.png", bbox_inches="tight")
    plt.close()
    return matrix


def plot_macro_f1_comparison(w2v_metrics: dict[str, float], weak_df: pd.DataFrame) -> None:
    data = {
        "scalar_only_default": w2v_metrics.get("scalar_only_default"),
        "scalar_only_tuned": w2v_metrics.get("scalar_only_tuned"),
        "embedding_only_default": w2v_metrics.get("embedding_only_default"),
        "embedding_only_tuned": w2v_metrics.get("embedding_only_tuned"),
        "fusion_tuned": w2v_metrics.get("fusion_tuned"),
        "embedding_only_rf_oversample_tuned": fetch_metric(weak_df, "embedding_only_rf_oversample_tuned", "macro_f1"),
        "embedding_only_logreg_oversample_tuned": fetch_metric(weak_df, "embedding_only_logreg_oversample_tuned", "macro_f1"),
    }
    chart_df = (
        pd.DataFrame({"method": list(data.keys()), "macro_f1": list(data.values())})
        .dropna()
        .assign(method_label=lambda x: x["method"].map(METHOD_NAME_MAP))
        .sort_values("macro_f1", ascending=True)
    )

    plt.figure(figsize=(10.5, 6))
    ax = sns.barplot(data=chart_df, x="macro_f1", y="method_label", palette="crest")
    ax.set_title("图4 不同方法整体 Macro-F1 对比")
    ax.set_xlabel("Macro-F1")
    ax.set_ylabel("")
    for i, v in enumerate(chart_df["macro_f1"]):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center")
    plt.xlim(0, max(chart_df["macro_f1"]) + 0.08)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "model_macro_f1_comparison.png", bbox_inches="tight")
    plt.close()


def fetch_metric(df: pd.DataFrame, method: str, metric: str) -> float | None:
    sub = df[df["method"] == method]
    if sub.empty:
        return None
    return float(sub.iloc[0][metric])


def plot_threshold_gain(w2v_metrics: dict[str, float], weak_df: pd.DataFrame) -> None:
    rows = [
        ("传统特征", w2v_metrics.get("scalar_only_default"), w2v_metrics.get("scalar_only_tuned")),
        ("wav2vec2", w2v_metrics.get("embedding_only_default"), w2v_metrics.get("embedding_only_tuned")),
        (
            "专项过采样+LR",
            fetch_metric(weak_df, "embedding_only_logreg_oversample_default", "macro_f1"),
            fetch_metric(weak_df, "embedding_only_logreg_oversample_tuned", "macro_f1"),
        ),
        (
            "专项过采样+RF",
            fetch_metric(weak_df, "embedding_only_rf_oversample_default", "macro_f1"),
            fetch_metric(weak_df, "embedding_only_rf_oversample_tuned", "macro_f1"),
        ),
    ]
    chart_df = pd.DataFrame(rows, columns=["方法", "默认阈值", "调阈值"])
    melted = chart_df.melt(id_vars="方法", var_name="设置", value_name="macro_f1").dropna()

    plt.figure(figsize=(10, 5.8))
    ax = sns.barplot(data=melted, x="方法", y="macro_f1", hue="设置", palette=["#91CC75", "#EE6666"])
    ax.set_title("图5 阈值优化前后整体 Macro-F1 变化")
    ax.set_xlabel("")
    ax.set_ylabel("Macro-F1")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=2, fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "threshold_gain_comparison.png", bbox_inches="tight")
    plt.close()


def plot_weak_label_avg_f1(weak_df: pd.DataFrame) -> None:
    subset = weak_df[weak_df["tuned_threshold"]].copy()
    subset = subset.sort_values("weak_avg_f1", ascending=False).head(8)
    subset["方法"] = subset["method"]

    plt.figure(figsize=(10.5, 6))
    ax = sns.barplot(data=subset, x="weak_avg_f1", y="方法", palette="magma")
    ax.set_title("图6 弱标签专项平均 F1 对比")
    ax.set_xlabel("弱标签平均 F1")
    ax.set_ylabel("")
    for i, v in enumerate(subset["weak_avg_f1"]):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "weak_label_avg_f1_comparison.png", bbox_inches="tight")
    plt.close()


def add_summary_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    split = df["method"].str.extract(
        r"^(scalar_only|embedding_only|fusion)_([a-z]+)_oversample_(default|tuned)$"
    )
    df["feature_type"] = split[0]
    df["classifier"] = split[1]
    df["threshold_setting"] = split[2]
    df["tuned_threshold"] = df["threshold_setting"].eq("tuned")
    return df


def plot_per_label_f1(per_method: dict[str, dict[str, dict[str, float]]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    best_special = "embedding_only_logreg_oversample_tuned"
    best_overall = "embedding_only_rf_oversample_tuned"
    rows = []
    for label in LABELS:
        rows.append(
            {
                "标签": LABEL_MAP[label],
                "专项最优模型F1": per_method[best_special][label]["f1"],
                "整体最优模型F1": per_method[best_overall][label]["f1"],
            }
        )
    chart_df = pd.DataFrame(rows).sort_values("整体最优模型F1", ascending=True)
    melted = chart_df.melt(id_vars="标签", var_name="模型", value_name="F1")

    plt.figure(figsize=(11, 6.8))
    ax = sns.barplot(data=melted, x="F1", y="标签", hue="模型", palette=["#5470C6", "#EE6666"])
    ax.set_title("图7 各标签 F1 排名对比")
    ax.set_xlabel("F1")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "per_label_f1_best_models.png", bbox_inches="tight")
    plt.close()

    pr_rows = []
    for label in LABELS:
        pr_rows.append(
            {
                "标签": LABEL_MAP[label],
                "Precision": per_method[best_overall][label]["precision"],
                "Recall": per_method[best_overall][label]["recall"],
                "F1": per_method[best_overall][label]["f1"],
            }
        )
    pr_df = pd.DataFrame(pr_rows)
    return chart_df, pr_df


def plot_precision_recall(pr_df: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 7))
    ax = sns.scatterplot(
        data=pr_df,
        x="Recall",
        y="Precision",
        size="F1",
        hue="F1",
        sizes=(120, 420),
        palette="viridis",
        legend=False,
    )
    for _, row in pr_df.iterrows():
        ax.text(row["Recall"] + 0.01, row["Precision"], row["标签"], fontsize=9)
    ax.set_title("图8 各标签 Precision-Recall 对比")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "precision_recall_by_label.png", bbox_inches="tight")
    plt.close()


def build_weak_error_table(df: pd.DataFrame, per_method: dict[str, dict[str, dict[str, float]]]) -> pd.DataFrame:
    best_special = "embedding_only_logreg_oversample_tuned"
    positive_counts = df[WEAK_LABELS].sum().to_dict()
    analysis = {
        "omission": ("更依赖文本内容对齐", "加入词级对齐与编辑路径特征"),
        "substitution": ("正例较少且和误读边界接近", "增强 ASR 对比特征与正例重采样"),
        "long_pause": ("时序信息被整段 pooling 稀释", "加入帧级停顿与时长特征"),
        "repetition": ("正例很少且属于局部时序行为", "加入局部重复检测与滑窗表示"),
    }
    rows = []
    for label in WEAK_LABELS:
        rows.append(
            {
                "标签": LABEL_MAP[label],
                "正例数": int(positive_counts[label]),
                "当前最佳F1": round(per_method[best_special][label]["f1"], 4),
                "主要问题": "召回较高但精度偏低" if per_method[best_special][label]["recall"] > per_method[best_special][label]["precision"] else "边界仍不稳定",
                "推测原因": analysis[label][0],
                "下一步改进方向": analysis[label][1],
            }
        )
    return pd.DataFrame(rows)


def dataframe_to_markdown_table(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df.iterrows():
        values = [str(row[col]) for col in headers]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def plot_teaching_pipeline() -> None:
    steps = [
        "学生朗读音频",
        "wav2vec2 提取语音表征",
        "多标签错误识别",
        "输出错误类型与风险提示",
        "教师复核",
        "定向纠正训练",
    ]
    fig, ax = plt.subplots(figsize=(13, 2.8))
    ax.axis("off")
    x_positions = np.linspace(0.08, 0.92, len(steps))
    for idx, (x, text) in enumerate(zip(x_positions, steps)):
        ax.text(
            x,
            0.5,
            text,
            ha="center",
            va="center",
            fontsize=11,
            bbox={"boxstyle": "round,pad=0.5", "fc": "#E8F3FF", "ec": "#5B8FF9", "lw": 1.5},
        )
        if idx < len(steps) - 1:
            ax.annotate(
                "",
                xy=(x_positions[idx + 1] - 0.06, 0.5),
                xytext=(x + 0.06, 0.5),
                arrowprops={"arrowstyle": "->", "lw": 2, "color": "#5B8FF9"},
            )
    ax.set_title("图10 教学应用流程图", pad=10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "teaching_pipeline_diagram.png", bbox_inches="tight")
    plt.close()


def build_summary_markdown(
    df: pd.DataFrame,
    weak_df: pd.DataFrame,
    label_co_matrix: pd.DataFrame,
    per_label_df: pd.DataFrame,
    pr_df: pd.DataFrame,
    weak_error_df: pd.DataFrame,
) -> str:
    total = len(df)
    speaker_count = df["speaker_id"].nunique() if "speaker_id" in df.columns else "未知"
    best_special = weak_df.sort_values("weak_avg_f1", ascending=False).iloc[0]
    best_overall = weak_df.sort_values("macro_f1", ascending=False).iloc[0]
    label_counts = df[LABELS].sum().sort_values(ascending=False)

    good_labels = [
        "final_consonant_omission",
        "liaison_enchainement_error",
        "mispronunciation",
        "nasal_vowel_error",
        "devoicing_of_voiced_consonants",
        "r_error",
    ]
    weak_labels = WEAK_LABELS

    lines = []
    lines.append("# 法语朗读错误识别结果分析")
    lines.append("")
    lines.append("## 1. 数据画像")
    lines.append(f"- 当前数据集共 {total} 条样本，涉及 {speaker_count} 位说话人。")
    lines.append("- 两份标注数据集来自前期均匀抽样，因此整体更接近“好坏相对均匀”的教学诊断场景。")
    lines.append("- 10 个错误标签中，正例最多的是词尾辅音弱化/脱落、发音错误、浊辅音清化；最少的是替换成别的词和自我修正与重复。")
    lines.append("")
    lines.append("主要标签正例数：")
    for label, count in label_counts.items():
        lines.append(f"- {LABEL_MAP[label]}：{int(count)}")
    lines.append("")
    lines.append("## 2. 模型效果")
    lines.append(f"- 整体最优模型：`{best_overall['method']}`，10 标签 Macro-F1 = {best_overall['macro_f1']:.4f}")
    lines.append(f"- 弱标签专项最优模型：`{best_special['method']}`，4 个弱标签平均 F1 = {best_special['weak_avg_f1']:.4f}")
    lines.append("- 当前最有效的涨点组合来自 wav2vec2 波形表征、训练集过采样和每标签单独调阈值。")
    lines.append("- 在这批 200 条数据上，纯 wav2vec2 embedding 整体上优于传统标量特征，融合特征没有稳定超过 embedding-only。")
    lines.append("")
    lines.append("## 3. 各指标为什么识别得好或差")
    lines.append("识别效果较好的标签：")
    for label in good_labels:
        lines.append(f"- {LABEL_MAP[label]}")
    lines.append("")
    lines.append("这些标签识别较好的主要原因：")
    lines.append("- 它们与音段实现、音色变化、发音部位和联诵规则关系更直接，wav2vec2 更容易从波形中学习到稳定模式。")
    lines.append("- 这些错误的听感边界通常更清晰，人工标注一致性更高。")
    lines.append("- 样本量相对更足，不容易出现模型完全学不到的情况。")
    lines.append("")
    lines.append("识别效果较差的标签：")
    for label in weak_labels:
        lines.append(f"- {LABEL_MAP[label]}")
    lines.append("")
    lines.append("这些标签识别较弱的主要原因：")
    lines.append("- 漏读和替换更依赖词级内容对齐，单纯整段音频 embedding 很难知道具体漏了哪个词或替换了哪个词。")
    lines.append("- 长停顿和重复更依赖局部时序结构，而当前模型使用整段 pooling，细粒度节奏信息被平均掉了。")
    lines.append("- `substitution` 和 `repetition` 的正例数分别只有 25 和 24，样本不足会导致 Precision 与 Recall 波动较大。")
    lines.append("- 当前弱标签常见现象是 Recall 能被拉高，但 Precision 偏低，说明模型已经能感知风险，却还不能精确卡住边界。")
    lines.append("")
    lines.append("## 4. 机器学习对辅助法语教育的有效性")
    lines.append("- 当前系统已经能够较稳定识别一部分与发音质量密切相关的法语朗读错误，适合做课堂预筛查和课后反馈。")
    lines.append("- 它更像“辅助法语教育的诊断工具”，而不是完全替代教师的自动评分器。")
    lines.append("- 对发音类、联诵类和词尾辅音类错误，模型已有较强实用潜力。")
    lines.append("- 对漏读、替换、重复、长停顿等复杂错误，后续仍需结合更细粒度时序与文本对齐特征进一步提升。")
    lines.append("")
    lines.append("## 5. 图表说明")
    lines.append("- `analysis_figs/label_distribution.png`：标签频次柱状图")
    lines.append("- `analysis_figs/score_distribution.png`：三个评分维度分布")
    lines.append("- `analysis_figs/label_cooccurrence_heatmap.png`：标签共现热力图")
    lines.append("- `analysis_figs/model_macro_f1_comparison.png`：整体 Macro-F1 对比")
    lines.append("- `analysis_figs/threshold_gain_comparison.png`：调阈值前后提升")
    lines.append("- `analysis_figs/weak_label_avg_f1_comparison.png`：弱标签专项平均 F1")
    lines.append("- `analysis_figs/per_label_f1_best_models.png`：各标签 F1 排名对比")
    lines.append("- `analysis_figs/precision_recall_by_label.png`：各标签 Precision-Recall")
    lines.append("- `analysis_figs/teaching_pipeline_diagram.png`：辅助教学流程图")
    lines.append("")
    lines.append("## 6. 弱标签误差分析表")
    lines.append(dataframe_to_markdown_table(weak_error_df))
    return "\n".join(lines)


def main() -> None:
    configure_style()
    ensure_out_dir()

    df = pd.read_csv(DATASET_PATH)
    w2v_metrics = parse_wav2vec_report(W2V_REPORT_PATH.read_text(encoding="utf-8"))
    weak_df, per_method = parse_weak_report(WEAK_REPORT_PATH.read_text(encoding="utf-8"))
    weak_df = add_summary_columns(weak_df)
    pd.read_csv(PRED_PATH)

    plot_label_distribution(df)
    plot_score_distribution(df)
    label_co_matrix = plot_label_cooccurrence(df)
    plot_macro_f1_comparison(w2v_metrics, weak_df)
    plot_threshold_gain(w2v_metrics, weak_df)
    plot_weak_label_avg_f1(weak_df)
    per_label_df, pr_df = plot_per_label_f1(per_method)
    plot_precision_recall(pr_df)
    plot_teaching_pipeline()

    weak_error_df = build_weak_error_table(df, per_method)
    summary = build_summary_markdown(df, weak_df, label_co_matrix, per_label_df, pr_df, weak_error_df)
    SUMMARY_PATH.write_text(summary, encoding="utf-8")
    print(f"saved figures -> {OUT_DIR}")
    print(f"saved summary -> {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
