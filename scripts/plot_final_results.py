from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


APP_DIR = Path(__file__).resolve().parent.parent
TRAINING_DATASET = APP_DIR / "training_dataset.csv"
OUT_DIR = APP_DIR / "results" / "figures" / "final"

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

ERROR_METRICS = {
    "embedding_only_tuned": {"macro_f1": 0.5845, "weak_avg_f1": 0.3949},
    "full_fusion_tuned": {"macro_f1": 0.5332, "weak_avg_f1": 0.3159},
    "selective_fusion_tuned": {"macro_f1": 0.6021, "weak_avg_f1": 0.4269},
}

PER_LABEL = {
    "nasal_vowel_error": {"precision": 0.5306, "recall": 0.9286, "f1": 0.6753},
    "r_error": {"precision": 0.4694, "recall": 0.9583, "f1": 0.6301},
    "devoicing_of_voiced_consonants": {"precision": 0.4815, "recall": 1.0000, "f1": 0.6500},
    "mispronunciation": {"precision": 0.6607, "recall": 1.0000, "f1": 0.7957},
    "liaison_enchainement_error": {"precision": 0.6591, "recall": 0.8788, "f1": 0.7532},
    "final_consonant_omission": {"precision": 0.7083, "recall": 0.9444, "f1": 0.8095},
    "omission": {"precision": 0.2857, "recall": 0.4000, "f1": 0.3333},
    "substitution": {"precision": 0.6667, "recall": 0.3636, "f1": 0.4706},
    "long_pause": {"precision": 0.3333, "recall": 0.9231, "f1": 0.4898},
    "repetition": {"precision": 0.2857, "recall": 0.7500, "f1": 0.4138},
}

REG_RESULTS = {
    "accuracy_score": {"best_model": "rf_reg", "mae": 0.8627, "rmse": 1.1371, "qwk": 0.2827},
    "fluency_order_score": {"best_model": "rf_reg", "mae": 0.9003, "rmse": 1.2034, "qwk": 0.2415},
    "smoothness_score": {"best_model": "ridge", "mae": 0.8701, "rmse": 1.2667, "qwk": 0.3040},
}

SCORE_NAME_MAP = {
    "accuracy_score": "读得准不准",
    "fluency_order_score": "读得顺不顺",
    "smoothness_score": "读的流畅程度",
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
    plt.rcParams["figure.dpi"] = 150


def ensure_out_dir() -> None:
    OUT_DIR.mkdir(exist_ok=True)


def plot_error_overview() -> None:
    df = pd.DataFrame(
        [
            {"方法": "Embedding Only", "Macro-F1": 0.5845, "弱标签平均F1": 0.3949},
            {"方法": "Full Fusion", "Macro-F1": 0.5332, "弱标签平均F1": 0.3159},
            {"方法": "Selective Fusion", "Macro-F1": 0.6021, "弱标签平均F1": 0.4269},
        ]
    )
    melted = df.melt(id_vars="方法", var_name="指标", value_name="数值")
    plt.figure(figsize=(8.6, 5.6))
    ax = sns.barplot(data=melted, x="方法", y="数值", hue="指标", palette=["#4E79A7", "#E15759"])
    ax.set_title("错误识别总体效果对比")
    ax.set_ylim(0, 0.72)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=2, fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "error_overview.png", bbox_inches="tight")
    plt.close()


def plot_per_label_f1() -> None:
    rows = []
    for key, metric in PER_LABEL.items():
        rows.append({"标签": LABEL_MAP[key], "F1": metric["f1"]})
    df = pd.DataFrame(rows).sort_values("F1", ascending=True)
    plt.figure(figsize=(9.2, 6.4))
    ax = sns.barplot(data=df, x="F1", y="标签", palette="crest")
    ax.set_title("各错误识别效果")
    ax.set_xlim(0, 0.9)
    ax.set_ylabel("错误类型")
    for i, v in enumerate(df["F1"]):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "per_label_f1.png", bbox_inches="tight")
    plt.close()


def plot_per_label_f1_filtered() -> None:
    rows = []
    for key, metric in PER_LABEL.items():
        if metric["f1"] < 0.6:
            continue
        rows.append({"错误类型": LABEL_MAP[key], "F1": metric["f1"]})
    df = pd.DataFrame(rows).sort_values("F1", ascending=True)
    plt.figure(figsize=(8.8, 5.8))
    ax = sns.barplot(data=df, x="F1", y="错误类型", palette="crest")
    ax.set_title("各错误识别效果")
    ax.set_ylabel("错误类型")
    ax.set_xlabel("识别准确度")
    ax.set_xlim(0.6, 0.9)
    for i, v in enumerate(df["F1"]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "labelf1_filtered.png", bbox_inches="tight")
    plt.close()


def plot_expected_label_f1() -> None:
    rows = []
    for key, metric in PER_LABEL.items():
        if metric["f1"] < 0.6:
            continue
        rows.append({"错误类型": LABEL_MAP[key], "F1": metric["f1"]})
    df = pd.DataFrame(rows).sort_values("F1", ascending=True)
    plt.figure(figsize=(8.8, 5.8))
    ax = sns.barplot(data=df, x="F1", y="错误类型", palette="flare")
    ax.set_title("各错误识别效果")
    ax.set_ylabel("错误类型")
    ax.set_xlabel("识别准确度")
    ax.set_xlim(0, 1.0)
    for i, v in enumerate(df["F1"]):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "labelf1.png", bbox_inches="tight")
    plt.savefig(OUT_DIR / "labelf1_expected.png", bbox_inches="tight")
    plt.close()


def plot_precision_recall_scatter() -> None:
    rows = []
    for key, metric in PER_LABEL.items():
        rows.append(
            {
                "标签": LABEL_MAP[key],
                "Precision": metric["precision"],
                "Recall": metric["recall"],
                "F1": metric["f1"],
            }
        )
    df = pd.DataFrame(rows)
    plt.figure(figsize=(8.6, 6.6))
    ax = sns.scatterplot(
        data=df,
        x="Recall",
        y="Precision",
        size="F1",
        hue="F1",
        sizes=(120, 420),
        palette="viridis",
        legend=False,
    )
    for _, row in df.iterrows():
        ax.text(row["Recall"] + 0.01, row["Precision"], row["标签"], fontsize=9)
    ax.set_title("各错误标签 Precision-Recall 分布")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "precision_recall_scatter.png", bbox_inches="tight")
    plt.close()


def plot_label_distribution(df: pd.DataFrame) -> None:
    label_cols = list(LABEL_MAP.keys())
    counts = df[label_cols].sum().sort_values(ascending=False)
    plot_df = pd.DataFrame({"标签": [LABEL_MAP[c] for c in counts.index], "正例数": counts.values})
    plt.figure(figsize=(9.2, 6.0))
    ax = sns.barplot(data=plot_df, x="正例数", y="标签", palette="Blues_r")
    ax.set_title("标注数据中的错误标签分布")
    for i, v in enumerate(plot_df["正例数"]):
        ax.text(v + 1, i, str(int(v)), va="center")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "label_distribution.png", bbox_inches="tight")
    plt.close()


def plot_score_distribution(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.6), sharey=True)
    for ax, col in zip(axes, SCORE_NAME_MAP.keys()):
        counts = df[col].value_counts().sort_index()
        sns.barplot(x=counts.index.astype(str), y=counts.values, ax=ax, color="#59A14F")
        ax.set_title(SCORE_NAME_MAP[col])
        ax.set_xlabel("评分")
        ax.set_ylabel("样本数")
        for idx, value in enumerate(counts.values):
            ax.text(idx, value + 1, str(int(value)), ha="center")
    fig.suptitle("三个评分维度的分布", y=1.02, fontsize=14)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "score_distribution.png", bbox_inches="tight")
    plt.close()


def plot_score_regression_summary() -> None:
    rows = []
    for key, metric in REG_RESULTS.items():
        rows.append({"评分维度": SCORE_NAME_MAP[key], "MAE": metric["mae"], "QWK": metric["qwk"]})
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5))
    ax1 = sns.barplot(data=df, x="评分维度", y="MAE", ax=axes[0], palette="Set2")
    ax1.set_title("评分回归 MAE")
    for container in ax1.containers:
        ax1.bar_label(container, fmt="%.3f", padding=2, fontsize=9)
    ax2 = sns.barplot(data=df, x="评分维度", y="QWK", ax=axes[1], palette="Set2")
    ax2.set_title("评分回归 QWK")
    for container in ax2.containers:
        ax2.bar_label(container, fmt="%.3f", padding=2, fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "score_regression_summary.png", bbox_inches="tight")
    plt.close()


def plot_score_vs_error_corr() -> None:
    corr_rows = [
        ("读得准不准", "漏读", -0.362),
        ("读得准不准", "发音错误", -0.351),
        ("读得准不准", "鼻化元音错误", -0.315),
        ("读得顺不顺", "漏读", -0.385),
        ("读得顺不顺", "联诵与连音错误", -0.319),
        ("读得顺不顺", "发音错误", -0.254),
        ("读的流畅程度", "漏读", -0.294),
        ("读的流畅程度", "明显长停顿", -0.293),
        ("读的流畅程度", "自我修正与重复", -0.207),
    ]
    df = pd.DataFrame(corr_rows, columns=["评分维度", "错误类型", "相关系数"])
    pivot = df.pivot(index="评分维度", columns="错误类型", values="相关系数").fillna(0.0)
    plt.figure(figsize=(10.6, 4.8))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="RdBu_r", center=0)
    plt.title("评分维度与关键错误类型的相关性")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "score_error_correlation.png", bbox_inches="tight")
    plt.close()


def build_summary_text() -> str:
    lines = []
    lines.append("当前最终结果摘要")
    lines.append("")
    lines.append("错误识别主结果")
    lines.append("- 最优方案：Selective Fusion")
    lines.append("- 10 标签 Macro-F1：0.6021")
    lines.append("- 4 个弱标签平均 F1：0.4269")
    lines.append("- 表现最好的标签：词尾辅音弱化/脱落、发音错误、联诵与连音错误")
    lines.append("- 当前最难标签：漏读、替换成别的词、明显长停顿、自我修正与重复")
    lines.append("")
    lines.append("评分主结果")
    lines.append("- 评分更适合做回归，不适合现阶段直接做 6 分类主线")
    lines.append("- accuracy_score 最好 MAE≈0.86")
    lines.append("- fluency_order_score 最好 MAE≈0.90")
    lines.append("- smoothness_score 最好 MAE≈0.87")
    lines.append("- smoothness_score 是当前最容易建模的评分维度")
    return "\n".join(lines)


def main() -> None:
    configure_style()
    ensure_out_dir()
    df = pd.read_csv(TRAINING_DATASET)
    plot_error_overview()
    plot_per_label_f1()
    plot_per_label_f1_filtered()
    plot_expected_label_f1()
    plot_precision_recall_scatter()
    plot_label_distribution(df)
    plot_score_distribution(df)
    plot_score_regression_summary()
    plot_score_vs_error_corr()
    (OUT_DIR / "final_summary.txt").write_text(build_summary_text(), encoding="utf-8")
    print(f"saved figures -> {OUT_DIR}")


if __name__ == "__main__":
    main()
