from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "visualization_en" / "processed_origin_examples" / "classifier_comparison"
FIG_DIR = OUT_DIR / "figures"
REPORT_DIR = ROOT / "results" / "reports"

EXPORT_DPI = 1200

LABELS = [
    "nasal_vowel_error",
    "r_error",
    "devoicing_of_voiced_consonants",
    "mispronunciation",
    "liaison_enchainement_error",
    "final_consonant_omission",
    "omission",
    "substitution",
    "long_pause",
    "repetition",
]

LABEL_DISPLAY = {
    "nasal_vowel_error": "Nasal vowel error",
    "r_error": "R pronunciation error",
    "devoicing_of_voiced_consonants": "Voiced consonant devoicing",
    "mispronunciation": "General mispronunciation",
    "liaison_enchainement_error": "Liaison/enchainement error",
    "final_consonant_omission": "Final consonant omission",
    "omission": "Omission",
    "substitution": "Substitution",
    "long_pause": "Long pause",
    "repetition": "Repetition/self-correction",
}

WEAK_LABELS = {"omission", "substitution", "long_pause", "repetition"}

REPORTS = {
    "traditional_baseline": REPORT_DIR / "baseline_model_report.txt",
    "wav2vec_baseline": REPORT_DIR / "wav2vec_baseline_report.txt",
    "weak_label_experiment": REPORT_DIR / "weak_label_experiment_report.txt",
    "selective_fusion": REPORT_DIR / "selective_fusion_report.txt",
}


def configure_plot() -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 12,
            "axes.titlesize": 16,
            "axes.labelsize": 13,
            "xtick.labelsize": 10,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "figure.dpi": 160,
            "savefig.dpi": EXPORT_DPI,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
        }
    )


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_report(report_name: str, path: Path) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    run_rows: list[dict[str, object]] = []
    label_rows: list[dict[str, object]] = []
    current: dict[str, object] | None = None
    block_pattern = re.compile(
        r"^\[(?P<method>[^\]]+)\]\s+macro_f1=(?P<macro>[0-9.]+)\s+micro_f1=(?P<micro>[0-9.]+)"
        r"(?:\s+weak_avg_f1=(?P<weak>[0-9.]+))?"
    )
    label_pattern = re.compile(
        r"^\s+(?P<label>[a-z_]+): precision=(?P<precision>[0-9.]+) "
        r"recall=(?P<recall>[0-9.]+) f1=(?P<f1>[0-9.]+)"
    )

    for line in text.splitlines():
        block = block_pattern.match(line)
        if block:
            method = block.group("method")
            row = classify_method(report_name, method)
            row.update(
                {
                    "report_source": report_name,
                    "method": method,
                    "macro_f1": float(block.group("macro")),
                    "micro_f1": float(block.group("micro")),
                    "weak_avg_f1": float(block.group("weak")) if block.group("weak") else "",
                }
            )
            run_rows.append(row)
            current = row
            continue

        label_match = label_pattern.match(line)
        if label_match and current:
            label = label_match.group("label")
            if label not in LABEL_DISPLAY:
                continue
            label_rows.append(
                {
                    "report_source": current["report_source"],
                    "method": current["method"],
                    "feature_set": current["feature_set"],
                    "classifier": current["classifier"],
                    "classifier_family": current["classifier_family"],
                    "setting": current["setting"],
                    "label": label,
                    "label_display": LABEL_DISPLAY[label],
                    "label_group": "weak" if label in WEAK_LABELS else "pronunciation",
                    "precision": float(label_match.group("precision")),
                    "recall": float(label_match.group("recall")),
                    "f1": float(label_match.group("f1")),
                }
            )
    return run_rows, label_rows


def classify_method(report_name: str, method: str) -> dict[str, str]:
    if report_name == "traditional_baseline":
        mapping = {
            "logreg": ("Traditional scalar features", "Logistic Regression", "Logistic Regression"),
            "rf": ("Traditional scalar features", "Random Forest", "Random Forest"),
            "extratrees": ("Traditional scalar features", "ExtraTrees", "ExtraTrees"),
        }
        feature_set, classifier, family = mapping.get(method, ("Traditional scalar features", method, method))
        return {
            "feature_set": feature_set,
            "classifier": classifier,
            "classifier_family": family,
            "setting": "default",
            "is_hybrid_strategy": "no",
        }

    if report_name == "wav2vec_baseline":
        feature_set = method.replace("_default", "").replace("_tuned", "")
        setting = "tuned_threshold" if method.endswith("_tuned") else "default_threshold"
        return {
            "feature_set": feature_set,
            "classifier": "Logistic Regression",
            "classifier_family": "Logistic Regression",
            "setting": setting,
            "is_hybrid_strategy": "no",
        }

    if report_name == "weak_label_experiment":
        setting = "tuned_threshold" if method.endswith("_tuned") else "default_threshold"
        classifier = "Unknown"
        if "_logreg_" in method:
            classifier = "Logistic Regression"
        elif "_linearsvc_" in method:
            classifier = "LinearSVC"
        elif "_rf_" in method:
            classifier = "Random Forest"
        elif "_extratrees_" in method:
            classifier = "ExtraTrees"
        feature_set = method
        for token in ["_logreg_", "_linearsvc_", "_rf_", "_extratrees_"]:
            if token in method:
                feature_set = method.split(token)[0]
                break
        if "oversample" in method:
            setting += " + oversampling"
        return {
            "feature_set": feature_set,
            "classifier": classifier,
            "classifier_family": classifier,
            "setting": setting,
            "is_hybrid_strategy": "no",
        }

    if report_name == "selective_fusion":
        if method.startswith("selective_fusion"):
            classifier = "Hybrid: Random Forest + Logistic Regression"
            family = "Hybrid Selective Fusion"
            feature_set = "label-specific selective fusion"
            is_hybrid = "yes"
        else:
            classifier = "Logistic Regression"
            family = "Logistic Regression"
            feature_set = method.replace("_default", "").replace("_tuned", "")
            is_hybrid = "no"
        setting = "tuned_threshold" if method.endswith("_tuned") else "default_threshold"
        return {
            "feature_set": feature_set,
            "classifier": classifier,
            "classifier_family": family,
            "setting": setting,
            "is_hybrid_strategy": is_hybrid,
        }

    return {
        "feature_set": "",
        "classifier": method,
        "classifier_family": method,
        "setting": "",
        "is_hybrid_strategy": "no",
    }


def collect_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    all_runs: list[dict[str, object]] = []
    all_labels: list[dict[str, object]] = []
    for report_name, path in REPORTS.items():
        if not path.exists():
            continue
        run_rows, label_rows = parse_report(report_name, path)
        all_runs.extend(run_rows)
        all_labels.extend(label_rows)
    return pd.DataFrame(all_runs), pd.DataFrame(all_labels)


def build_inventory() -> list[dict[str, object]]:
    return [
        {
            "classifier": "Logistic Regression",
            "implemented_in_code": "yes",
            "used_for_error_classification": "yes",
            "used_for_score_classification": "yes",
            "script_evidence": "train_error_baselines.py; train_wav2vec_baseline.py; train_selective_fusion.py; train_score_baselines.py",
            "note": "Main linear baseline and strongest single-classifier wav2vec baseline.",
        },
        {
            "classifier": "Random Forest",
            "implemented_in_code": "yes",
            "used_for_error_classification": "yes",
            "used_for_score_classification": "yes",
            "script_evidence": "train_error_baselines.py; train_selective_fusion.py; train_score_baselines.py",
            "note": "Tree ensemble baseline; used for pronunciation labels in Selective Fusion.",
        },
        {
            "classifier": "ExtraTrees",
            "implemented_in_code": "yes",
            "used_for_error_classification": "yes",
            "used_for_score_classification": "no",
            "script_evidence": "train_error_baselines.py; train_score_baselines.py uses ExtraTreesRegressor for regression",
            "note": "Tree ensemble with randomized splits; available in weak-label experiments.",
        },
        {
            "classifier": "LinearSVC",
            "implemented_in_code": "yes",
            "used_for_error_classification": "yes",
            "used_for_score_classification": "no",
            "script_evidence": "weak_label_experiment_report.txt; weak-label experiment outputs",
            "note": "Linear support vector classifier appears in weak-label comparison results.",
        },
        {
            "classifier": "XGBoost",
            "implemented_in_code": "no",
            "used_for_error_classification": "no",
            "used_for_score_classification": "no",
            "script_evidence": "No xgboost import or report output found",
            "note": "Can be added as a future experiment, but no current result should be plotted as if it had been run.",
        },
        {
            "classifier": "LightGBM / CatBoost",
            "implemented_in_code": "no",
            "used_for_error_classification": "no",
            "used_for_score_classification": "no",
            "script_evidence": "No lightgbm/catboost import or report output found",
            "note": "Not included in the current codebase or experimental reports.",
        },
    ]


def best_by_algorithm(runs: pd.DataFrame) -> pd.DataFrame:
    ranked = runs.copy()
    ranked["weak_avg_f1_num"] = pd.to_numeric(ranked["weak_avg_f1"], errors="coerce")
    ranked = ranked.sort_values(["classifier_family", "macro_f1", "micro_f1"], ascending=[True, False, False])
    rows = []
    for family, group in ranked.groupby("classifier_family"):
        best = group.iloc[0].copy()
        best["selection_basis"] = "highest macro_f1 within classifier_family"
        rows.append(best)
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False)


def select_best_models(runs: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    overall = runs.sort_values(["macro_f1", "micro_f1"], ascending=False).iloc[0]
    single = runs[runs["is_hybrid_strategy"] == "no"].sort_values(["macro_f1", "micro_f1"], ascending=False).iloc[0]
    return overall, single


def save_outputs(runs: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    runs = runs.copy()
    for idx, row in runs.iterrows():
        if row["weak_avg_f1"] != "":
            continue
        subset = labels[
            (labels["report_source"] == row["report_source"])
            & (labels["method"] == row["method"])
            & (labels["label"].isin(WEAK_LABELS))
        ]
        if not subset.empty:
            runs.at[idx, "weak_avg_f1"] = round(float(subset["f1"].mean()), 4)

    inventory = build_inventory()
    write_csv(
        OUT_DIR / "classifier_code_inventory.csv",
        inventory,
        ["classifier", "implemented_in_code", "used_for_error_classification", "used_for_score_classification", "script_evidence", "note"],
    )

    run_cols = [
        "report_source",
        "method",
        "feature_set",
        "classifier",
        "classifier_family",
        "setting",
        "is_hybrid_strategy",
        "macro_f1",
        "micro_f1",
        "weak_avg_f1",
    ]
    runs[run_cols].sort_values("macro_f1", ascending=False).to_csv(
        OUT_DIR / "classifier_comparison_all_runs.csv", index=False, encoding="utf-8-sig"
    )
    labels.to_csv(OUT_DIR / "classifier_comparison_per_label_metrics.csv", index=False, encoding="utf-8-sig")

    best_alg = best_by_algorithm(runs)
    best_alg[run_cols + ["selection_basis"]].to_csv(
        OUT_DIR / "classifier_comparison_best_by_algorithm.csv", index=False, encoding="utf-8-sig"
    )

    best_overall, best_single = select_best_models(runs)
    summary_rows = [
        {
            "selection": "best_overall_strategy",
            "report_source": best_overall["report_source"],
            "method": best_overall["method"],
            "classifier": best_overall["classifier"],
            "feature_set": best_overall["feature_set"],
            "macro_f1": best_overall["macro_f1"],
            "micro_f1": best_overall["micro_f1"],
            "weak_avg_f1": best_overall["weak_avg_f1"],
            "note": "Best result among all current experiments; this is a hybrid strategy rather than a single classifier.",
        },
        {
            "selection": "best_single_classifier",
            "report_source": best_single["report_source"],
            "method": best_single["method"],
            "classifier": best_single["classifier"],
            "feature_set": best_single["feature_set"],
            "macro_f1": best_single["macro_f1"],
            "micro_f1": best_single["micro_f1"],
            "weak_avg_f1": best_single["weak_avg_f1"],
            "note": "Best result among non-hybrid classifier runs.",
        },
    ]
    write_csv(
        OUT_DIR / "best_model_selection_summary.csv",
        summary_rows,
        ["selection", "report_source", "method", "classifier", "feature_set", "macro_f1", "micro_f1", "weak_avg_f1", "note"],
    )

    for selection_name, model_row in [("best_overall_strategy", best_overall), ("best_single_classifier", best_single)]:
        subset = labels[(labels["report_source"] == model_row["report_source"]) & (labels["method"] == model_row["method"])].copy()
        subset.to_csv(OUT_DIR / f"{selection_name}_per_label_metrics.csv", index=False, encoding="utf-8-sig")
    return best_overall, best_single


def short(values: list[str], limit: int = 24) -> list[str]:
    return [v if len(v) <= limit else v[: limit - 3] + "..." for v in values]


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=EXPORT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_best_by_algorithm() -> None:
    df = pd.read_csv(OUT_DIR / "classifier_comparison_best_by_algorithm.csv")
    df = df.sort_values("macro_f1", ascending=False)
    x = np.arange(len(df))
    width = 0.28
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    ax.bar(x - width, df["macro_f1"], width=width, color="#2f6f9f", label="Macro-F1")
    ax.bar(x, df["micro_f1"], width=width, color="#c77c2d", label="Micro-F1")
    weak = pd.to_numeric(df["weak_avg_f1"], errors="coerce")
    ax.bar(x + width, weak.fillna(0), width=width, color="#5e8c61", label="Weak-label F1")
    ax.set_xticks(x)
    ax.set_xticklabels(short(df["classifier_family"].tolist(), 22), rotation=30, ha="right")
    ax.set_ylim(0, 0.75)
    ax.set_ylabel("F1 Score")
    ax.set_title("Best Performance by Classifier Family")
    ax.legend(frameon=False, ncol=3)
    save_fig(fig, "classifier_family_best_performance.png")


def plot_top_runs() -> None:
    df = pd.read_csv(OUT_DIR / "classifier_comparison_all_runs.csv").sort_values("macro_f1", ascending=False).head(14)
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(11.0, 5.4))
    ax.bar(x, df["macro_f1"], color="#3b6ea8")
    ax.set_xticks(x)
    ax.set_xticklabels(short(df["method"].tolist(), 18), rotation=42, ha="right")
    ax.set_ylim(0, 0.7)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Top Classification Runs by Macro-F1")
    save_fig(fig, "top_classification_runs_macro_f1.png")


def plot_best_per_label(filename: str, title: str, output: str) -> None:
    df = pd.read_csv(OUT_DIR / filename)
    x = np.arange(len(df))
    width = 0.26
    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    ax.bar(x - width, df["precision"], width=width, color="#2f6f9f", label="Precision")
    ax.bar(x, df["recall"], width=width, color="#c77c2d", label="Recall")
    ax.bar(x + width, df["f1"], width=width, color="#5e8c61", label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(short(df["label_display"].tolist(), 16), rotation=40, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Metric Value")
    ax.set_title(title)
    ax.legend(frameon=False, ncol=3)
    save_fig(fig, output)


def plot_outputs() -> None:
    configure_plot()
    plot_best_by_algorithm()
    plot_top_runs()
    plot_best_per_label(
        "best_overall_strategy_per_label_metrics.csv",
        "Best Overall Strategy: Per-label Metrics",
        "best_overall_strategy_per_label_metrics.png",
    )
    plot_best_per_label(
        "best_single_classifier_per_label_metrics.csv",
        "Best Single Classifier: Per-label Metrics",
        "best_single_classifier_per_label_metrics.png",
    )


def write_readme(best_overall: pd.Series, best_single: pd.Series) -> None:
    text = f"""# 分类器性能对比与最佳模型后续分析

本文件夹基于当前代码和已有实验报告整理分类器对比结果。当前代码中已经实现并有结果的分类器包括 Logistic Regression、Random Forest、ExtraTrees 和 LinearSVC；未发现 XGBoost、LightGBM 或 CatBoost 的实现与实验结果，因此本次不将它们作为已有结果绘图。

## 主要结论

- 最佳总体方案：`{best_overall['method']}`，Macro-F1 = `{best_overall['macro_f1']:.4f}`，Micro-F1 = `{best_overall['micro_f1']:.4f}`，弱标签平均 F1 = `{best_overall['weak_avg_f1']}`。
- 最佳单一分类器结果：`{best_single['method']}`，分类器为 `{best_single['classifier']}`，Macro-F1 = `{best_single['macro_f1']:.4f}`，Micro-F1 = `{best_single['micro_f1']:.4f}`。
- `Selective Fusion` 是混合策略：发音类标签主要使用 Random Forest，内容类和流畅类标签主要使用 Logistic Regression，并按标签调阈值。

## 文件说明

- `classifier_code_inventory.csv`：代码中分类器是否存在、是否用于当前任务的清单。
- `classifier_comparison_all_runs.csv`：所有已解析实验运行的性能结果。
- `classifier_comparison_best_by_algorithm.csv`：按分类器家族选出的最佳结果。
- `classifier_comparison_per_label_metrics.csv`：所有模型逐标签 Precision、Recall、F1。
- `best_model_selection_summary.csv`：最佳总体方案与最佳单一分类器的摘要。
- `best_overall_strategy_per_label_metrics.csv`：最佳总体方案的逐标签后续分析数据。
- `best_single_classifier_per_label_metrics.csv`：最佳单一分类器的逐标签后续分析数据。
- `figures/`：高 DPI、Times New Roman 字体的参考图。

## 论文写法建议

可以先用 `classifier_comparison_best_by_algorithm.csv` 展示不同分类器家族的整体对比，再说明当前最优结果来自 `Selective Fusion` 混合策略。后续逐标签分析建议基于 `best_overall_strategy_per_label_metrics.csv` 展开，同时用最佳单一分类器结果作为对照。
"""
    (OUT_DIR / "README_CN.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    runs, labels = collect_results()
    best_overall, best_single = save_outputs(runs, labels)
    plot_outputs()
    write_readme(best_overall, best_single)
    print(f"classifier comparison outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
