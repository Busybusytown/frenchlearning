from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
VIS_DIR = ROOT / "visualization_en"
ORIGIN_DIR = VIS_DIR / "origin_data"
FIG_DIR = VIS_DIR / "python_figures"
EXAMPLE_DIR = VIS_DIR / "origin_plot_examples"

DATASET_PATH = ROOT / "training_dataset.csv"
WEAK_CANDIDATE_PATH = ROOT / "weak_label_candidate_pool.csv"
WEAK_PRED_PATHS = [
    ROOT / "results" / "weak_label_predictions.csv",
    ROOT / "weak_label_predictions.csv",
]
SCORE_PRED_PATHS = [
    ROOT / "results" / "score_regression_optimized_predictions.csv",
    ROOT / "score_regression_optimized_predictions.csv",
    ROOT / "results" / "score_predictions.csv",
    ROOT / "score_predictions.csv",
]
REPORT_SOURCES = {
    "traditional_baseline": ROOT / "results" / "reports" / "baseline_model_report.txt",
    "wav2vec_baseline": ROOT / "results" / "reports" / "wav2vec_baseline_report.txt",
    "weak_label_experiment": ROOT / "results" / "reports" / "weak_label_experiment_report.txt",
    "selective_fusion": ROOT / "results" / "reports" / "selective_fusion_report.txt",
}
SELECTIVE_REPORT_CANDIDATES = [
    ROOT / "results" / "reports" / "selective_fusion_report.txt",
    ROOT / "selective_fusion_report.txt",
]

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

SCORES = ["accuracy_score", "fluency_order_score", "smoothness_score"]
WEAK_LABELS = ["omission", "substitution", "long_pause", "repetition"]
FIGURE_SCALE = 4
EXPORT_DPI = 1200
SCORE_DISPLAY = {
    "accuracy_score": "Accuracy",
    "fluency_order_score": "Fluency/order",
    "smoothness_score": "Smoothness",
}
LABEL_SHORT_DISPLAY = {
    "nasal_vowel_error": "Nasal vowel",
    "r_error": "R error",
    "devoicing_of_voiced_consonants": "Devoicing",
    "mispronunciation": "Mispron.",
    "liaison_enchainement_error": "Liaison/ench.",
    "final_consonant_omission": "Final cons.",
    "omission": "Omission",
    "substitution": "Substitution",
    "long_pause": "Long pause",
    "repetition": "Repetition",
}


def ensure_dirs() -> None:
    ORIGIN_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    EXAMPLE_DIR.mkdir(parents=True, exist_ok=True)


def read_training_data() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Missing dataset: {DATASET_PATH}")
    return pd.read_csv(DATASET_PATH)


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def safe_float(value: object) -> float:
    if value is None or value == "":
        return ""


def configure_matplotlib() -> None:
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


def save_example(fig: plt.Figure, filename: str) -> None:
    fig.tight_layout()
    fig.savefig(EXAMPLE_DIR / filename, dpi=EXPORT_DPI, bbox_inches="tight")
    plt.close(fig)


def short_labels(values: list[str], max_len: int = 22) -> list[str]:
    return [value if len(value) <= max_len else value[: max_len - 3] + "..." for value in values]
    try:
        return float(value)
    except Exception:
        return ""


def export_label_distribution(df: pd.DataFrame) -> None:
    total = len(df)
    rows = []
    for label in LABELS:
        positives = int(df[label].sum())
        rows.append(
            {
                "label": label,
                "label_display": LABEL_DISPLAY[label],
                "positive_count": positives,
                "negative_count": total - positives,
                "positive_rate": round(positives / total, 4),
            }
        )
    write_csv(
        ORIGIN_DIR / "origin_label_distribution_bar.csv",
        rows,
        ["label", "label_display", "positive_count", "negative_count", "positive_rate"],
    )


def export_score_distribution(df: pd.DataFrame) -> None:
    rows = []
    for score in SCORES:
        counts = df[score].value_counts().sort_index()
        for value in range(0, 6):
            count = int(counts.get(value, 0))
            rows.append(
                {
                    "score_dimension": score,
                    "score_value": value,
                    "sample_count": count,
                    "sample_rate": round(count / len(df), 4),
                }
            )
    write_csv(
        ORIGIN_DIR / "origin_score_distribution_grouped_bar.csv",
        rows,
        ["score_dimension", "score_value", "sample_count", "sample_rate"],
    )

    summary_rows = []
    for score in SCORES:
        series = df[score]
        summary_rows.append(
            {
                "score_dimension": score,
                "mean": round(float(series.mean()), 4),
                "std": round(float(series.std()), 4),
                "min": int(series.min()),
                "median": round(float(series.median()), 4),
                "max": int(series.max()),
            }
        )
    write_csv(
        ORIGIN_DIR / "origin_score_summary_column_bar.csv",
        summary_rows,
        ["score_dimension", "mean", "std", "min", "median", "max"],
    )


def read_selective_fusion_report() -> str:
    for path in SELECTIVE_REPORT_CANDIDATES:
        if path.exists():
            return path.read_text(encoding="utf-8", errors="ignore")
    return ""


def parse_selective_fusion_metrics(report_text: str) -> list[dict[str, object]]:
    in_block = False
    rows = []
    pattern = re.compile(
        r"^\s+(?P<label>[a-z_]+): precision=(?P<precision>[0-9.]+) "
        r"recall=(?P<recall>[0-9.]+) f1=(?P<f1>[0-9.]+)"
    )
    for line in report_text.splitlines():
        if line.startswith("[selective_fusion_tuned]"):
            in_block = True
            continue
        if in_block and line.startswith("["):
            break
        if not in_block:
            continue
        match = pattern.match(line)
        if not match:
            continue
        label = match.group("label")
        if label not in LABEL_DISPLAY:
            continue
        rows.append(
            {
                "label": label,
                "label_display": LABEL_DISPLAY[label],
                "precision": float(match.group("precision")),
                "recall": float(match.group("recall")),
                "f1": float(match.group("f1")),
            }
        )
    return rows


def export_model_metrics() -> None:
    rows = parse_selective_fusion_metrics(read_selective_fusion_report())
    if not rows:
        return
    write_csv(
        ORIGIN_DIR / "origin_selective_fusion_precision_recall_f1.csv",
        rows,
        ["label", "label_display", "precision", "recall", "f1"],
    )


def parse_metric_report(text: str, source_name: str) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    summary_rows: list[dict[str, object]] = []
    label_rows: list[dict[str, object]] = []
    current_method: str | None = None
    block_pattern = re.compile(
        r"^\[(?P<method>[^\]]+)\]\s+macro_f1=(?P<macro>[0-9.]+)\s+micro_f1=(?P<micro>[0-9.]+)"
        r"(?:\s+weak_avg_f1=(?P<weak>[0-9.]+))?"
    )
    label_pattern = re.compile(
        r"^\s+(?P<label>[a-z_]+): precision=(?P<precision>[0-9.]+) "
        r"recall=(?P<recall>[0-9.]+) f1=(?P<f1>[0-9.]+)"
    )

    for line in text.splitlines():
        block_match = block_pattern.match(line)
        if block_match:
            current_method = block_match.group("method")
            summary_rows.append(
                {
                    "report_source": source_name,
                    "method": current_method,
                    "macro_f1": float(block_match.group("macro")),
                    "micro_f1": float(block_match.group("micro")),
                    "weak_avg_f1": safe_float(block_match.group("weak")),
                }
            )
            continue

        label_match = label_pattern.match(line)
        if label_match and current_method:
            label = label_match.group("label")
            if label not in LABEL_DISPLAY:
                continue
            label_rows.append(
                {
                    "report_source": source_name,
                    "method": current_method,
                    "label": label,
                    "label_display": LABEL_DISPLAY[label],
                    "label_group": "weak" if label in WEAK_LABELS else "pronunciation",
                    "precision": float(label_match.group("precision")),
                    "recall": float(label_match.group("recall")),
                    "f1": float(label_match.group("f1")),
                }
            )
    return summary_rows, label_rows


def export_all_model_report_metrics() -> None:
    all_summary: list[dict[str, object]] = []
    all_labels: list[dict[str, object]] = []
    for source_name, path in REPORT_SOURCES.items():
        if not path.exists():
            continue
        summary_rows, label_rows = parse_metric_report(path.read_text(encoding="utf-8", errors="ignore"), source_name)
        all_summary.extend(summary_rows)
        all_labels.extend(label_rows)

    if not all_summary:
        return

    write_csv(
        ORIGIN_DIR / "origin_model_overview_all_methods.csv",
        all_summary,
        ["report_source", "method", "macro_f1", "micro_f1", "weak_avg_f1"],
    )
    write_csv(
        ORIGIN_DIR / "origin_model_per_label_metrics_long.csv",
        all_labels,
        ["report_source", "method", "label", "label_display", "label_group", "precision", "recall", "f1"],
    )

    weak_rows = []
    for row in all_summary:
        weak_value = row.get("weak_avg_f1")
        if isinstance(weak_value, float) and not math.isnan(weak_value):
            weak_rows.append(row)
    write_csv(
        ORIGIN_DIR / "origin_model_weak_label_overview.csv",
        weak_rows,
        ["report_source", "method", "macro_f1", "micro_f1", "weak_avg_f1"],
    )

    pivot_rows = []
    if all_labels:
        label_df = pd.DataFrame(all_labels)
        pivot = label_df.pivot_table(index="method", columns="label", values="f1", aggfunc="max")
        for method, row in pivot.fillna(0.0).iterrows():
            out_row = {"method": method}
            for label in LABELS:
                out_row[label] = round(float(row.get(label, 0.0)), 4)
            pivot_rows.append(out_row)
    write_csv(
        ORIGIN_DIR / "python_source_model_label_f1_matrix.csv",
        pivot_rows,
        ["method"] + LABELS,
    )


def export_score_vs_error_data(df: pd.DataFrame) -> None:
    rows = []
    df = df.copy()
    df["error_label_count"] = df[LABELS].sum(axis=1)
    for _, row in df.iterrows():
        rows.append(
            {
                "speaker_id": row["speaker_id"],
                "text_id": row["text_id"],
                "error_label_count": int(row["error_label_count"]),
                "accuracy_score": int(row["accuracy_score"]),
                "fluency_order_score": int(row["fluency_order_score"]),
                "smoothness_score": int(row["smoothness_score"]),
            }
        )
    write_csv(
        ORIGIN_DIR / "origin_score_vs_error_scatter.csv",
        rows,
        [
            "speaker_id",
            "text_id",
            "error_label_count",
            "accuracy_score",
            "fluency_order_score",
            "smoothness_score",
        ],
    )


def export_prediction_analysis() -> None:
    weak_path = first_existing(WEAK_PRED_PATHS)
    if weak_path:
        pred_df = pd.read_csv(weak_path)
        rows = []
        for (feature_type, classifier, setting), group in pred_df.groupby(["feature_type", "classifier", "setting"]):
            for label in LABELS:
                y_true = group[f"true_{label}"].astype(int)
                y_pred = group[f"pred_{label}"].astype(int)
                tp = int(((y_true == 1) & (y_pred == 1)).sum())
                fp = int(((y_true == 0) & (y_pred == 1)).sum())
                fn = int(((y_true == 1) & (y_pred == 0)).sum())
                tn = int(((y_true == 0) & (y_pred == 0)).sum())
                precision = tp / (tp + fp) if (tp + fp) else 0.0
                recall = tp / (tp + fn) if (tp + fn) else 0.0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
                rows.append(
                    {
                        "feature_type": feature_type,
                        "classifier": classifier,
                        "setting": setting,
                        "method": f"{feature_type}_{classifier}_{setting}",
                        "label": label,
                        "label_display": LABEL_DISPLAY[label],
                        "label_group": "weak" if label in WEAK_LABELS else "pronunciation",
                        "tp": tp,
                        "fp": fp,
                        "fn": fn,
                        "tn": tn,
                        "precision": round(precision, 4),
                        "recall": round(recall, 4),
                        "f1": round(f1, 4),
                    }
                )
        write_csv(
            ORIGIN_DIR / "origin_prediction_label_confusion_metrics.csv",
            rows,
            [
                "feature_type",
                "classifier",
                "setting",
                "method",
                "label",
                "label_display",
                "label_group",
                "tp",
                "fp",
                "fn",
                "tn",
                "precision",
                "recall",
                "f1",
            ],
        )

    score_paths = [path for path in SCORE_PRED_PATHS if path.exists()]
    score_frames = []
    for path in score_paths:
        frame = pd.read_csv(path)
        frame["prediction_source"] = path.name
        if "setting" not in frame.columns:
            frame["setting"] = "optimized_regression"
        score_frames.append(frame)
    if score_frames:
        score_df = pd.concat(score_frames, ignore_index=True)
        score_df["error"] = score_df["y_pred"] - score_df["y_true"]
        score_df["abs_error"] = score_df["error"].abs()
        score_df["squared_error"] = score_df["error"] ** 2
        metric_rows = []
        for (source, task, setting, model), group in score_df.groupby(["prediction_source", "task", "setting", "model"]):
            mae = float(group["abs_error"].mean())
            rmse = math.sqrt(float(group["squared_error"].mean()))
            exact = float((group["y_pred_round"] == group["y_true"]).mean())
            within_one = float((group["y_pred_round"] - group["y_true"]).abs().le(1).mean())
            metric_rows.append(
                {
                    "prediction_source": source,
                    "task": task,
                    "setting": setting,
                    "model": model,
                    "mae": round(mae, 4),
                    "rmse": round(rmse, 4),
                    "bias": round(float(group["error"].mean()), 4),
                    "exact_round_accuracy": round(exact, 4),
                    "within_one_accuracy": round(within_one, 4),
                    "sample_count": len(group),
                }
            )
        write_csv(
            ORIGIN_DIR / "origin_score_prediction_model_metrics.csv",
            metric_rows,
            [
                "prediction_source",
                "task",
                "setting",
                "model",
                "mae",
                "rmse",
                "bias",
                "exact_round_accuracy",
                "within_one_accuracy",
                "sample_count",
            ],
        )

        scatter_rows = []
        for _, row in score_df.iterrows():
            scatter_rows.append(
                {
                    "prediction_source": row["prediction_source"],
                    "task": row["task"],
                    "setting": row["setting"],
                    "model": row["model"],
                    "speaker_id": row["speaker_id"],
                    "y_true": row["y_true"],
                    "y_pred": round(float(row["y_pred"]), 4),
                    "y_pred_round": row["y_pred_round"],
                    "error": round(float(row["error"]), 4),
                    "abs_error": round(float(row["abs_error"]), 4),
                }
            )
        write_csv(
            ORIGIN_DIR / "origin_score_prediction_scatter_and_residuals.csv",
            scatter_rows,
            [
                "prediction_source",
                "task",
                "setting",
                "model",
                "speaker_id",
                "y_true",
                "y_pred",
                "y_pred_round",
                "error",
                "abs_error",
            ],
        )


def export_raw_dataset_analysis(df: pd.DataFrame) -> None:
    enriched = df.copy()
    enriched["error_label_count"] = enriched[LABELS].sum(axis=1)

    speaker_rows = []
    for speaker_id, group in enriched.groupby("speaker_id"):
        speaker_rows.append(
            {
                "speaker_id": speaker_id,
                "sample_count": len(group),
                "mean_error_label_count": round(float(group["error_label_count"].mean()), 4),
                "mean_accuracy_score": round(float(group["accuracy_score"].mean()), 4),
                "mean_fluency_order_score": round(float(group["fluency_order_score"].mean()), 4),
                "mean_smoothness_score": round(float(group["smoothness_score"].mean()), 4),
            }
        )
    write_csv(
        ORIGIN_DIR / "origin_dataset_speaker_profile.csv",
        speaker_rows,
        [
            "speaker_id",
            "sample_count",
            "mean_error_label_count",
            "mean_accuracy_score",
            "mean_fluency_order_score",
            "mean_smoothness_score",
        ],
    )

    text_rows = []
    for text_id, group in enriched.groupby("text_id"):
        text_rows.append(
            {
                "text_id": text_id,
                "sample_count": len(group),
                "mean_error_label_count": round(float(group["error_label_count"].mean()), 4),
                "mean_word_overlap_ratio": round(float(group["word_overlap_ratio"].mean()), 4),
                "mean_wer_proxy": round(float(group["wer_proxy"].mean()), 4),
                "mean_duration_sec": round(float(group["duration_sec"].mean()), 4),
            }
        )
    write_csv(
        ORIGIN_DIR / "origin_dataset_text_profile.csv",
        text_rows,
        [
            "text_id",
            "sample_count",
            "mean_error_label_count",
            "mean_word_overlap_ratio",
            "mean_wer_proxy",
            "mean_duration_sec",
        ],
    )

    error_count_rows = []
    for count, group in enriched.groupby("error_label_count"):
        row = {"error_label_count": int(count), "sample_count": len(group)}
        for score in SCORES:
            row[f"mean_{score}"] = round(float(group[score].mean()), 4)
        error_count_rows.append(row)
    write_csv(
        ORIGIN_DIR / "origin_dataset_error_count_vs_score.csv",
        error_count_rows,
        ["error_label_count", "sample_count"] + [f"mean_{score}" for score in SCORES],
    )

    numeric_cols = [
        "ref_word_count",
        "hyp_word_count",
        "word_count_diff",
        "word_overlap_ratio",
        "wer_proxy",
        "cer_proxy",
        "words_per_sec_ref",
        "words_per_sec_hyp",
        "chars_per_sec_hyp",
        "duration_sec",
        "signal_rms",
        "zero_crossing_rate",
        "silence_ratio",
        "pause_count_proxy",
        "long_pause_ratio_proxy",
        "mfcc1_mean",
        "mfcc2_mean",
        "mfcc3_mean",
        "error_label_count",
    ]
    corr_rows = []
    corr_matrix_rows = []
    available_cols = [col for col in numeric_cols if col in enriched.columns]
    for feature in available_cols:
        matrix_row = {"feature": feature}
        for score in SCORES:
            corr = enriched[feature].corr(enriched[score])
            value = round(float(corr), 4) if not math.isnan(float(corr)) else 0.0
            corr_rows.append({"feature": feature, "score_dimension": score, "pearson_r": value})
            matrix_row[score] = value
        corr_matrix_rows.append(matrix_row)
    write_csv(
        ORIGIN_DIR / "origin_dataset_feature_score_correlation_long.csv",
        corr_rows,
        ["feature", "score_dimension", "pearson_r"],
    )
    write_csv(
        ORIGIN_DIR / "python_source_feature_score_correlation_matrix.csv",
        corr_matrix_rows,
        ["feature"] + SCORES,
    )


def export_weak_candidate_analysis() -> None:
    if not WEAK_CANDIDATE_PATH.exists():
        return
    df = pd.read_csv(WEAK_CANDIDATE_PATH)
    risk_cols = ["omission_risk", "substitution_risk", "repetition_risk", "long_pause_risk_proxy", "combined_risk"]

    summary_rows = []
    for risk in risk_cols:
        series = df[risk]
        summary_rows.append(
            {
                "risk_dimension": risk,
                "mean": round(float(series.mean()), 4),
                "std": round(float(series.std()), 4),
                "min": round(float(series.min()), 4),
                "p25": round(float(series.quantile(0.25)), 4),
                "median": round(float(series.median()), 4),
                "p75": round(float(series.quantile(0.75)), 4),
                "max": round(float(series.max()), 4),
            }
        )
    write_csv(
        ORIGIN_DIR / "origin_weak_candidate_risk_summary.csv",
        summary_rows,
        ["risk_dimension", "mean", "std", "min", "p25", "median", "p75", "max"],
    )

    top_rows = []
    top_df = df.sort_values("combined_risk", ascending=False).head(100)
    for rank, (_, row) in enumerate(top_df.iterrows(), start=1):
        top_rows.append(
            {
                "rank": rank,
                "audio_path": row["audio_path"],
                "speaker_id": row["speaker_id"],
                "text_id": row["text_id"],
                "omission_risk": round(float(row["omission_risk"]), 4),
                "substitution_risk": round(float(row["substitution_risk"]), 4),
                "repetition_risk": round(float(row["repetition_risk"]), 4),
                "long_pause_risk_proxy": round(float(row["long_pause_risk_proxy"]), 4),
                "combined_risk": round(float(row["combined_risk"]), 4),
            }
        )
    write_csv(
        ORIGIN_DIR / "origin_weak_candidate_top100_combined_risk.csv",
        top_rows,
        [
            "rank",
            "audio_path",
            "speaker_id",
            "text_id",
            "omission_risk",
            "substitution_risk",
            "repetition_risk",
            "long_pause_risk_proxy",
            "combined_risk",
        ],
    )

    bin_rows = []
    bins = [0, 0.5, 1.0, 1.5, 2.0, 10.0]
    labels = ["0-0.5", "0.5-1.0", "1.0-1.5", "1.5-2.0", "2.0+"]
    cut = pd.cut(df["combined_risk"], bins=bins, labels=labels, include_lowest=True, right=False)
    counts = cut.value_counts().reindex(labels, fill_value=0)
    for label, count in counts.items():
        bin_rows.append({"combined_risk_bin": label, "candidate_count": int(count)})
    write_csv(
        ORIGIN_DIR / "origin_weak_candidate_combined_risk_bins.csv",
        bin_rows,
        ["combined_risk_bin", "candidate_count"],
    )


def example_label_distribution() -> None:
    df = pd.read_csv(ORIGIN_DIR / "origin_label_distribution_bar.csv")
    df = df.sort_values("positive_count", ascending=False)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.bar(short_labels(df["label_display"].tolist()), df["positive_count"], color="#3b6ea8")
    ax.set_title("Distribution of Error Labels")
    ax.set_ylabel("Positive Samples")
    ax.set_xlabel("Error Label")
    ax.tick_params(axis="x", rotation=35)
    save_example(fig, "example_01_label_distribution_bar.png")


def example_score_distribution() -> None:
    df = pd.read_csv(ORIGIN_DIR / "origin_score_distribution_grouped_bar.csv")
    pivot = df.pivot(index="score_value", columns="score_dimension", values="sample_count").fillna(0)
    x = np.arange(len(pivot.index))
    width = 0.24
    colors = ["#2f6f9f", "#c77c2d", "#5e8c61"]
    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    for idx, col in enumerate(pivot.columns):
        ax.bar(x + (idx - 1) * width, pivot[col], width=width, label=col, color=colors[idx % len(colors)])
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index.astype(str))
    ax.set_title("Score Distribution by Dimension")
    ax.set_xlabel("Score Value")
    ax.set_ylabel("Sample Count")
    ax.legend(frameon=False)
    save_example(fig, "example_02_score_distribution_grouped_bar.png")


def example_score_summary() -> None:
    df = pd.read_csv(ORIGIN_DIR / "origin_score_summary_column_bar.csv")
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.bar(df["score_dimension"], df["mean"], yerr=df["std"], capsize=5, color="#6b8fb3", edgecolor="#2d4059")
    ax.set_title("Mean Score with Standard Deviation")
    ax.set_ylabel("Mean Score")
    ax.set_ylim(0, 5.2)
    ax.tick_params(axis="x", rotation=15)
    save_example(fig, "example_03_score_summary_errorbar.png")


def example_error_count_vs_score() -> None:
    df = pd.read_csv(ORIGIN_DIR / "origin_dataset_error_count_vs_score.csv").sort_values("error_label_count")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for col, color in zip([f"mean_{score}" for score in SCORES], ["#2f6f9f", "#c77c2d", "#5e8c61"]):
        ax.plot(df["error_label_count"], df[col], marker="o", linewidth=2, label=col.replace("mean_", ""), color=color)
    ax.set_title("Mean Human Scores by Number of Error Labels")
    ax.set_xlabel("Number of Positive Error Labels")
    ax.set_ylabel("Mean Score")
    ax.set_ylim(0, 5.2)
    ax.legend(frameon=False)
    save_example(fig, "example_04_error_count_vs_score_lines.png")


def example_score_vs_error_scatter() -> None:
    df = pd.read_csv(ORIGIN_DIR / "origin_score_vs_error_scatter.csv")
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.scatter(df["error_label_count"], df["accuracy_score"], alpha=0.72, s=34, color="#3b6ea8", edgecolors="white", linewidths=0.4)
    ax.set_title("Accuracy Score vs. Number of Error Labels")
    ax.set_xlabel("Number of Positive Error Labels")
    ax.set_ylabel("Accuracy Score")
    ax.set_ylim(-0.2, 5.2)
    save_example(fig, "example_05_score_vs_error_scatter.png")


def example_speaker_profile() -> None:
    df = pd.read_csv(ORIGIN_DIR / "origin_dataset_speaker_profile.csv")
    df = df.sort_values("mean_error_label_count", ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.bar(df["speaker_id"], df["mean_error_label_count"], color="#8a5a44")
    ax.set_title("Top Speakers by Mean Error Label Count")
    ax.set_xlabel("Speaker ID")
    ax.set_ylabel("Mean Error Label Count")
    ax.tick_params(axis="x", rotation=45)
    save_example(fig, "example_06_speaker_error_profile_bar.png")


def example_text_profile() -> None:
    df = pd.read_csv(ORIGIN_DIR / "origin_dataset_text_profile.csv").sort_values("text_id")
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    ax.plot(df["text_id"], df["mean_wer_proxy"], marker="o", linewidth=2, color="#8b3f5d", label="Mean WER Proxy")
    ax.plot(df["text_id"], df["mean_word_overlap_ratio"], marker="s", linewidth=2, color="#3d7f6f", label="Mean Word Overlap")
    ax.set_title("Text-level Alignment Difficulty")
    ax.set_xlabel("Text ID")
    ax.set_ylabel("Mean Value")
    ax.legend(frameon=False)
    ax.tick_params(axis="x", rotation=45)
    save_example(fig, "example_07_text_alignment_profile_lines.png")


def example_feature_score_correlation() -> None:
    df = pd.read_csv(ORIGIN_DIR / "origin_dataset_feature_score_correlation_long.csv")
    focus = df[df["score_dimension"] == "accuracy_score"].copy()
    focus["abs_r"] = focus["pearson_r"].abs()
    focus = focus.sort_values("abs_r", ascending=False).head(12).sort_values("pearson_r")
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    colors = ["#b65d4f" if value < 0 else "#3b6ea8" for value in focus["pearson_r"]]
    ax.barh(focus["feature"], focus["pearson_r"], color=colors)
    ax.axvline(0, color="#333333", linewidth=0.9)
    ax.set_title("Top Feature Correlations with Accuracy Score")
    ax.set_xlabel("Pearson Correlation")
    ax.set_ylabel("Feature")
    save_example(fig, "example_08_feature_score_correlation_bar.png")


def example_model_overview() -> None:
    df = pd.read_csv(ORIGIN_DIR / "origin_model_overview_all_methods.csv")
    df = df.sort_values("macro_f1", ascending=False).head(14)
    x = np.arange(len(df))
    width = 0.36
    fig, ax = plt.subplots(figsize=(11.0, 5.6))
    ax.bar(x - width / 2, df["macro_f1"], width=width, color="#2f6f9f", label="Macro-F1")
    ax.bar(x + width / 2, df["micro_f1"], width=width, color="#c77c2d", label="Micro-F1")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels(df["method"].tolist(), 18), rotation=45, ha="right")
    ax.set_title("Top Model Configurations by Overall F1")
    ax.set_ylabel("F1 Score")
    ax.set_ylim(0, 0.85)
    ax.legend(frameon=False)
    save_example(fig, "example_09_model_overview_grouped_bar.png")


def example_weak_model_overview() -> None:
    df = pd.read_csv(ORIGIN_DIR / "origin_model_weak_label_overview.csv")
    df = df.sort_values("weak_avg_f1", ascending=False).head(14)
    fig, ax = plt.subplots(figsize=(10.5, 5.3))
    ax.barh(short_labels(df["method"].tolist(), 36), df["weak_avg_f1"], color="#5e8c61")
    ax.invert_yaxis()
    ax.set_title("Weak-label Average F1 by Model")
    ax.set_xlabel("Weak-label Average F1")
    ax.set_ylabel("Model")
    ax.set_xlim(0, max(0.55, float(df["weak_avg_f1"].max()) + 0.05))
    save_example(fig, "example_10_weak_label_model_ranking.png")


def example_selective_fusion_per_label() -> None:
    df = pd.read_csv(ORIGIN_DIR / "origin_selective_fusion_precision_recall_f1.csv")
    x = np.arange(len(df))
    width = 0.25
    fig, ax = plt.subplots(figsize=(11.0, 5.4))
    for offset, col, color in [(-width, "precision", "#2f6f9f"), (0, "recall", "#c77c2d"), (width, "f1", "#5e8c61")]:
        ax.bar(x + offset, df[col], width=width, label=col.title(), color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels(df["label_display"].tolist(), 16), rotation=40, ha="right")
    ax.set_title("Selective Fusion: Precision, Recall, and F1")
    ax.set_ylabel("Metric Value")
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=False, ncol=3)
    save_example(fig, "example_11_selective_fusion_per_label_metrics.png")


def example_prediction_confusion_metrics() -> None:
    df = pd.read_csv(ORIGIN_DIR / "origin_prediction_label_confusion_metrics.csv")
    df = df[df["method"] == "embedding_only_logreg_tuned"].copy()
    if df.empty:
        df = pd.read_csv(ORIGIN_DIR / "origin_prediction_label_confusion_metrics.csv").head(10)
    df = df.sort_values("f1", ascending=False)
    x = np.arange(len(df))
    width = 0.28
    fig, ax = plt.subplots(figsize=(11.0, 5.4))
    ax.bar(x - width, df["precision"], width=width, color="#2f6f9f", label="Precision")
    ax.bar(x, df["recall"], width=width, color="#c77c2d", label="Recall")
    ax.bar(x + width, df["f1"], width=width, color="#5e8c61", label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels(df["label_display"].tolist(), 16), rotation=40, ha="right")
    ax.set_title("Prediction Metrics from Label-level Outputs")
    ax.set_ylabel("Metric Value")
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=False, ncol=3)
    save_example(fig, "example_12_prediction_label_metrics_grouped_bar.png")


def example_score_prediction_metrics() -> None:
    df = pd.read_csv(ORIGIN_DIR / "origin_score_prediction_model_metrics.csv")
    df = df[df["task"] == "accuracy_score"].sort_values("mae").head(12)
    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    ax.bar(short_labels(df["model"].tolist(), 18), df["mae"], color="#6b8fb3")
    ax.set_title("Score Prediction MAE for Accuracy Score")
    ax.set_xlabel("Model")
    ax.set_ylabel("MAE")
    ax.tick_params(axis="x", rotation=35)
    save_example(fig, "example_13_score_prediction_mae_bar.png")


def example_score_prediction_residuals() -> None:
    df = pd.read_csv(ORIGIN_DIR / "origin_score_prediction_scatter_and_residuals.csv")
    focus = df[(df["task"] == "accuracy_score") & (df["model"] == "rf_reg")]
    if focus.empty:
        focus = df[df["task"] == "accuracy_score"].head(200)
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.scatter(focus["y_true"], focus["error"], alpha=0.75, s=34, color="#8b3f5d", edgecolors="white", linewidths=0.4)
    ax.axhline(0, color="#333333", linewidth=0.9)
    ax.set_title("Residual Plot for Score Prediction")
    ax.set_xlabel("True Score")
    ax.set_ylabel("Prediction Error")
    save_example(fig, "example_14_score_prediction_residual_scatter.png")


def example_weak_candidate_summary() -> None:
    df = pd.read_csv(ORIGIN_DIR / "origin_weak_candidate_risk_summary.csv")
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.bar(short_labels(df["risk_dimension"].tolist(), 18), df["mean"], yerr=df["std"], capsize=4, color="#b88746", edgecolor="#5d4037")
    ax.set_title("Weak Candidate Risk Summary")
    ax.set_xlabel("Risk Dimension")
    ax.set_ylabel("Mean Risk")
    ax.tick_params(axis="x", rotation=25)
    save_example(fig, "example_15_weak_candidate_risk_summary.png")


def example_weak_candidate_bins() -> None:
    df = pd.read_csv(ORIGIN_DIR / "origin_weak_candidate_combined_risk_bins.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.bar(df["combined_risk_bin"], df["candidate_count"], color="#7c6aa6")
    ax.set_title("Distribution of Combined Weak-label Risk")
    ax.set_xlabel("Combined Risk Bin")
    ax.set_ylabel("Candidate Count")
    save_example(fig, "example_16_weak_candidate_risk_bins.png")


def example_top100_combined_risk() -> None:
    df = pd.read_csv(ORIGIN_DIR / "origin_weak_candidate_top100_combined_risk.csv").head(30)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(df["rank"], df["combined_risk"], marker="o", linewidth=2, color="#3b6ea8")
    ax.set_title("Top Weak-label Candidates by Combined Risk")
    ax.set_xlabel("Rank")
    ax.set_ylabel("Combined Risk")
    save_example(fig, "example_17_top_candidate_combined_risk_line.png")


def write_example_plot_index() -> None:
    lines = [
        "# Python Examples for Origin Plots",
        "",
        "These PNG files are Python-rendered references for the figures that can be reproduced in Origin.",
        "Use the CSV files in `../origin_data/` as the Origin input data.",
        "",
        "All example figures use Times New Roman and high-resolution PNG export.",
        "",
    ]
    for path in sorted(EXAMPLE_DIR.glob("example_*.png")):
        lines.append(f"- `{path.name}`")
    (EXAMPLE_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def generate_origin_plot_examples() -> None:
    configure_matplotlib()
    example_label_distribution()
    example_score_distribution()
    example_score_summary()
    example_error_count_vs_score()
    example_score_vs_error_scatter()
    example_speaker_profile()
    example_text_profile()
    example_feature_score_correlation()
    example_model_overview()
    example_weak_model_overview()
    example_selective_fusion_per_label()
    example_prediction_confusion_metrics()
    example_score_prediction_metrics()
    example_score_prediction_residuals()
    example_weak_candidate_summary()
    example_weak_candidate_bins()
    example_top100_combined_risk()
    write_example_plot_index()


def blue_red(value: float, min_value: float, max_value: float) -> tuple[int, int, int]:
    if max_value <= min_value:
        ratio = 0.0
    else:
        ratio = (value - min_value) / (max_value - min_value)
    ratio = max(0.0, min(1.0, ratio))
    low = (247, 249, 252)
    high = (34, 99, 160)
    return tuple(int(low[i] + ratio * (high[i] - low[i])) for i in range(3))


def diverging_blue_red(value: float, max_abs: float) -> tuple[int, int, int]:
    if max_abs <= 0:
        return (248, 248, 248)
    ratio = max(-1.0, min(1.0, value / max_abs))
    neutral = (248, 248, 248)
    negative = (178, 84, 74)
    positive = (45, 105, 166)
    target = positive if ratio >= 0 else negative
    amount = abs(ratio)
    return tuple(int(neutral[i] + amount * (target[i] - neutral[i])) for i in range(3))


def default_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/timesbd.ttf" if bold else "C:/Windows/Fonts/times.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/timesi.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def heatmap_label(label: str) -> str:
    if label in LABEL_DISPLAY:
        return LABEL_DISPLAY[label]
    if label in SCORE_DISPLAY:
        return SCORE_DISPLAY[label]
    feature_tokens = {
        "ref": "reference",
        "hyp": "hypothesis",
        "wer": "WER",
        "cer": "CER",
        "rms": "RMS",
        "sec": "s",
    }
    return " ".join(feature_tokens.get(token, token) for token in label.split("_"))


def heatmap_short_label(label: str) -> str:
    if label in LABEL_SHORT_DISPLAY:
        return LABEL_SHORT_DISPLAY[label]
    return heatmap_label(label)


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int] | str,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    x0, y0, x1, y1 = box
    tx = x0 + ((x1 - x0) - (bbox[2] - bbox[0])) / 2
    ty = y0 + ((y1 - y0) - (bbox[3] - bbox[1])) / 2
    draw.text((tx, ty), text, fill=fill, font=font)


def draw_colorbar(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    height: int,
    min_value: float,
    max_value: float,
    font: ImageFont.ImageFont,
    diverging: bool = False,
) -> None:
    width = 20 * FIGURE_SCALE
    for offset in range(height):
        ratio = offset / max(height - 1, 1)
        value = max_value - ratio * (max_value - min_value)
        color = diverging_blue_red(value, max(abs(min_value), abs(max_value))) if diverging else blue_red(value, min_value, max_value)
        draw.line((x, y + offset, x + width, y + offset), fill=color, width=1)
    draw.rectangle((x, y, x + width, y + height), outline=(35, 35, 35), width=1 * FIGURE_SCALE)
    draw.text((x + width + 8 * FIGURE_SCALE, y - 4 * FIGURE_SCALE), f"{max_value:.2f}", fill=(35, 35, 35), font=font)
    draw.text((x + width + 8 * FIGURE_SCALE, y + height - 14 * FIGURE_SCALE), f"{min_value:.2f}", fill=(35, 35, 35), font=font)
    if diverging and min_value < 0 < max_value:
        zero_y = y + int((max_value / (max_value - min_value)) * height)
        draw.line((x, zero_y, x + width, zero_y), fill=(35, 35, 35), width=1 * FIGURE_SCALE)
        draw.text((x + width + 8 * FIGURE_SCALE, zero_y - 7 * FIGURE_SCALE), "0.00", fill=(35, 35, 35), font=font)


def save_sci_image(image: Image.Image, output_path: Path) -> None:
    image.save(output_path, dpi=(EXPORT_DPI, EXPORT_DPI))
    image.save(output_path.with_suffix(".pdf"), resolution=EXPORT_DPI)


def draw_heatmap(
    matrix: pd.DataFrame,
    title: str,
    output_path: Path,
    value_format: str = "{:.2f}",
    cell_size: int = 74,
) -> None:
    cell_size *= FIGURE_SCALE
    labels = list(matrix.index)
    n = len(labels)
    left = 270 * FIGURE_SCALE
    top = 122 * FIGURE_SCALE
    right = 118 * FIGURE_SCALE
    bottom = 56 * FIGURE_SCALE
    width = left + n * cell_size + right
    height = top + n * cell_size + bottom
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = default_font(22 * FIGURE_SCALE, bold=True)
    label_font = default_font(15 * FIGURE_SCALE)
    value_font = default_font(13 * FIGURE_SCALE)
    small_font = default_font(11 * FIGURE_SCALE)

    values = matrix.to_numpy(dtype=float)
    finite_values = values[~pd.isna(values)]
    min_value = float(finite_values.min()) if len(finite_values) else 0.0
    max_value = float(finite_values.max()) if len(finite_values) else 1.0

    title_bbox = draw.textbbox((0, 0), title, font=title_font)
    draw.text((left + (n * cell_size - (title_bbox[2] - title_bbox[0])) / 2, 34 * FIGURE_SCALE), title, fill=(25, 25, 25), font=title_font)
    for i, label in enumerate(labels):
        short = heatmap_label(label)
        y = top + i * cell_size + cell_size // 2 - 7 * FIGURE_SCALE
        draw.text((24 * FIGURE_SCALE, y), short[:30], fill=(35, 35, 35), font=label_font)
        x = left + i * cell_size + 6 * FIGURE_SCALE
        draw.text((x, top - 38 * FIGURE_SCALE), heatmap_short_label(label), fill=(35, 35, 35), font=small_font)

    for row_idx, row_label in enumerate(labels):
        for col_idx, col_label in enumerate(labels):
            value = float(matrix.loc[row_label, col_label])
            x0 = left + col_idx * cell_size
            y0 = top + row_idx * cell_size
            x1 = x0 + cell_size
            y1 = y0 + cell_size
            fill = blue_red(value, min_value, max_value)
            draw.rectangle((x0, y0, x1, y1), fill=fill, outline=(238, 240, 243), width=1 * FIGURE_SCALE)
            text = value_format.format(value)
            luminance = 0.2126 * fill[0] + 0.7152 * fill[1] + 0.0722 * fill[2]
            text_color = "white" if luminance < 120 else (35, 35, 35)
            draw_centered_text(draw, (x0, y0, x1, y1), text, value_font, text_color)

    draw.rectangle(
        (left, top, left + n * cell_size, top + n * cell_size),
        outline=(30, 30, 30),
        width=2 * FIGURE_SCALE,
    )
    draw_colorbar(draw, left + n * cell_size + 28 * FIGURE_SCALE, top, n * cell_size, min_value, max_value, small_font)
    save_sci_image(image, output_path)


def draw_rect_heatmap(
    matrix: pd.DataFrame,
    title: str,
    output_path: Path,
    value_format: str = "{:.2f}",
    cell_w: int = 82,
    cell_h: int = 34,
) -> None:
    cell_w *= FIGURE_SCALE
    cell_h *= FIGURE_SCALE
    row_labels = [str(x) for x in matrix.index]
    col_labels = [str(x) for x in matrix.columns]
    left = 390 * FIGURE_SCALE
    top = 116 * FIGURE_SCALE
    right = 118 * FIGURE_SCALE
    bottom = 44 * FIGURE_SCALE
    width = max(left + len(col_labels) * cell_w + right, 1040 * FIGURE_SCALE)
    height = top + len(row_labels) * cell_h + bottom
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = default_font(22 * FIGURE_SCALE, bold=True)
    label_font = default_font(12 * FIGURE_SCALE)
    value_font = default_font(11 * FIGURE_SCALE)

    values = matrix.to_numpy(dtype=float)
    finite_values = values[~pd.isna(values)]
    min_value = float(finite_values.min()) if len(finite_values) else 0.0
    max_value = float(finite_values.max()) if len(finite_values) else 1.0
    is_diverging = min_value < 0 < max_value

    title_bbox = draw.textbbox((0, 0), title, font=title_font)
    heatmap_width = len(col_labels) * cell_w
    draw.text((left + (heatmap_width - (title_bbox[2] - title_bbox[0])) / 2, 34 * FIGURE_SCALE), title, fill=(25, 25, 25), font=title_font)
    for col_idx, label in enumerate(col_labels):
        x = left + col_idx * cell_w + 4 * FIGURE_SCALE
        draw.text((x, top - 34 * FIGURE_SCALE), heatmap_label(label)[:18], fill=(35, 35, 35), font=label_font)
    for row_idx, label in enumerate(row_labels):
        y = top + row_idx * cell_h + 7 * FIGURE_SCALE
        draw.text((18 * FIGURE_SCALE, y), heatmap_label(label)[:54], fill=(35, 35, 35), font=label_font)

    for row_idx, row_label in enumerate(row_labels):
        for col_idx, col_label in enumerate(col_labels):
            value = float(matrix.loc[row_label, col_label])
            x0 = left + col_idx * cell_w
            y0 = top + row_idx * cell_h
            x1 = x0 + cell_w
            y1 = y0 + cell_h
            fill = diverging_blue_red(value, max(abs(min_value), abs(max_value))) if is_diverging else blue_red(value, min_value, max_value)
            draw.rectangle((x0, y0, x1, y1), fill=fill, outline=(238, 240, 243), width=1 * FIGURE_SCALE)
            text = value_format.format(value)
            luminance = 0.2126 * fill[0] + 0.7152 * fill[1] + 0.0722 * fill[2]
            text_color = "white" if luminance < 120 else (35, 35, 35)
            draw_centered_text(draw, (x0, y0, x1, y1), text, value_font, text_color)

    draw.rectangle(
        (left, top, left + len(col_labels) * cell_w, top + len(row_labels) * cell_h),
        outline=(30, 30, 30),
        width=2 * FIGURE_SCALE,
    )
    colorbar_min = -max(abs(min_value), abs(max_value)) if is_diverging else min_value
    colorbar_max = max(abs(min_value), abs(max_value)) if is_diverging else max_value
    draw_colorbar(
        draw,
        left + len(col_labels) * cell_w + 28 * FIGURE_SCALE,
        top,
        len(row_labels) * cell_h,
        colorbar_min,
        colorbar_max,
        value_font,
        diverging=is_diverging,
    )
    save_sci_image(image, output_path)


def export_heatmap_source(matrix: pd.DataFrame, filename: str) -> None:
    matrix.to_csv(ORIGIN_DIR / filename, encoding="utf-8-sig")


def generate_heatmaps(df: pd.DataFrame) -> None:
    binary = df[LABELS].astype(int)
    cooccurrence = binary.T.dot(binary)
    conditional = cooccurrence.copy().astype(float)
    for label in LABELS:
        denom = max(float(binary[label].sum()), 1.0)
        conditional.loc[:, label] = conditional.loc[:, label] / denom

    export_heatmap_source(cooccurrence, "python_source_label_cooccurrence_count_matrix.csv")
    export_heatmap_source(conditional.round(4), "python_source_label_conditional_rate_matrix.csv")

    draw_heatmap(
        cooccurrence,
        "Label Co-occurrence Heatmap (Counts)",
        FIG_DIR / "label_cooccurrence_heatmap_counts.png",
        value_format="{:.0f}",
    )
    draw_heatmap(
        conditional,
        "Label Conditional Co-occurrence Heatmap",
        FIG_DIR / "label_conditional_heatmap_rates.png",
        value_format="{:.2f}",
    )

    model_matrix_path = ORIGIN_DIR / "python_source_model_label_f1_matrix.csv"
    if model_matrix_path.exists():
        model_matrix = pd.read_csv(model_matrix_path).set_index("method")
        if len(model_matrix) > 18:
            model_matrix = model_matrix.assign(_mean=model_matrix.mean(axis=1)).sort_values("_mean", ascending=False).drop(columns=["_mean"]).head(18)
        draw_rect_heatmap(
            model_matrix,
            "Model-by-Label F1 Heatmap",
            FIG_DIR / "model_label_f1_heatmap.png",
            value_format="{:.2f}",
        )

    corr_path = ORIGIN_DIR / "python_source_feature_score_correlation_matrix.csv"
    if corr_path.exists():
        corr_matrix = pd.read_csv(corr_path).set_index("feature")
        draw_rect_heatmap(
            corr_matrix,
            "Feature-to-Score Correlation Heatmap",
            FIG_DIR / "feature_score_correlation_heatmap.png",
            value_format="{:.2f}",
            cell_w=120,
            cell_h=32,
        )


def write_origin_guide() -> None:
    guide = """# Origin Plot Cases

This folder contains English, Origin-ready CSV files exported from the French reading diagnosis dataset.

## Dataset Figures

1. `origin_label_distribution_bar.csv`
   - Plot type: Column/bar chart.
   - X: `label_display`.
   - Y: `positive_count` or `positive_rate`.
   - Use this figure to show class imbalance across the 10 error labels.

2. `origin_score_distribution_grouped_bar.csv`
   - Plot type: Grouped column chart.
   - X: `score_value`.
   - Group: `score_dimension`.
   - Y: `sample_count`.
   - Use this figure to compare score distributions from 0 to 5.

3. `origin_score_summary_column_bar.csv`
   - Plot type: Column chart with optional error bars.
   - X: `score_dimension`.
   - Y: `mean`.
   - Optional error bar: `std`.
   - Use this figure to summarize the three scoring dimensions.

4. `origin_selective_fusion_precision_recall_f1.csv`
   - Plot type: Grouped column chart or line-symbol chart.
   - X: `label_display`.
   - Y: `precision`, `recall`, `f1`.
   - Use this figure to compare the final Selective Fusion performance by label.

5. `origin_score_vs_error_scatter.csv`
   - Plot type: Scatter plot.
   - X: `error_label_count`.
   - Y: one of `accuracy_score`, `fluency_order_score`, `smoothness_score`.
   - Use this figure to inspect whether more detected error categories correspond to lower human scores.

6. `origin_dataset_speaker_profile.csv`
   - Plot type: Ranked bar chart or box-style summary.
   - X: `speaker_id`.
   - Y: `sample_count`, `mean_error_label_count`, or one of the mean scores.

7. `origin_dataset_text_profile.csv`
   - Plot type: Ranked bar chart.
   - X: `text_id`.
   - Y: `mean_wer_proxy`, `mean_word_overlap_ratio`, or `mean_duration_sec`.

8. `origin_dataset_error_count_vs_score.csv`
   - Plot type: Multi-line or grouped column chart.
   - X: `error_label_count`.
   - Y: mean score columns.

## Model and Prediction Figures

9. `origin_model_overview_all_methods.csv`
   - Plot type: Grouped bar chart.
   - X: `method`.
   - Y: `macro_f1`, `micro_f1`, and optionally `weak_avg_f1`.

10. `origin_model_per_label_metrics_long.csv`
   - Plot type: Filterable grouped bar chart.
   - Filter by `method` or `label_group`.
   - X: `label_display`.
   - Y: `precision`, `recall`, `f1`.

11. `origin_model_weak_label_overview.csv`
   - Plot type: Ranked bar chart.
   - X: `method`.
   - Y: `weak_avg_f1`.
   - Use this to compare classifiers on the difficult weak labels.

12. `origin_prediction_label_confusion_metrics.csv`
   - Plot type: Stacked bar chart or grouped bar chart.
   - X: `label_display`.
   - Y: `tp`, `fp`, `fn`, `tn` or `precision`, `recall`, `f1`.

13. `origin_score_prediction_model_metrics.csv`
   - Plot type: Grouped bar chart.
   - X: `model`.
   - Y: `mae`, `rmse`, `exact_round_accuracy`, `within_one_accuracy`.
   - Filter by `task`.

14. `origin_score_prediction_scatter_and_residuals.csv`
   - Plot type: Scatter plot or residual plot.
   - X: `y_true`.
   - Y: `y_pred` or `error`.

## Weak Candidate Pool Figures

15. `origin_weak_candidate_risk_summary.csv`
   - Plot type: Column chart with error bars.
   - X: `risk_dimension`.
   - Y: `mean`.
   - Optional error bar: `std`.

16. `origin_weak_candidate_top100_combined_risk.csv`
   - Plot type: Ranked bar chart.
   - X: `rank`.
   - Y: `combined_risk`.

17. `origin_weak_candidate_combined_risk_bins.csv`
   - Plot type: Histogram-style column chart.
   - X: `combined_risk_bin`.
   - Y: `candidate_count`.

## Python-only Figures

Matrix heatmaps are generated by Python and saved in `../python_figures/`.
The source matrices are still exported here for traceability:

- `python_source_label_cooccurrence_count_matrix.csv`
- `python_source_label_conditional_rate_matrix.csv`
- `python_source_model_label_f1_matrix.csv`
- `python_source_feature_score_correlation_matrix.csv`
"""
    (ORIGIN_DIR / "ORIGIN_PLOT_CASES.md").write_text(guide, encoding="utf-8")

    guide_cn = """# Origin 绘图数据说明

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
"""
    (ORIGIN_DIR / "ORIGIN_PLOT_CASES_CN.md").write_text(guide_cn, encoding="utf-8")


def write_summary(df: pd.DataFrame) -> None:
    lines = [
        "# Visualization Asset Summary",
        "",
        f"- Source dataset: `{DATASET_PATH.name}`",
        f"- Samples: {len(df)}",
        f"- Speakers: {df['speaker_id'].nunique()}",
        f"- Error labels: {len(LABELS)}",
        f"- Score dimensions: {len(SCORES)}",
        "",
        "Generated outputs:",
        "",
        "- `origin_data/`: CSV files designed for Origin plotting.",
        "- `origin_plot_examples/`: Python-rendered reference plots for Origin reproduction.",
        "- `python_figures/`: matrix heatmaps generated directly with Python.",
        "",
        "Major figure families:",
        "",
        "- Raw dataset analysis: label distribution, score distribution, speaker/text profiles, feature-score correlations.",
        "- Classifier comparison: macro/micro F1, weak-label F1, per-label precision/recall/F1.",
        "- Prediction analysis: label-level TP/FP/FN/TN, score-regression MAE/RMSE/residuals.",
        "- Weak candidate analysis: risk summaries, top-risk samples, risk-bin histograms.",
        "- Python-only heatmaps: label co-occurrence, conditional co-occurrence, model-by-label F1, feature-score correlation.",
        "",
        "Recommended run command:",
        "",
        "```powershell",
        "& 'C:\\Users\\admin\\miniconda3\\envs\\french_12.6\\python.exe' visualization_en\\scripts\\generate_visualization_assets.py",
        "```",
        "",
        "All labels and figure text are written in English for paper/report use.",
    ]
    (VIS_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    df = read_training_data()
    export_label_distribution(df)
    export_score_distribution(df)
    export_model_metrics()
    export_all_model_report_metrics()
    export_score_vs_error_data(df)
    export_raw_dataset_analysis(df)
    export_prediction_analysis()
    export_weak_candidate_analysis()
    generate_origin_plot_examples()
    generate_heatmaps(df)
    write_origin_guide()
    write_summary(df)
    print(f"Visualization assets saved to: {VIS_DIR}")


if __name__ == "__main__":
    main()
