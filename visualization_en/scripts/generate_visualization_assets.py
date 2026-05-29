from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
VIS_DIR = ROOT / "visualization_en"
ORIGIN_DIR = VIS_DIR / "origin_data"
FIG_DIR = VIS_DIR / "python_figures"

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


def ensure_dirs() -> None:
    ORIGIN_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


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


def blue_red(value: float, min_value: float, max_value: float) -> tuple[int, int, int]:
    if max_value <= min_value:
        ratio = 0.0
    else:
        ratio = (value - min_value) / (max_value - min_value)
    ratio = max(0.0, min(1.0, ratio))
    low = (242, 246, 252)
    high = (28, 95, 165)
    return tuple(int(low[i] + ratio * (high[i] - low[i])) for i in range(3))


def default_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def draw_heatmap(
    matrix: pd.DataFrame,
    title: str,
    output_path: Path,
    value_format: str = "{:.2f}",
    cell_size: int = 74,
) -> None:
    labels = list(matrix.index)
    n = len(labels)
    left = 250
    top = 130
    right = 40
    bottom = 190
    width = left + n * cell_size + right
    height = top + n * cell_size + bottom
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = default_font(24)
    label_font = default_font(13)
    value_font = default_font(13)
    small_font = default_font(11)

    values = matrix.to_numpy(dtype=float)
    finite_values = values[~pd.isna(values)]
    min_value = float(finite_values.min()) if len(finite_values) else 0.0
    max_value = float(finite_values.max()) if len(finite_values) else 1.0

    draw.text((left, 36), title, fill=(35, 35, 35), font=title_font)
    for i, label in enumerate(labels):
        short = LABEL_DISPLAY.get(label, label)
        y = top + i * cell_size + cell_size // 2 - 8
        draw.text((24, y), short[:30], fill=(35, 35, 35), font=label_font)
        x = left + i * cell_size + 8
        draw.text((x, top - 58), short[:12], fill=(35, 35, 35), font=small_font)

    for row_idx, row_label in enumerate(labels):
        for col_idx, col_label in enumerate(labels):
            value = float(matrix.loc[row_label, col_label])
            x0 = left + col_idx * cell_size
            y0 = top + row_idx * cell_size
            x1 = x0 + cell_size
            y1 = y0 + cell_size
            fill = blue_red(value, min_value, max_value)
            draw.rectangle((x0, y0, x1, y1), fill=fill, outline=(220, 225, 232))
            text = value_format.format(value)
            bbox = draw.textbbox((0, 0), text, font=value_font)
            tx = x0 + (cell_size - (bbox[2] - bbox[0])) / 2
            ty = y0 + (cell_size - (bbox[3] - bbox[1])) / 2
            luminance = 0.2126 * fill[0] + 0.7152 * fill[1] + 0.0722 * fill[2]
            text_color = "white" if luminance < 120 else (35, 35, 35)
            draw.text((tx, ty), text, fill=text_color, font=value_font)

    note = "Generated with Python because this matrix-style heatmap is less convenient to reproduce in Origin."
    draw.text((left, height - 70), note, fill=(80, 80, 80), font=small_font)
    image.save(output_path)


def draw_rect_heatmap(
    matrix: pd.DataFrame,
    title: str,
    output_path: Path,
    value_format: str = "{:.2f}",
    cell_w: int = 82,
    cell_h: int = 34,
) -> None:
    row_labels = [str(x) for x in matrix.index]
    col_labels = [str(x) for x in matrix.columns]
    left = 360
    top = 120
    right = 40
    bottom = 90
    width = max(left + len(col_labels) * cell_w + right, 1040)
    height = top + len(row_labels) * cell_h + bottom
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = default_font(24)
    label_font = default_font(11)
    value_font = default_font(10)

    values = matrix.to_numpy(dtype=float)
    finite_values = values[~pd.isna(values)]
    min_value = float(finite_values.min()) if len(finite_values) else 0.0
    max_value = float(finite_values.max()) if len(finite_values) else 1.0

    draw.text((18, 36), title, fill=(35, 35, 35), font=title_font)
    for col_idx, label in enumerate(col_labels):
        x = left + col_idx * cell_w + 4
        draw.text((x, top - 38), LABEL_DISPLAY.get(label, label)[:13], fill=(35, 35, 35), font=label_font)
    for row_idx, label in enumerate(row_labels):
        y = top + row_idx * cell_h + 8
        draw.text((18, y), label[:48], fill=(35, 35, 35), font=label_font)

    for row_idx, row_label in enumerate(row_labels):
        for col_idx, col_label in enumerate(col_labels):
            value = float(matrix.loc[row_label, col_label])
            x0 = left + col_idx * cell_w
            y0 = top + row_idx * cell_h
            x1 = x0 + cell_w
            y1 = y0 + cell_h
            fill = blue_red(value, min_value, max_value)
            draw.rectangle((x0, y0, x1, y1), fill=fill, outline=(225, 230, 236))
            text = value_format.format(value)
            bbox = draw.textbbox((0, 0), text, font=value_font)
            tx = x0 + (cell_w - (bbox[2] - bbox[0])) / 2
            ty = y0 + (cell_h - (bbox[3] - bbox[1])) / 2
            luminance = 0.2126 * fill[0] + 0.7152 * fill[1] + 0.0722 * fill[2]
            text_color = "white" if luminance < 120 else (35, 35, 35)
            draw.text((tx, ty), text, fill=text_color, font=value_font)

    image.save(output_path)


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
    generate_heatmaps(df)
    write_origin_guide()
    write_summary(df)
    print(f"Visualization assets saved to: {VIS_DIR}")


if __name__ == "__main__":
    main()
