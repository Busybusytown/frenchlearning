from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
BASE_DIR = ROOT / "visualization_en" / "processed_origin_examples" / "two_task_separated"
ERROR_DIR = BASE_DIR / "error_diagnosis"
SCORE_DIR = BASE_DIR / "score_grading"
ERROR_FIG_DIR = ERROR_DIR / "figures"
SCORE_FIG_DIR = SCORE_DIR / "figures"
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

ERROR_REPORTS = {
    "traditional_baseline": REPORT_DIR / "baseline_model_report.txt",
    "wav2vec_baseline": REPORT_DIR / "wav2vec_baseline_report.txt",
    "weak_label_experiment": REPORT_DIR / "weak_label_experiment_report.txt",
    "selective_fusion": REPORT_DIR / "selective_fusion_report.txt",
}

SCORE_DIMENSION_DISPLAY = {
    "accuracy_score": "Accuracy",
    "fluency_order_score": "Fluency/order",
    "smoothness_score": "Smoothness",
}

ERROR_SIMPLIFIED_ORDER = [
    ("traditional_baseline", "logreg", "Traditional baseline"),
    ("wav2vec_baseline", "scalar_only_tuned", "Scalar features"),
    ("wav2vec_baseline", "embedding_only_tuned", "Wav2Vec2 embedding"),
    ("wav2vec_baseline", "fusion_tuned", "Scalar + embedding fusion"),
    ("weak_label_experiment", "embedding_only_logreg_oversample_tuned", "Weak-label oversampling"),
    ("selective_fusion", "selective_fusion_tuned", "Selective fusion"),
]

ERROR_FEATURE_SELECTION_ORDER = [
    ("wav2vec_baseline", "scalar_only_tuned", "Scalar features"),
    ("wav2vec_baseline", "embedding_only_tuned", "Wav2Vec2 embedding"),
    ("wav2vec_baseline", "fusion_tuned", "Scalar + embedding"),
    ("selective_fusion", "selective_fusion_tuned", "Label-specific selective fusion"),
]

ERROR_CLASSIFIER_SELECTION_ORDER = [
    ("weak_label_experiment", "embedding_only_logreg_oversample_tuned", "Logistic Regression"),
    ("weak_label_experiment", "embedding_only_linearsvc_oversample_tuned", "LinearSVC"),
    ("weak_label_experiment", "embedding_only_rf_oversample_tuned", "Random Forest"),
    ("weak_label_experiment", "embedding_only_extratrees_oversample_tuned", "ExtraTrees"),
]

SCORE_SIMPLIFIED_ORDER = [
    ("classification", "logreg_cls", "Logistic Regression classifier"),
    ("classification", "rf_cls", "Random Forest classifier"),
    ("regression", "ridge", "Ridge regressor"),
    ("regression", "rf_reg", "Random Forest regressor"),
    ("regression", "et_reg", "ExtraTrees regressor"),
]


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


def ensure_dirs() -> None:
    for path in [ERROR_DIR, SCORE_DIR, ERROR_FIG_DIR, SCORE_FIG_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    try:
        df.to_csv(path, index=False, encoding="utf-8-sig")
    except PermissionError:
        print(f"skip locked file: {path}")


def classify_error_method(report_source: str, method: str) -> dict[str, str]:
    if report_source == "traditional_baseline":
        mapping = {
            "logreg": ("Traditional scalar features", "Logistic Regression", "Logistic Regression", "default"),
            "rf": ("Traditional scalar features", "Random Forest", "Random Forest", "default"),
            "extratrees": ("Traditional scalar features", "ExtraTrees", "ExtraTrees", "default"),
        }
        feature_set, classifier, family, setting = mapping.get(method, ("Traditional scalar features", method, method, "default"))
        return {"feature_set": feature_set, "classifier": classifier, "classifier_family": family, "setting": setting, "hybrid": "no"}

    if report_source == "wav2vec_baseline":
        setting = "tuned_threshold" if method.endswith("_tuned") else "default_threshold"
        feature_set = method.replace("_default", "").replace("_tuned", "")
        return {
            "feature_set": feature_set,
            "classifier": "Logistic Regression",
            "classifier_family": "Logistic Regression",
            "setting": setting,
            "hybrid": "no",
        }

    if report_source == "weak_label_experiment":
        classifier = "Unknown"
        for token, name in [
            ("_logreg_", "Logistic Regression"),
            ("_linearsvc_", "LinearSVC"),
            ("_rf_", "Random Forest"),
            ("_extratrees_", "ExtraTrees"),
        ]:
            if token in method:
                classifier = name
                feature_set = method.split(token)[0]
                break
        else:
            feature_set = method
        setting = "tuned_threshold" if method.endswith("_tuned") else "default_threshold"
        if "oversample" in method:
            setting += " + oversampling"
        return {
            "feature_set": feature_set,
            "classifier": classifier,
            "classifier_family": classifier,
            "setting": setting,
            "hybrid": "no",
        }

    if report_source == "selective_fusion" and method.startswith("selective_fusion"):
        setting = "tuned_threshold" if method.endswith("_tuned") else "default_threshold"
        return {
            "feature_set": "label-specific selective fusion",
            "classifier": "Hybrid: Random Forest + Logistic Regression",
            "classifier_family": "Selective Fusion",
            "setting": setting,
            "hybrid": "yes",
        }

    setting = "tuned_threshold" if method.endswith("_tuned") else "default_threshold"
    feature_set = method.replace("_default", "").replace("_tuned", "")
    return {
        "feature_set": feature_set,
        "classifier": "Logistic Regression",
        "classifier_family": "Logistic Regression",
        "setting": setting,
        "hybrid": "no",
    }


def parse_error_reports() -> tuple[pd.DataFrame, pd.DataFrame]:
    run_rows: list[dict[str, object]] = []
    label_rows: list[dict[str, object]] = []
    block_pattern = re.compile(
        r"^\[(?P<method>[^\]]+)\]\s+macro_f1=(?P<macro>[0-9.]+)\s+micro_f1=(?P<micro>[0-9.]+)"
        r"(?:\s+weak_avg_f1=(?P<weak>[0-9.]+))?"
    )
    label_pattern = re.compile(
        r"^\s+(?P<label>[a-z_]+): precision=(?P<precision>[0-9.]+) "
        r"recall=(?P<recall>[0-9.]+) f1=(?P<f1>[0-9.]+)"
    )

    for source, path in ERROR_REPORTS.items():
        if not path.exists():
            continue
        current: dict[str, object] | None = None
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            block = block_pattern.match(line)
            if block:
                method = block.group("method")
                current = classify_error_method(source, method)
                current.update(
                    {
                        "task": "error_diagnosis",
                        "report_source": source,
                        "method": method,
                        "macro_f1": float(block.group("macro")),
                        "micro_f1": float(block.group("micro")),
                        "weak_avg_f1": float(block.group("weak")) if block.group("weak") else "",
                    }
                )
                run_rows.append(current)
                continue
            label_match = label_pattern.match(line)
            if label_match and current:
                label = label_match.group("label")
                if label not in LABEL_DISPLAY:
                    continue
                label_rows.append(
                    {
                        "task": "error_diagnosis",
                        "report_source": current["report_source"],
                        "method": current["method"],
                        "feature_set": current["feature_set"],
                        "classifier": current["classifier"],
                        "classifier_family": current["classifier_family"],
                        "setting": current["setting"],
                        "label": label,
                        "label_display": LABEL_DISPLAY[label],
                        "label_group": "weak" if label in {"omission", "substitution", "long_pause", "repetition"} else "pronunciation",
                        "precision": float(label_match.group("precision")),
                        "recall": float(label_match.group("recall")),
                        "f1": float(label_match.group("f1")),
                    }
                )

    runs = pd.DataFrame(run_rows)
    labels = pd.DataFrame(label_rows)
    for idx, row in runs.iterrows():
        if row["weak_avg_f1"] != "":
            continue
        subset = labels[
            (labels["report_source"] == row["report_source"])
            & (labels["method"] == row["method"])
            & (labels["label_group"] == "weak")
        ]
        if not subset.empty:
            runs.at[idx, "weak_avg_f1"] = round(float(subset["f1"].mean()), 4)
    return runs, labels


def parse_score_classification_report() -> pd.DataFrame:
    path = REPORT_DIR / "score_classification_report.txt"
    rows: list[dict[str, object]] = []
    current_task = ""
    task_pattern = re.compile(r"^\[(?P<task>[a-z_]+)\]\s+classification")
    metric_pattern = re.compile(
        r"^\s+(?P<model>[a-z_]+): Accuracy=(?P<acc>[0-9.]+) Macro-F1=(?P<f1>[0-9.]+) QWK=(?P<qwk>[0-9.\\-]+)"
    )
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        task_match = task_pattern.match(line)
        if task_match:
            current_task = task_match.group("task")
            continue
        metric = metric_pattern.match(line)
        if metric and current_task:
            model = metric.group("model")
            classifier = "Logistic Regression" if model.startswith("logreg") else "Random Forest"
            rows.append(
                {
                    "task": "score_grading",
                    "score_dimension": current_task,
                    "score_dimension_display": SCORE_DIMENSION_DISPLAY.get(current_task, current_task),
                    "setting": "classification",
                    "model": model,
                    "classifier": classifier,
                    "accuracy": float(metric.group("acc")),
                    "macro_f1": float(metric.group("f1")),
                    "qwk": float(metric.group("qwk")),
                }
            )
    return pd.DataFrame(rows)


def parse_score_regression_report(path: Path, setting: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    current_task = ""
    task_pattern = re.compile(r"^\[(?P<task>[a-z_]+)\]\s+(?:optimized_)?regression")
    metric_pattern = re.compile(
        r"^\s+(?P<model>[a-z_]+): MAE=(?P<mae>[0-9.]+) RMSE=(?P<rmse>[0-9.]+) QWK=(?P<qwk>[0-9.\\-]+)"
    )
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        task_match = task_pattern.match(line)
        if task_match:
            current_task = task_match.group("task")
            continue
        metric = metric_pattern.match(line)
        if metric and current_task:
            rows.append(
                {
                    "task": "score_grading",
                    "score_dimension": current_task,
                    "score_dimension_display": SCORE_DIMENSION_DISPLAY.get(current_task, current_task),
                    "setting": setting,
                    "model": metric.group("model"),
                    "classifier": "regressor",
                    "mae": float(metric.group("mae")),
                    "rmse": float(metric.group("rmse")),
                    "qwk": float(metric.group("qwk")),
                }
            )
    return pd.DataFrame(rows)


def load_score_predictions() -> pd.DataFrame:
    pred_path = ROOT / "results" / "score_predictions.csv"
    pred = pd.read_csv(pred_path)
    opt_path = ROOT / "results" / "score_regression_optimized_predictions.csv"
    if opt_path.exists():
        optimized = pd.read_csv(opt_path)
        optimized["setting"] = "optimized_regression"
        pred = pd.concat([pred, optimized], ignore_index=True, sort=False)
    pred["y_true"] = pred["y_true"].astype(int)
    pred["y_pred_round"] = pred["y_pred_round"].clip(0, 5).round().astype(int)
    pred["grade_error"] = pred["y_pred_round"] - pred["y_true"]
    pred["abs_grade_error"] = pred["grade_error"].abs()
    return pred


def build_score_confusion(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    comparable = pred[pred["setting"].isin(["classification", "regression", "optimized_regression"])].copy()

    detail_rows = []
    for (dimension, setting, model), group in comparable.groupby(["task", "setting", "model"]):
        for true_value in range(0, 6):
            for pred_value in range(0, 6):
                count = int(((group["y_true"] == true_value) & (group["y_pred_round"] == pred_value)).sum())
                detail_rows.append(
                    {
                        "task": "score_grading",
                        "score_dimension": dimension,
                        "score_dimension_display": SCORE_DIMENSION_DISPLAY.get(dimension, dimension),
                        "setting": setting,
                        "model": model,
                        "true_grade": true_value,
                        "predicted_grade": pred_value,
                        "sample_count": count,
                    }
                )

    error_rows = []
    for (dimension, setting, model), group in comparable.groupby(["task", "setting", "model"]):
        error_rows.append(
            {
                "task": "score_grading",
                "score_dimension": dimension,
                "score_dimension_display": SCORE_DIMENSION_DISPLAY.get(dimension, dimension),
                "setting": setting,
                "model": model,
                "mean_abs_grade_error": round(float(group["abs_grade_error"].mean()), 4),
                "within_one_grade_accuracy": round(float((group["abs_grade_error"] <= 1).mean()), 4),
                "exact_grade_accuracy": round(float((group["abs_grade_error"] == 0).mean()), 4),
                "sample_count": len(group),
            }
        )
    return pd.DataFrame(detail_rows), pd.DataFrame(error_rows)


def build_score_model_comparison(score_cls: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    regression = pd.concat(
        [
            parse_score_regression_report(REPORT_DIR / "score_regression_report.txt", "regression"),
            parse_score_regression_report(REPORT_DIR / "score_regression_optimized_report.txt", "optimized_regression"),
        ],
        ignore_index=True,
        sort=False,
    )
    rows = []
    for _, row in score_cls.iterrows():
        subset = pred[
            (pred["task"] == row["score_dimension"])
            & (pred["setting"] == row["setting"])
            & (pred["model"] == row["model"])
        ]
        rows.append(
            {
                **row.to_dict(),
                "mae": round(float(subset["abs_grade_error"].mean()), 4),
                "rmse": round(float(np.sqrt(np.mean(np.square(subset["grade_error"])))), 4),
                "within_one_grade_accuracy": round(float((subset["abs_grade_error"] <= 1).mean()), 4),
                "exact_grade_accuracy": round(float((subset["abs_grade_error"] == 0).mean()), 4),
                "sample_count": len(subset),
            }
        )
    for _, row in regression.iterrows():
        subset = pred[
            (pred["task"] == row["score_dimension"])
            & (pred["setting"] == row["setting"])
            & (pred["model"] == row["model"])
        ]
        rows.append(
            {
                **row.to_dict(),
                "accuracy": "",
                "macro_f1": "",
                "within_one_grade_accuracy": round(float((subset["abs_grade_error"] <= 1).mean()), 4),
                "exact_grade_accuracy": round(float((subset["abs_grade_error"] == 0).mean()), 4),
                "sample_count": len(subset),
            }
        )
    cols = [
        "task",
        "score_dimension",
        "score_dimension_display",
        "setting",
        "model",
        "classifier",
        "qwk",
        "mae",
        "rmse",
        "within_one_grade_accuracy",
        "exact_grade_accuracy",
        "accuracy",
        "macro_f1",
        "sample_count",
    ]
    return pd.DataFrame(rows)[cols].sort_values(["score_dimension", "qwk", "mae"], ascending=[True, False, True])


def build_error_simplified_comparison(error_runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rank, (source, method, display_name) in enumerate(ERROR_SIMPLIFIED_ORDER, start=1):
        match = error_runs[(error_runs["report_source"] == source) & (error_runs["method"] == method)]
        if match.empty:
            continue
        row = match.iloc[0].to_dict()
        row["comparison_group"] = display_name
        row["display_order"] = rank
        rows.append(row)
    cols = [
        "display_order",
        "comparison_group",
        "task",
        "report_source",
        "method",
        "feature_set",
        "classifier",
        "setting",
        "macro_f1",
        "micro_f1",
        "weak_avg_f1",
    ]
    return pd.DataFrame(rows)[cols]


def build_ordered_error_subset(error_runs: pd.DataFrame, specs: list[tuple[str, str, str]], group_col: str) -> pd.DataFrame:
    rows = []
    for rank, (source, method, display_name) in enumerate(specs, start=1):
        match = error_runs[(error_runs["report_source"] == source) & (error_runs["method"] == method)]
        if match.empty:
            continue
        row = match.iloc[0].to_dict()
        row[group_col] = display_name
        row["display_order"] = rank
        rows.append(row)
    cols = [
        "display_order",
        group_col,
        "task",
        "report_source",
        "method",
        "feature_set",
        "classifier",
        "setting",
        "macro_f1",
        "micro_f1",
        "weak_avg_f1",
    ]
    return pd.DataFrame(rows)[cols]


def build_error_feature_selection_comparison(error_runs: pd.DataFrame) -> pd.DataFrame:
    return build_ordered_error_subset(error_runs, ERROR_FEATURE_SELECTION_ORDER, "feature_choice")


def build_error_classifier_selection_comparison(error_runs: pd.DataFrame) -> pd.DataFrame:
    return build_ordered_error_subset(error_runs, ERROR_CLASSIFIER_SELECTION_ORDER, "classifier_choice")


def build_score_simplified_comparison(score_comparison: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dimension in SCORE_DIMENSION_DISPLAY:
        subset = score_comparison[score_comparison["score_dimension"] == dimension]
        for order, (setting, model, display_name) in enumerate(SCORE_SIMPLIFIED_ORDER, start=1):
            match = subset[(subset["setting"] == setting) & (subset["model"] == model)]
            if match.empty:
                continue
            row = match.iloc[0].to_dict()
            row["comparison_group"] = display_name
            row["display_order"] = order
            rows.append(row)
    cols = [
        "display_order",
        "comparison_group",
        "task",
        "score_dimension",
        "score_dimension_display",
        "setting",
        "model",
        "qwk",
        "mae",
        "rmse",
        "within_one_grade_accuracy",
        "exact_grade_accuracy",
        "accuracy",
        "macro_f1",
        "sample_count",
    ]
    return pd.DataFrame(rows)[cols]


def load_error_prediction_source() -> tuple[pd.DataFrame, str]:
    candidates = [
        (ROOT / "results" / "selective_fusion_predictions.csv", "selective_fusion_predictions"),
        (ROOT / "selective_fusion_predictions.csv", "selective_fusion_predictions"),
        (ROOT / "results" / "weak_label_predictions.csv", "weak_label_predictions"),
        (ROOT / "weak_label_predictions.csv", "weak_label_predictions"),
    ]
    for path, source in candidates:
        if path.exists():
            return pd.read_csv(path), source
    return pd.DataFrame(), ""


def build_error_prediction_outputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pred, source = load_error_prediction_source()
    if pred.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    true_cols = [f"true_{label}" for label in LABELS]
    pred_cols = [f"pred_{label}" for label in LABELS]
    group_cols = [col for col in ["feature_type", "classifier", "setting"] if col in pred.columns]
    if not group_cols:
        pred["feature_type"] = "label_specific_selective_fusion"
        pred["classifier"] = "selective_fusion"
        pred["setting"] = "tuned"
        group_cols = ["feature_type", "classifier", "setting"]

    metric_rows = []
    for keys, group in pred.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        y_true = group[true_cols].to_numpy(dtype=int)
        y_pred = group[pred_cols].to_numpy(dtype=int)
        row = dict(zip(group_cols, keys))
        row.update(
            {
                "prediction_source": source,
                "macro_f1": f1_score_multilabel(y_true, y_pred, average="macro"),
                "micro_f1": f1_score_multilabel(y_true, y_pred, average="micro"),
                "exact_labelset_accuracy": round(float((y_true == y_pred).all(axis=1).mean()), 4),
                "mean_hamming_loss": round(float((y_true != y_pred).mean()), 4),
                "sample_count": len(group),
            }
        )
        metric_rows.append(row)
    metrics = pd.DataFrame(metric_rows).sort_values(["macro_f1", "micro_f1"], ascending=False)

    best_key = metrics.iloc[0][group_cols].to_dict()
    selected = pred.copy()
    for col, value in best_key.items():
        selected = selected[selected[col] == value]
    selected = selected.copy()
    selected["prediction_source"] = source
    selected["true_error_count"] = selected[true_cols].sum(axis=1).astype(int)
    selected["pred_error_count"] = selected[pred_cols].sum(axis=1).astype(int)
    selected["exact_labelset_match"] = (selected[true_cols].to_numpy() == selected[pred_cols].to_numpy()).all(axis=1).astype(int)
    selected["label_hamming_loss"] = (selected[true_cols].to_numpy() != selected[pred_cols].to_numpy()).mean(axis=1).round(4)
    selected["true_labels"] = selected.apply(lambda row: ";".join(label for label in LABELS if int(row[f"true_{label}"]) == 1), axis=1)
    selected["pred_labels"] = selected.apply(lambda row: ";".join(label for label in LABELS if int(row[f"pred_{label}"]) == 1), axis=1)

    sample_cols = [
        "prediction_source",
        "audio_path",
        "speaker_id",
        *group_cols,
        "true_error_count",
        "pred_error_count",
        "exact_labelset_match",
        "label_hamming_loss",
        "true_labels",
        "pred_labels",
        *true_cols,
        *pred_cols,
    ]
    selected = selected[sample_cols]

    label_rows = []
    for label in LABELS:
        label_rows.append(
            {
                "prediction_source": source,
                **best_key,
                "label": label,
                "label_display": LABEL_DISPLAY[label],
                "true_positive_count": int(((selected[f"true_{label}"] == 1) & (selected[f"pred_{label}"] == 1)).sum()),
                "false_positive_count": int(((selected[f"true_{label}"] == 0) & (selected[f"pred_{label}"] == 1)).sum()),
                "false_negative_count": int(((selected[f"true_{label}"] == 1) & (selected[f"pred_{label}"] == 0)).sum()),
                "true_count": int(selected[f"true_{label}"].sum()),
                "pred_count": int(selected[f"pred_{label}"].sum()),
            }
        )
    return metrics, selected, pd.DataFrame(label_rows)


def f1_score_multilabel(y_true: np.ndarray, y_pred: np.ndarray, average: str) -> float:
    if average == "micro":
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        denom = (2 * tp) + fp + fn
        return round(float((2 * tp) / denom), 4) if denom else 0.0
    scores = []
    for idx in range(y_true.shape[1]):
        tp = int(((y_true[:, idx] == 1) & (y_pred[:, idx] == 1)).sum())
        fp = int(((y_true[:, idx] == 0) & (y_pred[:, idx] == 1)).sum())
        fn = int(((y_true[:, idx] == 1) & (y_pred[:, idx] == 0)).sum())
        denom = (2 * tp) + fp + fn
        scores.append((2 * tp) / denom if denom else 0.0)
    return round(float(np.mean(scores)), 4)


def save_task_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    error_runs, error_labels = parse_error_reports()
    run_cols = [
        "task",
        "report_source",
        "method",
        "feature_set",
        "classifier",
        "classifier_family",
        "setting",
        "hybrid",
        "macro_f1",
        "micro_f1",
        "weak_avg_f1",
    ]
    save_dataframe(
        error_runs[run_cols].sort_values("macro_f1", ascending=False),
        ERROR_DIR / "error_diagnosis_model_comparison.csv",
    )
    save_dataframe(
        build_error_simplified_comparison(error_runs),
        ERROR_DIR / "error_diagnosis_simplified_model_comparison.csv",
    )
    save_dataframe(
        build_error_feature_selection_comparison(error_runs),
        ERROR_DIR / "error_diagnosis_feature_selection_comparison.csv",
    )
    save_dataframe(
        build_error_classifier_selection_comparison(error_runs),
        ERROR_DIR / "error_diagnosis_classifier_selection_comparison.csv",
    )
    prediction_metrics, sample_predictions, label_distribution = build_error_prediction_outputs()
    if not prediction_metrics.empty:
        save_dataframe(prediction_metrics, ERROR_DIR / "error_diagnosis_prediction_model_metrics.csv")
        save_dataframe(sample_predictions, ERROR_DIR / "error_diagnosis_best_available_sample_predictions.csv")
        save_dataframe(label_distribution, ERROR_DIR / "error_diagnosis_best_available_prediction_distribution.csv")
    save_dataframe(error_labels, ERROR_DIR / "error_diagnosis_per_label_metrics.csv")
    best_error = error_runs.sort_values(["macro_f1", "micro_f1"], ascending=False).iloc[0]
    save_dataframe(
        error_labels[
            (error_labels["report_source"] == best_error["report_source"])
            & (error_labels["method"] == best_error["method"])
        ],
        ERROR_DIR / "error_diagnosis_best_model_per_label.csv",
    )

    score_metrics = parse_score_classification_report()
    save_dataframe(score_metrics, SCORE_DIR / "score_grading_classification_model_comparison.csv")
    pred = load_score_predictions()
    score_comparison = build_score_model_comparison(score_metrics, pred)
    save_dataframe(score_comparison, SCORE_DIR / "score_grading_ordinal_model_comparison.csv")
    save_dataframe(
        build_score_simplified_comparison(score_comparison),
        SCORE_DIR / "score_grading_simplified_model_comparison.csv",
    )
    best_score = score_comparison.sort_values(["score_dimension", "qwk", "mae"], ascending=[True, False, True]).groupby("score_dimension").head(1)
    save_dataframe(best_score, SCORE_DIR / "score_grading_best_model_by_dimension.csv")
    confusion, grade_error = build_score_confusion(pred)
    save_dataframe(confusion, SCORE_DIR / "score_grading_confusion_matrix_long.csv")
    save_dataframe(grade_error, SCORE_DIR / "score_grading_grade_error_summary.csv")
    return error_runs, error_labels, score_metrics, score_comparison


def short(values: list[str], limit: int = 24) -> list[str]:
    return [v if len(v) <= limit else v[: limit - 3] + "..." for v in values]


def save_fig(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=EXPORT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_error_figures(error_runs: pd.DataFrame) -> None:
    top = build_error_simplified_comparison(error_runs).sort_values("display_order")
    x = np.arange(len(top))
    fig, ax = plt.subplots(figsize=(10.8, 5.3))
    ax.bar(x, top["macro_f1"], color="#3b6ea8")
    ax.set_xticks(x)
    ax.set_xticklabels(short(top["comparison_group"].tolist(), 22), rotation=25, ha="right")
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Error Diagnosis: Simplified Model Comparison")
    save_fig(fig, ERROR_FIG_DIR / "error_diagnosis_model_comparison.png")

    feature_cmp = build_error_feature_selection_comparison(error_runs).sort_values("display_order")
    x = np.arange(len(feature_cmp))
    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    ax.bar(x, feature_cmp["macro_f1"], color="#3b6ea8")
    ax.set_xticks(x)
    ax.set_xticklabels(short(feature_cmp["feature_choice"].tolist(), 22), rotation=22, ha="right")
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Error Diagnosis: Input Feature Selection")
    save_fig(fig, ERROR_FIG_DIR / "error_diagnosis_feature_selection.png")

    clf_cmp = build_error_classifier_selection_comparison(error_runs).sort_values("display_order")
    x = np.arange(len(clf_cmp))
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    ax.bar(x, clf_cmp["macro_f1"], color="#5e8c61")
    ax.set_xticks(x)
    ax.set_xticklabels(short(clf_cmp["classifier_choice"].tolist(), 22), rotation=18, ha="right")
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Error Diagnosis: Classifier Selection")
    save_fig(fig, ERROR_FIG_DIR / "error_diagnosis_classifier_selection.png")

    sample_path = ERROR_DIR / "error_diagnosis_best_available_sample_predictions.csv"
    dist_path = ERROR_DIR / "error_diagnosis_best_available_prediction_distribution.csv"
    if sample_path.exists():
        samples = pd.read_csv(sample_path)
        bins = np.arange(0, len(LABELS) + 1)
        true_counts = samples["true_error_count"].value_counts().reindex(bins, fill_value=0)
        pred_counts = samples["pred_error_count"].value_counts().reindex(bins, fill_value=0)
        x = np.arange(len(bins))
        width = 0.36
        fig, ax = plt.subplots(figsize=(9.6, 4.8))
        ax.bar(x - width / 2, true_counts.values, width=width, color="#3b6ea8", label="True")
        ax.bar(x + width / 2, pred_counts.values, width=width, color="#c77c2d", label="Predicted")
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in bins])
        ax.set_xlabel("Number of error labels per sample")
        ax.set_ylabel("Sample Count")
        ax.set_title("Error Diagnosis: Test Sample Prediction Distribution")
        ax.legend(frameon=False)
        save_fig(fig, ERROR_FIG_DIR / "error_diagnosis_sample_prediction_distribution.png")

    if dist_path.exists():
        dist = pd.read_csv(dist_path)
        x = np.arange(len(dist))
        width = 0.36
        fig, ax = plt.subplots(figsize=(11.0, 5.2))
        ax.bar(x - width / 2, dist["true_count"], width=width, color="#3b6ea8", label="True")
        ax.bar(x + width / 2, dist["pred_count"], width=width, color="#c77c2d", label="Predicted")
        ax.set_xticks(x)
        ax.set_xticklabels(short(dist["label_display"].tolist(), 16), rotation=40, ha="right")
        ax.set_ylabel("Positive Count")
        ax.set_title("Error Diagnosis: Per-label True vs Predicted Distribution")
        ax.legend(frameon=False)
        save_fig(fig, ERROR_FIG_DIR / "error_diagnosis_label_prediction_distribution.png")

    best = pd.read_csv(ERROR_DIR / "error_diagnosis_best_model_per_label.csv")
    x = np.arange(len(best))
    width = 0.26
    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    ax.bar(x - width, best["precision"], width=width, color="#2f6f9f", label="Precision")
    ax.bar(x, best["recall"], width=width, color="#c77c2d", label="Recall")
    ax.bar(x + width, best["f1"], width=width, color="#5e8c61", label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(short(best["label_display"].tolist(), 16), rotation=40, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Metric Value")
    ax.set_title("Error Diagnosis: Best Model Per-label Metrics")
    ax.legend(frameon=False, ncol=3)
    save_fig(fig, ERROR_FIG_DIR / "error_diagnosis_best_model_per_label.png")


def plot_score_figures(score_metrics: pd.DataFrame) -> None:
    dims = list(score_metrics["score_dimension"].drop_duplicates())
    models = list(score_metrics["model"].drop_duplicates())
    x = np.arange(len(dims))
    width = 0.32
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    for idx, model in enumerate(models):
        values = [
            float(score_metrics[(score_metrics["score_dimension"] == dim) & (score_metrics["model"] == model)]["macro_f1"].iloc[0])
            for dim in dims
        ]
        ax.bar(x + (idx - 0.5) * width, values, width=width, label=model)
    ax.set_xticks(x)
    ax.set_xticklabels(dims, rotation=15)
    ax.set_ylim(0, 0.36)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Score Grading: Classification Macro-F1")
    ax.legend(frameon=False)
    save_fig(fig, SCORE_FIG_DIR / "score_grading_macro_f1_comparison.png")

    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    for idx, model in enumerate(models):
        values = [
            float(score_metrics[(score_metrics["score_dimension"] == dim) & (score_metrics["model"] == model)]["accuracy"].iloc[0])
            for dim in dims
        ]
        ax.bar(x + (idx - 0.5) * width, values, width=width, label=model)
    ax.set_xticks(x)
    ax.set_xticklabels(dims, rotation=15)
    ax.set_ylim(0, 0.48)
    ax.set_ylabel("Accuracy")
    ax.set_title("Score Grading: Classification Accuracy")
    ax.legend(frameon=False)
    save_fig(fig, SCORE_FIG_DIR / "score_grading_accuracy_comparison.png")

    err = pd.read_csv(SCORE_DIR / "score_grading_grade_error_summary.csv")
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    for idx, model in enumerate(models):
        subset = err[err["model"] == model]
        values = [float(subset[subset["score_dimension"] == dim]["within_one_grade_accuracy"].iloc[0]) for dim in dims]
        ax.bar(x + (idx - 0.5) * width, values, width=width, label=model)
    ax.set_xticks(x)
    ax.set_xticklabels(dims, rotation=15)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Within-one Grade Accuracy")
    ax.set_title("Score Grading: Within-one Grade Accuracy")
    ax.legend(frameon=False)
    save_fig(fig, SCORE_FIG_DIR / "score_grading_within_one_accuracy.png")


def plot_score_ordinal_figures(score_comparison: pd.DataFrame) -> None:
    simplified = build_score_simplified_comparison(score_comparison)
    dims = list(SCORE_DIMENSION_DISPLAY.keys())
    dim_labels = [SCORE_DIMENSION_DISPLAY.get(dim, dim) for dim in dims]
    groups = [display_name for _, _, display_name in SCORE_SIMPLIFIED_ORDER]
    colors = ["#3b6ea8", "#c77c2d", "#5e8c61", "#7a5aa6", "#6f7f8f"]
    x = np.arange(len(dims))
    width = 0.15

    fig, ax = plt.subplots(figsize=(10.6, 5.1))
    for idx, group_name in enumerate(groups):
        values = []
        for dim in dims:
            row = simplified[(simplified["score_dimension"] == dim) & (simplified["comparison_group"] == group_name)]
            values.append(float(row["qwk"].iloc[0]) if not row.empty else 0.0)
        ax.bar(x + (idx - 2) * width, values, width=width, color=colors[idx], label=group_name)
    ax.set_xticks(x)
    ax.set_xticklabels(dim_labels)
    ax.set_ylim(0, 0.36)
    ax.set_ylabel("Quadratic Weighted Kappa")
    ax.set_title("Score Grading: Simplified Model Comparison by Model")
    ax.legend(frameon=False, ncol=2)
    save_fig(fig, SCORE_FIG_DIR / "score_grading_simplified_model_comparison.png")

    best = score_comparison.sort_values(["score_dimension", "qwk", "mae"], ascending=[True, False, True]).groupby("score_dimension").head(1)
    dims = list(best["score_dimension"].drop_duplicates())
    dim_labels = [SCORE_DIMENSION_DISPLAY.get(dim, dim) for dim in dims]

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.bar(dim_labels, best["qwk"], color=colors[: len(dim_labels)])
    ax.set_ylim(0, 0.38)
    ax.set_ylabel("Quadratic Weighted Kappa")
    ax.set_title("Score Grading: Best Ordinal Agreement by Dimension")
    for idx, row in enumerate(best.itertuples()):
        label = f"{row.setting}\n{row.model}"
        ax.text(idx, row.qwk + 0.012, label, ha="center", va="bottom", fontsize=9)
    save_fig(fig, SCORE_FIG_DIR / "score_grading_best_qwk_by_dimension.png")

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.bar(dim_labels, best["mae"], color=colors[: len(dim_labels)])
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Mean Absolute Error")
    ax.set_title("Score Grading: Grade Error of Best Ordinal Models")
    save_fig(fig, SCORE_FIG_DIR / "score_grading_best_mae_by_dimension.png")

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.bar(dim_labels, best["within_one_grade_accuracy"], color=colors[: len(dim_labels)])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Within-one Grade Accuracy")
    ax.set_title("Score Grading: Tolerance Accuracy of Best Ordinal Models")
    save_fig(fig, SCORE_FIG_DIR / "score_grading_best_within_one_by_dimension.png")


def write_readmes(error_runs: pd.DataFrame, score_comparison: pd.DataFrame) -> None:
    best_error = error_runs.sort_values(["macro_f1", "micro_f1"], ascending=False).iloc[0]
    best_score = score_comparison.sort_values(["score_dimension", "qwk", "mae"], ascending=[True, False, True]).groupby("score_dimension").head(1)

    (BASE_DIR / "README_CN.md").write_text(
        """# 双任务分开绘图与结果说明

本目录将项目结果拆成两个独立任务：

1. `error_diagnosis/`：错误诊断，多标签分类任务，输出 10 类朗读错误。
2. `score_grading/`：三维评分，0-5 分有序等级预测任务，输出 accuracy、fluency/order、smoothness 三个等级。

评价选择：

- 错误诊断是多标签分类，主指标采用 Macro-F1，补充 Micro-F1 与弱标签平均 F1。
- 评分任务是有序等级预测，主指标采用 Quadratic Weighted Kappa（QWK），补充 MAE、RMSE、Exact Accuracy 与 ±1 Accuracy。

这样组织后，论文中可以先介绍错误诊断模型对比，再单独介绍评分等级预测模型对比，最后在系统层面说明两者共同构成教学辅助诊断输出。
""",
        encoding="utf-8",
    )

    (ERROR_DIR / "README_CN.md").write_text(
        f"""# 错误诊断任务绘图说明

任务定义：10 标签多标签分类任务。

评价方式：主指标使用 Macro-F1，以避免高频标签主导整体判断；Micro-F1 反映总体样本级表现；weak_avg_f1 单独观察 omission、substitution、long_pause、repetition 四类弱标签。

最佳当前方案：`{best_error['method']}`，Macro-F1 = `{best_error['macro_f1']:.4f}`，Micro-F1 = `{best_error['micro_f1']:.4f}`，弱标签平均 F1 = `{float(best_error['weak_avg_f1']):.4f}`。

## 数据文件

- `error_diagnosis_model_comparison.csv`：错误诊断完整模型对比数据。
- `error_diagnosis_simplified_model_comparison.csv`：论文主文推荐使用的简化模型对比数据。
- `error_diagnosis_feature_selection_comparison.csv`：输入特征选择对比数据。
- `error_diagnosis_classifier_selection_comparison.csv`：分类器选择对比数据。
- `error_diagnosis_prediction_model_metrics.csv`：已有逐样本预测文件中的模型性能汇总。
- `error_diagnosis_best_available_sample_predictions.csv`：当前可用最佳逐样本预测结果。
- `error_diagnosis_best_available_prediction_distribution.csv`：当前可用最佳模型的逐标签预测分布。
- `error_diagnosis_per_label_metrics.csv`：所有错误诊断模型逐标签 P/R/F1。
- `error_diagnosis_best_model_per_label.csv`：最佳错误诊断模型逐标签分析数据。

## 图像文件

- `figures/error_diagnosis_model_comparison.png`
- `figures/error_diagnosis_feature_selection.png`
- `figures/error_diagnosis_classifier_selection.png`
- `figures/error_diagnosis_sample_prediction_distribution.png`
- `figures/error_diagnosis_label_prediction_distribution.png`
- `figures/error_diagnosis_best_model_per_label.png`
""",
        encoding="utf-8",
    )

    lines = [
        "# 三维评分等级分类任务绘图说明",
        "",
        "任务定义：0-5 分有序等级预测任务，同时比较分类模型与回归模型。",
        "",
        "评价方式：主指标使用 Quadratic Weighted Kappa（QWK），因为它能体现 0-5 等级之间的有序距离；MAE/RMSE 用于解释平均偏差；Exact Accuracy 和 ±1 Accuracy 用于说明模型在实际评分容忍范围内的可用性。",
        "",
        "各评分维度当前最佳模型（按 QWK 优先、MAE 次序选择）：",
        "",
    ]
    for _, row in best_score.iterrows():
        lines.append(
            f"- `{row['score_dimension']}`：`{row['setting']}/{row['model']}`，QWK = `{row['qwk']:.4f}`，MAE = `{row['mae']:.4f}`，±1 Accuracy = `{row['within_one_grade_accuracy']:.4f}`。"
        )
    lines.extend(
        [
            "",
            "## 数据文件",
            "",
            "- `score_grading_classification_model_comparison.csv`：评分等级分类模型对比数据。",
            "- `score_grading_ordinal_model_comparison.csv`：分类与回归模型统一后的有序评分对比数据。",
            "- `score_grading_simplified_model_comparison.csv`：论文主文推荐使用的简化模型对比数据，保留 Logistic Regression、Random Forest、Ridge、RF Regressor、ExtraTrees Regressor 等具体模型。",
            "- `score_grading_best_model_by_dimension.csv`：每个评分维度的最佳有序预测模型。",
            "- `score_grading_confusion_matrix_long.csv`：评分等级混淆矩阵长表，包含 classification/regression/optimized_regression。",
            "- `score_grading_grade_error_summary.csv`：等级误差摘要，包含 Exact Accuracy 与 ±1 Accuracy。",
            "",
            "## 图像文件",
            "",
            "- `figures/score_grading_best_qwk_by_dimension.png`",
            "- `figures/score_grading_simplified_model_comparison.png`",
            "- `figures/score_grading_best_mae_by_dimension.png`",
            "- `figures/score_grading_best_within_one_by_dimension.png`",
            "- `figures/score_grading_macro_f1_comparison.png`：仅保留作为分类模型补充图。",
            "- `figures/score_grading_accuracy_comparison.png`：仅保留作为分类模型补充图。",
        ]
    )
    (SCORE_DIR / "README_CN.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    configure_plot()
    error_runs, _, score_metrics, score_comparison = save_task_data()
    plot_error_figures(error_runs)
    plot_score_figures(score_metrics)
    plot_score_ordinal_figures(score_comparison)
    write_readmes(error_runs, score_comparison)
    print(f"two-task outputs saved to: {BASE_DIR}")


if __name__ == "__main__":
    main()
