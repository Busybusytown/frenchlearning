from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "visualization_en" / "origin_data" / "origin_dataset_feature_score_correlation_long.csv"
OUT_DIR = ROOT / "visualization_en" / "processed_origin_examples" / "feature_score_correlation_bars"
FIG_DIR = OUT_DIR / "figures"
EXPORT_DPI = 1200

SCORE_LABELS = {
    "accuracy_score": "Accuracy score",
    "fluency_order_score": "Fluency/order score",
    "smoothness_score": "Smoothness score",
}

POSITIVE_COLOR = "#2f6f9f"
NEGATIVE_COLOR = "#b65d4f"
EDGE_COLOR = "#1f1f1f"


def configure_plot() -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.dpi": 180,
            "savefig.dpi": EXPORT_DPI,
            "axes.grid": False,
            "axes.linewidth": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def prettify_feature(name: str) -> str:
    replacements = {
        "ref": "reference",
        "hyp": "hypothesis",
        "wer": "WER",
        "cer": "CER",
        "rms": "RMS",
        "sec": "s",
    }
    tokens = []
    for token in name.split("_"):
        tokens.append(replacements.get(token, token))
    return " ".join(tokens)


def close_axes(ax: plt.Axes) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.9)
        spine.set_color(EDGE_COLOR)
    ax.tick_params(axis="both", direction="out", length=3.5, width=0.8, color=EDGE_COLOR)
    ax.xaxis.grid(True, color="#d0d0d0", linewidth=0.55, alpha=0.8)
    ax.set_axisbelow(True)


def save_figure(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=EXPORT_DPI, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_dimension(df: pd.DataFrame, score_dimension: str) -> None:
    focus = df[df["score_dimension"] == score_dimension].copy()
    focus["feature_display"] = focus["feature"].map(prettify_feature)
    focus = focus.sort_values("pearson_r", ascending=True)

    colors = [NEGATIVE_COLOR if value < 0 else POSITIVE_COLOR for value in focus["pearson_r"]]
    y = np.arange(len(focus))

    fig, ax = plt.subplots(figsize=(7.4, 5.8))
    ax.barh(y, focus["pearson_r"], color=colors, edgecolor=EDGE_COLOR, linewidth=0.35, height=0.68)
    ax.axvline(0, color=EDGE_COLOR, linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(focus["feature_display"])
    ax.set_xlim(-0.32, 0.32)
    ax.set_xlabel("Pearson correlation coefficient (r)")
    ax.set_ylabel("Feature")
    ax.set_title(f"Feature correlations with {SCORE_LABELS.get(score_dimension, score_dimension)}")
    close_axes(ax)

    for yi, value in zip(y, focus["pearson_r"]):
        offset = 0.010 if value >= 0 else -0.010
        ha = "left" if value >= 0 else "right"
        ax.text(value + offset, yi, f"{value:.3f}", va="center", ha=ha, fontsize=8)

    save_figure(fig, f"pearson_correlation_{score_dimension}_all_features")


def plot_faceted_overview(df: pd.DataFrame) -> None:
    matrix = df.pivot(index="feature", columns="score_dimension", values="pearson_r")
    ordered_features = matrix.abs().max(axis=1).sort_values(ascending=True).index
    dims = [dim for dim in SCORE_LABELS if dim in matrix.columns]
    y = np.arange(len(ordered_features))

    fig, axes = plt.subplots(1, len(dims), figsize=(10.8, 5.8), sharey=True)
    if len(dims) == 1:
        axes = [axes]

    for ax, dim in zip(axes, dims):
        values = matrix.loc[ordered_features, dim]
        colors = [NEGATIVE_COLOR if value < 0 else POSITIVE_COLOR for value in values]
        ax.barh(y, values, color=colors, edgecolor=EDGE_COLOR, linewidth=0.3, height=0.68)
        ax.axvline(0, color=EDGE_COLOR, linewidth=0.9)
        ax.set_xlim(-0.32, 0.32)
        ax.set_title(SCORE_LABELS.get(dim, dim))
        ax.set_xlabel("Pearson r")
        ax.set_yticks(y)
        close_axes(ax)

    axes[0].set_yticklabels([prettify_feature(feature) for feature in ordered_features])
    axes[0].set_ylabel("Feature")
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)

    fig.suptitle("Feature-score Pearson correlations", y=1.02, fontsize=13)
    save_figure(fig, "pearson_correlation_all_score_dimensions")


def write_readme(df: pd.DataFrame) -> None:
    dims = [dim for dim in SCORE_LABELS if dim in set(df["score_dimension"])]
    lines = [
        "# Feature-score Pearson correlation bars",
        "",
        "This folder contains journal-style Pearson correlation bar plots generated from",
        "`visualization_en/origin_data/origin_dataset_feature_score_correlation_long.csv`.",
        "",
        "Generated figures:",
    ]
    for dim in dims:
        lines.append(f"- `figures/pearson_correlation_{dim}_all_features.png` / `.pdf`")
    lines.append("- `figures/pearson_correlation_all_score_dimensions.png` / `.pdf`")
    lines.extend(
        [
            "",
            "Plot style: horizontal bars, positive and negative correlations separated by color,",
            "closed axes borders, zero reference line, light x-axis grid, and high-DPI export.",
        ]
    )
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_plot()
    df = pd.read_csv(DATA_PATH)
    df.to_csv(OUT_DIR / "feature_score_correlation_source.csv", index=False, encoding="utf-8-sig")
    for score_dimension in [dim for dim in SCORE_LABELS if dim in set(df["score_dimension"])]:
        plot_dimension(df, score_dimension)
    plot_faceted_overview(df)
    write_readme(df)
    print(f"feature-score Pearson correlation figures saved to: {FIG_DIR}")


if __name__ == "__main__":
    main()
