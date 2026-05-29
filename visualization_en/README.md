# Visualization Asset Summary

- Source dataset: `training_dataset.csv`
- Samples: 200
- Speakers: 54
- Error labels: 10
- Score dimensions: 3

Generated outputs:

- `origin_data/`: CSV files designed for Origin plotting.
- `origin_plot_examples/`: Python-rendered reference plots for Origin reproduction.
- `python_figures/`: matrix heatmaps generated directly with Python.

Major figure families:

- Raw dataset analysis: label distribution, score distribution, speaker/text profiles, feature-score correlations.
- Classifier comparison: macro/micro F1, weak-label F1, per-label precision/recall/F1.
- Prediction analysis: label-level TP/FP/FN/TN, score-regression MAE/RMSE/residuals.
- Weak candidate analysis: risk summaries, top-risk samples, risk-bin histograms.
- Python-only heatmaps: label co-occurrence, conditional co-occurrence, model-by-label F1, feature-score correlation.

Recommended run command:

```powershell
& 'C:\Users\admin\miniconda3\envs\french_12.6\python.exe' visualization_en\scripts\generate_visualization_assets.py
```

All labels and figure text are written in English for paper/report use.