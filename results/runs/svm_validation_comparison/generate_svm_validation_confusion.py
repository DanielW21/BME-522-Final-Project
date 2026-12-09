"""Generate the row-normalized SVM validation confusion matrix for the paper."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "results/runs/svm_validation_comparison/runs/svm_spatial_motion_treba_pca"
COUNTS_PATH = RUN / "confusion_matrix.csv"
METRICS_PATH = RUN / "metrics.json"
LABELS = ["attack", "investigation", "mount", "other"]


counts = pd.read_csv(COUNTS_PATH, index_col=0).loc[LABELS, LABELS]
metrics = json.loads(METRICS_PATH.read_text())
supports = counts.sum(axis=1).to_numpy()
expected_supports = np.array(
    [metrics["per_class"][label]["support"] for label in LABELS]
)
if not np.array_equal(supports, expected_supports):
    raise ValueError(f"Confusion-matrix supports {supports} do not match metrics {expected_supports}")

normalized = counts.div(counts.sum(axis=1), axis=0)
normalized.to_csv(RUN / "normalized_confusion_matrix.csv", float_format="%.6f")

fig, ax = plt.subplots(figsize=(10.88, 8.56))
image = ax.imshow(normalized.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="equal")
ax.set_xticks(range(len(LABELS)), labels=LABELS, rotation=35, ha="right", rotation_mode="anchor")
ax.set_yticks(
    range(len(LABELS)),
    labels=[f"{label}\n(n={support})" for label, support in zip(LABELS, supports)],
)
ax.set_xlabel("Predicted behavior", fontsize=18, labelpad=18)
ax.set_ylabel("True behavior (support)", fontsize=18, labelpad=18)
ax.tick_params(axis="both", labelsize=16)

for row in range(len(LABELS)):
    for column in range(len(LABELS)):
        value = normalized.iat[row, column]
        ax.text(
            column,
            row,
            f"{value:.1%}",
            ha="center",
            va="center",
            color="white" if value >= 0.55 else "#202020",
            fontsize=16,
        )

for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(1.5)

colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.05, ticks=np.linspace(0, 1, 6))
colorbar.ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
colorbar.set_label("Fraction of true category", fontsize=17, labelpad=15)
colorbar.ax.tick_params(labelsize=15)
fig.subplots_adjust(left=0.245, right=0.88, bottom=0.23, top=0.95)

output_paths = [
    RUN / "figures/confusion_matrix_normalized.png",
    ROOT / "final_report/Figures/svm_spatial_motion_treba_pca_confusion_matrix_normalized.png",
    ROOT / "final_report/BME_522_Project/Figures/svm_spatial_motion_treba_pca_confusion_matrix_normalized.png",
]
for output_path in output_paths:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=100, facecolor="white")

plt.close(fig)
print(f"Validation split: {metrics['validation_videos']} videos, {metrics['validation_frames']:,} frames")
print(f"Macro-F1: {metrics['macro_f1']:.3f}; normalized matrix saved to:")
for output_path in output_paths:
    print(output_path)
