"""Render the supplied OVO test-set row-normalized confusion matrix.

The percentages are the OVO results provided for the paper. Class supports are
read from the official test evaluation because they are common to all models.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "results/runs/calms21_official_test_evaluation"
METRICS_PATH = RUN / "svm/metrics.json"
OUTPUT_PATH = (
    ROOT
    / "final_report/Figures/"
    / "svm_ovo_spatial_motion_treba_confusion_matrix_normalized.png"
)
LABELS = ["attack", "investigation", "mount", "other"]
PERCENTAGES = np.array(
    [
        [82.9, 10.7, 5.6, 0.7],
        [10.0, 81.7, 5.0, 3.3],
        [4.1, 2.7, 92.7, 0.5],
        [1.4, 8.4, 1.1, 89.1],
    ],
    dtype=float,
)

metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
supports = [metrics["per_class"][label]["support"] for label in LABELS]
normalized = pd.DataFrame(PERCENTAGES / 100.0, index=LABELS, columns=LABELS)
normalized.to_csv(RUN / "ovo_reported_normalized_confusion_matrix.csv", float_format="%.6f")

fig, ax = plt.subplots(figsize=(10.88, 8.56))
image = ax.imshow(normalized.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="equal")
ax.set_xticks(
    range(len(LABELS)),
    labels=LABELS,
    rotation=35,
    ha="right",
    rotation_mode="anchor",
)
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
            f"{PERCENTAGES[row, column]:.1f}%",
            ha="center",
            va="center",
            color="white" if value >= 0.55 else "#202020",
            fontsize=16,
        )

for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(1.5)

colorbar = fig.colorbar(
    image,
    ax=ax,
    fraction=0.046,
    pad=0.05,
    ticks=np.linspace(0, 1, 6),
)
colorbar.ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
colorbar.set_label("Fraction of true category", fontsize=17, labelpad=15)
colorbar.ax.tick_params(labelsize=15)
fig.subplots_adjust(left=0.245, right=0.88, bottom=0.23, top=0.95)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_PATH, dpi=100, facecolor="white")
plt.close(fig)
print(f"Saved normalized OVO test confusion matrix to {OUTPUT_PATH}")
