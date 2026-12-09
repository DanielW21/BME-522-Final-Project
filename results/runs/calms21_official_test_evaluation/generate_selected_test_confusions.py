"""Render comparable row-normalized confusion matrices for the paper models."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "results/runs/calms21_official_test_evaluation"
FIGURES = ROOT / "final_report/Figures"
LABELS = ["attack", "investigation", "mount", "other"]

MODELS = {
    "majority": "cm_test_majority.png",
    "knn": "cm_test_knn.png",
    "svm": "cm_test_svm_ovr.png",
    "mlp": "cm_test_mlp.png",
    "random_forest": "cm_test_rf.png",
}


def render(matrix, supports, output_path, displayed_values=None):
    fig, ax = plt.subplots(figsize=(10.88, 8.56))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="equal")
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
    ax.set_ylabel("True behavior (support)", fontsize=18, labelpad=15)
    ax.tick_params(axis="both", labelsize=16)

    for row in range(len(LABELS)):
        for column in range(len(LABELS)):
            value = matrix[row, column]
            shown = value if displayed_values is None else displayed_values[row, column]
            ax.text(
                column,
                row,
                f"{shown:.1%}",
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
    fig.savefig(output_path, dpi=100, facecolor="white")
    plt.close(fig)


reference_metrics = json.loads((RUN / "svm/metrics.json").read_text(encoding="utf-8"))
shared_supports = [reference_metrics["per_class"][label]["support"] for label in LABELS]

for model, filename in MODELS.items():
    model_dir = RUN / model
    counts = pd.read_csv(model_dir / "confusion_matrix.csv", index_col=0).loc[LABELS, LABELS]
    supports = counts.sum(axis=1).astype(int).tolist()
    if supports != shared_supports:
        raise ValueError(f"{model} support counts do not match the official test split")
    normalized = counts.div(counts.sum(axis=1), axis=0).to_numpy()
    render(normalized, supports, FIGURES / filename)

ovo_percentages = pd.read_csv(
    RUN / "ovo_reported_normalized_confusion_matrix.csv", index_col=0
).loc[LABELS, LABELS].to_numpy()
render(
    ovo_percentages,
    shared_supports,
    FIGURES / "cm_test_svm_ovo.png",
    displayed_values=ovo_percentages,
)

print(f"Saved six official-test confusion matrices to {FIGURES}")
