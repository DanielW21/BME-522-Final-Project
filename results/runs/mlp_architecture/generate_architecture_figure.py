"""Plot validation macro-F1 for the saved MLP architecture comparison."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
RUN_DIR = ROOT / "results/runs/mlp_architecture_checks_2026-11-27"
scores = pd.read_csv(RUN_DIR / "comparison.csv").set_index("architecture")["macro_f1"]

architectures = [
    ("single_64", "Single 64*"),
    ("baseline_64_32", "64–32"),
    ("deep_64_32_16", "64–32–16"),
    ("wide_128_64", "128–64"),
]
labels = [label for _, label in architectures]
values = np.array([scores[key] for key, _ in architectures])
colors = ["#1f5aa6"] + ["#a7cbe3"] * (len(values) - 1)

fig, ax = plt.subplots(figsize=(6.5, 3.6))
positions = np.arange(len(values))
ax.barh(positions, values, color=colors, height=0.62)
ax.set_yticks(positions, labels=labels)
ax.invert_yaxis()
ax.set_xlim(0, 0.96)
ax.set_xticks(np.arange(0, 1.0, 0.1))
ax.set_xlabel("Validation macro-F1", fontsize=16, labelpad=10)
ax.tick_params(axis="both", labelsize=16)
ax.set_axisbelow(True)
ax.xaxis.grid(True, color="#d7dce2", linewidth=0.8)
ax.yaxis.grid(False)

for position, value in zip(positions, values):
    ax.text(value + 0.008, position, f"{value:.3f}", va="center", ha="left", fontsize=15)

for spine in ("top", "right", "left"):
    ax.spines[spine].set_visible(False)
ax.spines["bottom"].set_color("#8b9299")
fig.subplots_adjust(left=0.24, right=0.86, bottom=0.22, top=0.96)

output_paths = [
    RUN_DIR / "figures/mlp_architecture_validation_macro_f1.png",
    ROOT / "final_report/Figures/mlp_architecture_validation_macro_f1.png",
    ROOT / "final_report/BME_522_Project/Figures/mlp_architecture_validation_macro_f1.png",
]
for output_path in output_paths:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, facecolor="white")

plt.close(fig)
for key, label in architectures:
    print(f"{label}: {scores[key]:.3f}")
