"""Tune the random forest with grouped k-fold cross-validation on the training videos only.

The validation videos in the split manifest are never used to score a setting,
so they stay untouched for the final model comparison in run_experiment.py.

Run from the repository root:
    python -m src.tune_rf --feature-set spatial
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from src.data.ingest import ensure_split_manifest, load_development_data
from src.data.preprocessing import LABEL_NAMES
from src.features.treba_pca import pca_treba_block
from src.models.build import build_model


MAX_DEPTHS = [10, 20, None]  # None = no depth limit
MIN_SAMPLES_LEAVES = [1, 5, 20]
TUNING_TREES = 100  # fewer trees than the final run, to keep the search fast
N_FOLDS = 5
LABELS = list(LABEL_NAMES)  # [0, 1, 2, 3] = attack, investigation, mount, other


def load_training_videos(config, feature_set):
    """Load only the training split, keeping the frame-to-video group IDs."""
    project = config["project"]
    ensure_split_manifest(
        project["training_json"],
        project["split_manifest"],
        project["random_seed"],
        project["validation_split"],
        project["split_candidates"],
    )
    source_feature_set = (
        "spatial_motion_treba"
        if feature_set == "spatial_motion_treba_pca"
        else feature_set
    )
    feature_json = (
        project["features_json"]
        if source_feature_set == "spatial_motion_treba"
        else None
    )
    data = load_development_data(
        project["training_json"],
        project["split_manifest"],
        source_feature_set,
        feature_json,
    )
    return data["X_train"], data["y_train"], data["train_groups"]


def run_fold(X_fit, y_fit, X_score, y_score, config, fold):
    """Train and score one forest per setting on a single fold."""
    rows = []
    for max_depth in MAX_DEPTHS:
        for min_samples_leaf in MIN_SAMPLES_LEAVES:
            parameters = dict(config["model_params"]["random_forest"])
            parameters["n_estimators"] = TUNING_TREES
            parameters["max_depth"] = max_depth
            parameters["min_samples_leaf"] = min_samples_leaf

            start = time.time()
            model = build_model(
                "random_forest",
                parameters,
                config["preprocessing"],
                config["project"]["random_seed"],
            )
            model.fit(X_fit, y_fit)  # imputer learns from the fitting folds only
            predictions = model.predict(X_score)

            per_class_f1 = f1_score(
                y_score, predictions, labels=LABELS, average=None, zero_division=0
            )
            row = {
                "fold": fold,
                "max_depth": str(max_depth),
                "min_samples_leaf": min_samples_leaf,
                "macro_f1": float(per_class_f1.mean()),
            }
            for label, f1 in zip(LABELS, per_class_f1):
                row[f"{LABEL_NAMES[label]}_f1"] = float(f1)
            rows.append(row)
            print(
                f"  max_depth={max_depth}, min_samples_leaf={min_samples_leaf}: "
                f"macro-F1 {row['macro_f1']:.3f} ({time.time() - start:.0f}s)",
                flush=True,
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feature-set",
        required=True,
        choices=["spatial", "spatial_motion", "spatial_motion_treba", "spatial_motion_treba_pca"],
    )
    parser.add_argument("--config", type=Path, default=Path("src/configs/config.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/tuning/random_forest"))
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    X, y, groups = load_training_videos(config, args.feature_set)
    note = " (TREBA reduced by PCA inside each fold)" if args.feature_set.endswith("_pca") else ""
    print(f"Training videos: {len(np.unique(groups))}, frames: {len(y)}, features loaded: {X.shape[1]}{note}")

    folds = StratifiedGroupKFold(
        n_splits=N_FOLDS, shuffle=True, random_state=config["project"]["random_seed"]
    )
    rows = []
    for fold, (fit_rows, score_rows) in enumerate(folds.split(X, y, groups)):
        X_fit, X_score = X[fit_rows], X[score_rows]
        if args.feature_set == "spatial_motion_treba_pca":
            # Refit PCA inside each fold so the scoring videos never shape it.
            fold_data = {
                "X_train": X_fit,
                "X_validation": X_score,
                "feature_names": [f"f{i}" for i in range(X.shape[1])],
            }
            fold_data, _ = pca_treba_block(
                fold_data,
                **config["treba_feature_params"],
                imputation=config["preprocessing"]["imputation"],
            )
            X_fit, X_score = fold_data["X_train"], fold_data["X_validation"]

        counts = np.bincount(y[score_rows], minlength=len(LABELS))
        print(
            f"Fold {fold + 1}/{N_FOLDS}: {len(np.unique(groups[score_rows]))} scoring videos, "
            f"attack frames = {counts[0]}",
            flush=True,
        )
        rows += run_fold(X_fit, y[fit_rows], X_score, y[score_rows], config, fold)

    results = pd.DataFrame(rows)
    summary = (
        results.groupby(["max_depth", "min_samples_leaf"])
        .agg(
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            attack_f1_mean=("attack_f1", "mean"),
        )
        .reset_index()
        .sort_values("macro_f1_mean", ascending=False)
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / f"{args.feature_set}_folds.csv", index=False)
    summary.to_csv(args.output_dir / f"{args.feature_set}_summary.csv", index=False)

    print("\nAll settings (mean over folds):")
    print(summary.to_string(index=False, float_format="%.3f"))
    best = summary.iloc[0]
    print(
        f"\nBest: max_depth={best.max_depth}, min_samples_leaf={int(best.min_samples_leaf)}, "
        f"macro-F1={best.macro_f1_mean:.3f}"
    )


if __name__ == "__main__":
    main()