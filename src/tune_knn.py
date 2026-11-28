"""Tune k-NN with grouped k-fold cross-validation on the training videos only.

The validation videos in the split manifest are never loaded into the search,
so they stay untouched for the final model comparison in run_experiment.py.

Run from the repository root:
    python -m src.tune_knn --feature-set spatial
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier

from src.data.ingest import ensure_split_manifest, load_development_data
from src.data.preprocessing import LABEL_NAMES
from src.features.treba_pca import pca_treba_block
from src.models.build import build_model


K_VALUES = [1, 3, 5, 7, 11, 15, 21, 31, 51, 75, 101]
WEIGHTS = ["uniform", "distance"]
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
    return data["X_train"], data["y_train"], data["train_groups"], data["feature_names"]


def vote(neighbour_labels, neighbour_distances, k, weights):
    """Predict one label per row from its k nearest neighbours.

    Matches scikit-learn's KNeighborsClassifier: distance weights are
    1/distance, and a neighbour at distance 0 takes the whole vote.
    """
    labels = neighbour_labels[:, :k]
    if weights == "uniform":
        vote_weights = np.ones(labels.shape)
    else:
        distances = neighbour_distances[:, :k]
        with np.errstate(divide="ignore"):
            vote_weights = 1.0 / distances
        exact = distances == 0
        has_exact = exact.any(axis=1)
        vote_weights[has_exact] = exact[has_exact].astype(float)

    totals = np.zeros((len(labels), len(LABELS)))
    for column, label in enumerate(LABELS):
        totals[:, column] = (vote_weights * (labels == label)).sum(axis=1)
    return np.asarray(LABELS)[totals.argmax(axis=1)]


def run_fold(X_fit, y_fit, X_score, y_score, config, fold):
    """Search once for the largest k, then score every k and weighting."""
    model = build_model(
        "knn",
        {"n_neighbors": max(K_VALUES), "weights": "uniform", "n_jobs": -1},
        config["preprocessing"],
        config["project"]["random_seed"],
    )
    model.fit(X_fit, y_fit)  # imputer and scaler learn from the fitting folds only

    preprocess = model[:-1]
    knn = model[-1]
    distances, indices = knn.kneighbors(
        preprocess.transform(X_score), n_neighbors=max(K_VALUES)
    )
    neighbour_labels = np.asarray(y_fit)[indices]

    if fold == 0:
        check_against_sklearn(model, X_fit, y_fit, X_score, neighbour_labels, distances)

    rows = []
    for k in K_VALUES:
        for weights in WEIGHTS:
            predictions = vote(neighbour_labels, distances, k, weights)
            per_class_f1 = f1_score(
                y_score, predictions, labels=LABELS, average=None, zero_division=0
            )
            row = {
                "fold": fold,
                "k": k,
                "weights": weights,
                "macro_f1": float(per_class_f1.mean()),
            }
            for label, f1 in zip(LABELS, per_class_f1):
                row[f"{LABEL_NAMES[label]}_f1"] = float(f1)
            rows.append(row)
    return rows


def check_against_sklearn(model, X_fit, y_fit, X_score, neighbour_labels, distances):
    """Sanity check: our vote must agree with scikit-learn's own predictions."""
    preprocess = model[:-1]
    fit_scaled = preprocess.transform(X_fit)
    sample = slice(0, min(2000, len(X_score)))
    score_scaled = preprocess.transform(X_score[sample])
    for weights in WEIGHTS:
        reference = KNeighborsClassifier(n_neighbors=15, weights=weights, n_jobs=-1)
        expected = reference.fit(fit_scaled, y_fit).predict(score_scaled)
        ours = vote(neighbour_labels[sample], distances[sample], 15, weights)
        agreement = (expected == ours).mean()
        print(f"  Sanity check (k=15, {weights}): {agreement:.2%} agreement with scikit-learn")
        if agreement < 0.999:
            raise RuntimeError("Custom voting disagrees with scikit-learn; stop and investigate.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feature-set",
        required=True,
        choices=["spatial", "spatial_motion", "spatial_motion_treba", "spatial_motion_treba_pca"],
    )
    parser.add_argument("--config", type=Path, default=Path("src/configs/config.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/tuning/knn"))
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    X, y, groups, _ = load_training_videos(config, args.feature_set)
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
            f"attack frames = {counts[0]}"
        )
        rows += run_fold(X_fit, y[fit_rows], X_score, y[score_rows], config, fold)

    results = pd.DataFrame(rows)
    summary = (
        results.groupby(["k", "weights"])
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

    print("\nTop 5 settings (mean over folds):")
    print(summary.head(5).to_string(index=False, float_format="%.3f"))
    best = summary.iloc[0]
    print(f"\nBest: k={int(best.k)}, weights={best.weights}, macro-F1={best.macro_f1_mean:.3f}")


if __name__ == "__main__":
    main()