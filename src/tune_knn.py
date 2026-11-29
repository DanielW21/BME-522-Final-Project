"""Tune k-NN on the 56 training videos with grouped cross-validation."""

from datetime import datetime
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score

from src.data.ingest import ensure_split_manifest, load_development_data
from src.data.preprocessing import LABEL_NAMES
from src.data.splitting import stratified_group_folds
from src.features import FEATURE_SETS
from src.features.treba_pca import pca_treba_block
from src.models.build import build_model


CONFIG_PATH = Path("src/configs/config.yaml")
LABELS = list(LABEL_NAMES)


def vote(neighbour_labels, neighbour_distances, k, weights):
    labels = neighbour_labels[:, :k]
    if weights == "uniform":
        vote_weights = np.ones(labels.shape)
    else:
        distances = neighbour_distances[:, :k]
        with np.errstate(divide="ignore"):
            vote_weights = 1.0 / distances
        exact = distances == 0
        if exact.any(axis=1).any():
            has_exact = exact.any(axis=1)
            vote_weights[has_exact] = exact[has_exact].astype(float)

    totals = np.zeros((len(labels), len(LABELS)))
    for column, label in enumerate(LABELS):
        totals[:, column] = (vote_weights * (labels == label)).sum(axis=1)
    return np.asarray(LABELS)[totals.argmax(axis=1)]


def score_feature_set(data, feature_set, config, folds):
    source_feature_set = (
        "spatial_motion_treba"
        if feature_set == "spatial_motion_treba_pca"
        else feature_set
    )
    feature_width = len(FEATURE_SETS[source_feature_set])
    X = data["X_train"][:, :feature_width]
    y = data["y_train"]
    groups = data["train_groups"]
    k_values = config["cross_validation"]["knn_tuning"]["k_values"]
    weights = config["cross_validation"]["knn_tuning"]["weights"]
    max_k = max(k_values)
    rows = []

    for fold, (fit_rows, score_rows) in enumerate(folds, start=1):
        X_fit = X[fit_rows]
        X_score = X[score_rows]
        y_fit = y[fit_rows]
        y_score = y[score_rows]

        if feature_set == "spatial_motion_treba_pca":
            fold_data = {
                "X_train": X_fit,
                "X_validation": X_score,
                "feature_names": data["feature_names"][:feature_width],
            }
            fold_data, _ = pca_treba_block(
                fold_data,
                **config["treba_feature_params"],
                imputation=config["preprocessing"]["imputation"],
            )
            X_fit = fold_data["X_train"]
            X_score = fold_data["X_validation"]

        parameters = dict(config["model_params"]["knn"])
        parameters["n_neighbors"] = max_k
        parameters["weights"] = "uniform"
        model = build_model(
            "knn",
            parameters,
            config["preprocessing"],
            config["project"]["random_seed"],
        )
        model.fit(X_fit, y_fit)
        distances, indices = model.kneighbors(X_score, n_neighbors=max_k)
        neighbour_labels = y_fit[indices]
        support = np.bincount(y_score, minlength=len(LABELS))

        for k in k_values:
            for weight in weights:
                predictions = vote(neighbour_labels, distances, k, weight)
                class_f1 = f1_score(
                    y_score,
                    predictions,
                    labels=LABELS,
                    average=None,
                    zero_division=0,
                )
                row = {
                    "feature_set": feature_set,
                    "fold": fold,
                    "scoring_videos": len(np.unique(groups[score_rows])),
                    "k": k,
                    "weights": weight,
                    "macro_f1": float(class_f1.mean()),
                }
                for label, score in zip(LABELS, class_f1):
                    row[f"{LABEL_NAMES[label]}_f1"] = float(score)
                    row[f"support_{LABEL_NAMES[label]}"] = int(support[label])
                rows.append(row)

    return pd.DataFrame(rows)


def main():
    config = yaml.safe_load(CONFIG_PATH.read_text())
    project = config["project"]
    ensure_split_manifest(
        project["training_json"],
        project["split_manifest"],
        project["random_seed"],
        project["validation_split"],
        project["split_candidates"],
    )

    data = load_development_data(
        project["training_json"],
        project["split_manifest"],
        "spatial_motion_treba",
        project["features_json"],
        split_names=("train",),
    )
    folds = stratified_group_folds(
        data["y_train"],
        data["train_groups"],
        config["cross_validation"]["k_folds"],
        config["cross_validation"]["random_seed"],
    )

    run_name = f"{config['run']['name']}_knn_tuning"
    run_dir = Path(project["runs_dir"]) / run_name
    base_run_dir = run_dir
    suffix = 1
    while run_dir.exists():
        run_dir = base_run_dir.with_name(f"{base_run_dir.name} ({suffix})")
        suffix += 1
    run_dir.mkdir(parents=True)
    shutil.copyfile(CONFIG_PATH, run_dir / "config.yaml")
    (run_dir / "date.txt").write_text(
        datetime.now().astimezone().isoformat(timespec="seconds") + "\n"
    )

    all_results = []
    best_rows = []
    for feature_set, enabled in config["run"]["feature_sets"].items():
        if not enabled:
            continue
        results = score_feature_set(data, feature_set, config, folds)
        summary = (
            results.groupby(["k", "weights"])
            .agg(
                macro_f1_mean=("macro_f1", "mean"),
                macro_f1_std=("macro_f1", "std"),
                attack_f1_mean=("attack_f1", "mean"),
                investigation_f1_mean=("investigation_f1", "mean"),
                mount_f1_mean=("mount_f1", "mean"),
                other_f1_mean=("other_f1", "mean"),
            )
            .reset_index()
            .sort_values("macro_f1_mean", ascending=False)
        )
        results.to_csv(run_dir / f"{feature_set}_folds.csv", index=False)
        summary.to_csv(run_dir / f"{feature_set}_summary.csv", index=False)
        best = summary.iloc[0]
        best_rows.append({
            "feature_set": feature_set,
            "best_k": int(best["k"]),
            "best_weights": best["weights"],
            "best_macro_f1_mean": best["macro_f1_mean"],
            "best_macro_f1_std": best["macro_f1_std"],
            "k21_uniform_macro_f1_mean": summary.loc[
                (summary["k"] == 21) & (summary["weights"] == "uniform"),
                "macro_f1_mean",
            ].iloc[0],
        })
        all_results.append(results)

    pd.concat(all_results, ignore_index=True).to_csv(
        run_dir / "fold_results.csv", index=False
    )
    pd.DataFrame(best_rows).to_csv(run_dir / "comparison.csv", index=False)


if __name__ == "__main__":
    main()
