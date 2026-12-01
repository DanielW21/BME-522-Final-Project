"""Tune random-forest settings using the shared seeded grouped folds."""

from datetime import datetime
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import yaml

from src.data.ingest import ensure_split_manifest, load_development_data
from src.data.preprocessing import LABEL_NAMES
from src.data.splitting import stratified_group_folds
from src.evaluation.metrics import compute_classification_metrics
from src.features.treba_pca import pca_treba_block
from src.models.build import build_model


CONFIG_PATH = Path("src/configs/config.yaml")
LABELS = list(LABEL_NAMES)


def load_training_data(config, feature_set):
    project = config["project"]
    source_feature_set = (
        "spatial_motion_treba"
        if feature_set == "spatial_motion_treba_pca"
        else feature_set
    )
    feature_json = (
        project["features_json"]
        if source_feature_set in ("treba", "spatial_motion_treba")
        else None
    )
    return load_development_data(
        project["training_json"],
        project["split_manifest"],
        source_feature_set,
        feature_json,
        split_names=("train",),
    )


def score_feature_set(data, feature_set, config, folds):
    y = data["y_train"]
    groups = data["train_groups"]
    grid = config["cross_validation"]["random_forest_tuning"]
    rows = []

    for fold, (fit_rows, score_rows) in enumerate(folds, start=1):
        X_fit = data["X_train"][fit_rows]
        X_score = data["X_train"][score_rows]
        y_fit = y[fit_rows]
        y_score = y[score_rows]

        if feature_set == "spatial_motion_treba_pca":
            fold_data = {
                "X_train": X_fit,
                "X_validation": X_score,
                "feature_names": data["feature_names"],
            }
            fold_data, _ = pca_treba_block(
                fold_data,
                **config["treba_feature_params"],
                imputation=config["preprocessing"]["imputation"],
            )
            X_fit = fold_data["X_train"]
            X_score = fold_data["X_validation"]

        for max_depth in grid["max_depths"]:
            for min_samples_leaf in grid["min_samples_leaf"]:
                parameters = dict(config["model_params"]["random_forest"])
                parameters["n_estimators"] = grid["n_estimators"]
                parameters["max_depth"] = max_depth
                parameters["min_samples_leaf"] = min_samples_leaf

                model = build_model(
                    "random_forest",
                    parameters,
                    config["preprocessing"],
                    config["project"]["random_seed"],
                )
                model.fit(X_fit, y_fit)
                predictions = model.predict(X_score)
                metrics = compute_classification_metrics(
                    y_score,
                    predictions,
                    labels=LABELS,
                    label_names=LABEL_NAMES,
                )
                row = {
                    "feature_set": feature_set,
                    "fold": fold,
                    "scoring_videos": len(np.unique(groups[score_rows])),
                    "max_depth": "unlimited" if max_depth is None else max_depth,
                    "min_samples_leaf": min_samples_leaf,
                    "macro_f1": metrics["macro_f1"],
                }
                for label, scores in metrics["per_class"].items():
                    row[f"{label}_f1"] = scores["f1"]
                    row[f"support_{label}"] = scores["support"]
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

    run_name = f"{config['run']['name']}_rf_tuning"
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

    folds = None
    all_results = []
    best_rows = []
    for feature_set, enabled in config["run"]["feature_sets"].items():
        if not enabled:
            continue
        data = load_training_data(config, feature_set)
        if folds is None:
            folds = stratified_group_folds(
                data["y_train"],
                data["train_groups"],
                config["cross_validation"]["k_folds"],
                config["cross_validation"]["random_seed"],
            )

        results = score_feature_set(data, feature_set, config, folds)
        summary = (
            results.groupby(["max_depth", "min_samples_leaf"])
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
        results.to_csv(run_dir / f"random_forest_{feature_set}_folds.csv", index=False)
        summary.to_csv(run_dir / f"random_forest_{feature_set}_summary.csv", index=False)
        best = summary.iloc[0]
        best_rows.append({
            "feature_set": feature_set,
            "best_max_depth": best["max_depth"],
            "best_min_samples_leaf": int(best["min_samples_leaf"]),
            "best_macro_f1_mean": best["macro_f1_mean"],
            "best_macro_f1_std": best["macro_f1_std"],
        })
        all_results.append(results)

    pd.concat(all_results, ignore_index=True).to_csv(
        run_dir / "fold_results.csv", index=False
    )
    pd.DataFrame(best_rows).to_csv(run_dir / "comparison.csv", index=False)


if __name__ == "__main__":
    main()
