"""Run the configured CalMS21 holdout or grouped cross-validation experiments."""

from datetime import datetime
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.data.ingest import ensure_split_manifest, load_development_data
from src.data.preprocessing import LABEL_NAMES
from src.data.splitting import stratified_group_folds
from src.evaluation.metrics import compare_model_runs, evaluate_predictions
from src.evaluation.plots import (
    plot_confusion_matrix,
    plot_model_comparison,
    plot_per_class_metrics,
    plot_per_video_metrics,
)
from src.features.treba_pca import pca_treba_block
from src.models.build import build_model
from src.models.tuning import tune_model


CONFIG_PATH = Path("src/configs/config.yaml")


def _save_results(results, run_dir):
    comparison = compare_model_runs(results)
    comparison.to_csv(run_dir / "comparison.csv", index=False)
    figure = plot_model_comparison(
        comparison,
        metric="macro_f1",
        output_path=run_dir / "figures" / "model_comparison_macro_f1.png",
    )
    plt.close(figure)

    for result in results:
        result_dir = run_dir / "runs" / f"{result['model']}_{result['feature_set']}"
        figure_dir = result_dir / "figures"
        figure_dir.mkdir(parents=True)

        metrics = dict(result["metrics"])
        if result.get("selected_parameters"):
            metrics["selected_parameters"] = result["selected_parameters"]
        if result.get("evaluation_mode") == "grouped_cv":
            metrics["scored_frames"] = int(result["per_video"]["frames"].sum())
            metrics["scored_videos"] = len(result["per_video"])
            result["fold_metrics"].to_csv(result_dir / "fold_metrics.csv", index=False)
        else:
            metrics["validation_frames"] = int(result["per_video"]["frames"].sum())
            metrics["validation_videos"] = len(result["per_video"])

        (result_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        if result.get("tuning_scores") is not None:
            result["tuning_scores"].to_csv(
                result_dir / "tuning_inner_fold_scores.csv", index=False
            )
            result["tuning_summary"].to_csv(
                result_dir / "tuning_inner_summary.csv", index=False
            )
        result["confusion_matrix"].to_csv(result_dir / "confusion_matrix.csv")
        result["per_video"].to_csv(result_dir / "per_video_metrics.csv", index=False)

        figures = [
            plot_confusion_matrix(
                result["confusion_matrix"],
                title=f"{result['model']} / {result['feature_set']}",
                output_path=figure_dir / "confusion_matrix.png",
            ),
            plot_per_class_metrics(
                metrics,
                metric="f1",
                output_path=figure_dir / "per_class_f1.png",
            ),
            plot_per_video_metrics(
                result["per_video"],
                metric="macro_f1",
                output_path=figure_dir / "per_video_macro_f1.png",
            ),
        ]
        for figure in figures:
            plt.close(figure)


def _feature_data(config, feature_set, split_names):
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
        split_names=split_names,
    )


def _run_holdout(config):
    project = config["project"]
    run = config["run"]
    results = []
    majority_completed = False

    for feature_set, feature_enabled in run["feature_sets"].items():
        if not feature_enabled:
            continue

        data = _feature_data(config, feature_set, ("train", "validation"))
        raw_data = data
        tuned_models = [
            name for name, enabled in run["models"].items()
            if enabled and config["tuning"]["enabled"]
            and name in config["tuning"]["models"]
        ]
        inner_folds = None
        if tuned_models:
            inner_folds = stratified_group_folds(
                raw_data["y_train"],
                raw_data["train_groups"],
                config["tuning"]["inner_folds"],
                project["random_seed"],
            )
        pca_metrics = {}
        if feature_set == "spatial_motion_treba_pca":
            data, pca_metrics = pca_treba_block(
                data,
                **config["treba_feature_params"],
                imputation=config["preprocessing"]["imputation"],
            )

        for model_name, model_enabled in run["models"].items():
            if not model_enabled or (model_name == "majority" and majority_completed):
                continue

            result_feature_set = "raw" if model_name == "majority" else feature_set
            parameters = dict(config["model_params"][model_name])
            selected_parameters = {}
            tuning_scores = None
            tuning_summary = None
            if model_name in tuned_models:
                selected_parameters, tuning_scores, tuning_summary = tune_model(
                    model_name,
                    raw_data["X_train"],
                    raw_data["y_train"],
                    raw_data["train_groups"],
                    raw_data["feature_names"],
                    feature_set,
                    config,
                    inner_folds,
                    "holdout",
                )
                parameters.update(selected_parameters)

            model = build_model(
                model_name,
                parameters,
                config["preprocessing"],
                project["random_seed"],
            )
            model.fit(data["X_train"], data["y_train"])
            predictions = model.predict(data["X_validation"])
            video_ids = np.asarray(data["validation_video_ids"], dtype=object)[
                data["validation_groups"]
            ]
            evaluation = evaluate_predictions(
                data["y_validation"],
                predictions,
                labels=list(LABEL_NAMES),
                label_names=LABEL_NAMES,
                video_ids=video_ids,
            )
            evaluation["metrics"].update(pca_metrics)
            result = {
                "model": model_name,
                "feature_set": result_feature_set,
                "evaluation_mode": "holdout",
                **evaluation,
            }
            if selected_parameters:
                result["selected_parameters"] = selected_parameters
                result["tuning_scores"] = tuning_scores
                result["tuning_summary"] = tuning_summary
            results.append(result)
            if model_name == "majority":
                majority_completed = True

    return results


def _run_grouped_cv(config):
    project = config["project"]
    run = config["run"]
    cv = config["cross_validation"]
    results = []
    majority_completed = False
    folds = None

    for feature_set, feature_enabled in run["feature_sets"].items():
        if not feature_enabled:
            continue

        data = _feature_data(config, feature_set, ("train",))
        y = data["y_train"]
        groups = data["train_groups"]
        if folds is None:
            folds = stratified_group_folds(
                y, groups, cv["k_folds"], project["random_seed"]
            )

        model_names = [
            name for name, enabled in run["models"].items()
            if enabled and not (name == "majority" and majority_completed)
        ]
        if not model_names:
            continue

        predictions = {
            name: np.empty(len(y), dtype=y.dtype)
            for name in model_names
        }
        fold_rows = {name: [] for name in model_names}
        tuning_scores = {name: [] for name in model_names}
        tuning_summaries = {name: [] for name in model_names}
        pca_variance = []

        for fold_number, (fit_rows, score_rows) in enumerate(folds, start=1):
            raw_X_fit = data["X_train"][fit_rows]
            raw_X_score = data["X_train"][score_rows]
            X_fit = raw_X_fit
            X_score = raw_X_score
            if feature_set == "spatial_motion_treba_pca":
                fold_data = {
                    "X_train": X_fit,
                    "X_validation": X_score,
                    "feature_names": data["feature_names"],
                }
                fold_data, pca_metrics = pca_treba_block(
                    fold_data,
                    **config["treba_feature_params"],
                    imputation=config["preprocessing"]["imputation"],
                )
                X_fit = fold_data["X_train"]
                X_score = fold_data["X_validation"]
                pca_variance.append(pca_metrics["pca_variance_retained"])

            score_video_ids = np.asarray(data["train_video_ids"], dtype=object)[
                groups[score_rows]
            ]
            tuned_models = [
                name for name in model_names
                if config["tuning"]["enabled"]
                and name in config["tuning"]["models"]
            ]
            inner_folds = None
            if tuned_models:
                inner_folds = stratified_group_folds(
                    y[fit_rows],
                    groups[fit_rows],
                    config["tuning"]["inner_folds"],
                    project["random_seed"],
                )

            for model_name in model_names:
                parameters = dict(config["model_params"][model_name])
                selected_parameters = {}
                if model_name in tuned_models:
                    selected_parameters, scores, summary = tune_model(
                        model_name,
                        raw_X_fit,
                        y[fit_rows],
                        groups[fit_rows],
                        data["feature_names"],
                        feature_set,
                        config,
                        inner_folds,
                        fold_number,
                    )
                    parameters.update(selected_parameters)
                    tuning_scores[model_name].append(scores)
                    tuning_summaries[model_name].append(summary)

                model = build_model(
                    model_name,
                    parameters,
                    config["preprocessing"],
                    project["random_seed"],
                )
                model.fit(X_fit, y[fit_rows])
                fold_predictions = model.predict(X_score)
                predictions[model_name][score_rows] = fold_predictions
                fold_evaluation = evaluate_predictions(
                    y[score_rows],
                    fold_predictions,
                    labels=list(LABEL_NAMES),
                    label_names=LABEL_NAMES,
                )["metrics"]
                row = {
                    "fold": fold_number,
                    "scoring_videos": len(np.unique(score_video_ids)),
                    "accuracy": fold_evaluation["accuracy"],
                    "macro_f1": fold_evaluation["macro_f1"],
                    "weighted_f1": fold_evaluation["weighted_f1"],
                }
                for parameter, value in selected_parameters.items():
                    row[f"selected_{parameter}"] = value
                for label, scores in fold_evaluation["per_class"].items():
                    row[f"{label}_precision"] = scores["precision"]
                    row[f"{label}_recall"] = scores["recall"]
                    row[f"{label}_f1"] = scores["f1"]
                    row[f"{label}_support"] = scores["support"]
                fold_rows[model_name].append(row)

        video_ids = np.asarray(data["train_video_ids"], dtype=object)[groups]
        for model_name in model_names:
            result_feature_set = "raw" if model_name == "majority" else feature_set
            evaluation = evaluate_predictions(
                y,
                predictions[model_name],
                labels=list(LABEL_NAMES),
                label_names=LABEL_NAMES,
                video_ids=video_ids,
            )
            fold_table = pd.DataFrame(fold_rows[model_name])
            for metric in ("accuracy", "macro_f1", "weighted_f1"):
                evaluation["metrics"][metric] = float(fold_table[metric].mean())
                evaluation["metrics"][f"{metric}_std"] = float(
                    fold_table[metric].std()
                )
            for label, scores in evaluation["metrics"]["per_class"].items():
                for metric in ("precision", "recall", "f1"):
                    scores[metric] = float(fold_table[f"{label}_{metric}"].mean())
            if pca_variance:
                evaluation["metrics"]["pca_components"] = int(
                    config["treba_feature_params"]["n_features"]
                )
                evaluation["metrics"]["pca_variance_retained_mean"] = float(
                    np.mean(pca_variance)
                )
            result = {
                "model": model_name,
                "feature_set": result_feature_set,
                "evaluation_mode": "grouped_cv",
                "fold_metrics": pd.DataFrame(fold_rows[model_name]),
                **evaluation,
            }
            if tuning_scores[model_name]:
                result["tuning_scores"] = pd.concat(
                    tuning_scores[model_name], ignore_index=True
                )
                result["tuning_summary"] = pd.concat(
                    tuning_summaries[model_name], ignore_index=True
                )
            results.append(result)
            if model_name == "majority":
                majority_completed = True

    return results


def main():
    config = yaml.safe_load(CONFIG_PATH.read_text())
    project = config["project"]
    run = config["run"]

    ensure_split_manifest(
        project["training_json"],
        project["split_manifest"],
        project["random_seed"],
        project["validation_split"],
        project["split_candidates"],
    )

    if run["use_grouped_cv"]:
        results = _run_grouped_cv(config)
    else:
        results = _run_holdout(config)

    run_dir = None
    if run["save_results"]:
        run_dir = Path(project["runs_dir"]) / run["name"]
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
        _save_results(results, run_dir)

    return results


if __name__ == "__main__":
    main()
