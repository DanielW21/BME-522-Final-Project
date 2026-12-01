import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.data.preprocessing import LABEL_NAMES
from src.evaluation.metrics import compute_classification_metrics
from src.features.treba_pca import pca_treba_block
from src.models.build import build_model


LABELS = list(LABEL_NAMES)


def _prepare_features(X_fit, X_score, feature_set, feature_names, config):
    if feature_set != "spatial_motion_treba_pca":
        return X_fit, X_score

    fold_data = {
        "X_train": X_fit,
        "X_validation": X_score,
        "feature_names": feature_names,
    }
    fold_data, _ = pca_treba_block(
        fold_data,
        **config["treba_feature_params"],
        imputation=config["preprocessing"]["imputation"],
    )
    return fold_data["X_train"], fold_data["X_validation"]


def _knn_vote(neighbour_labels, neighbour_distances, k, weights):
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


def _tune_knn(X, y, groups, feature_names, feature_set, config, inner_folds, outer_fold):
    grid = config["tuning"]["models"]["knn"]
    k_values = grid["n_neighbors"]
    weights = grid["weights"]
    max_k = max(k_values)
    rows = []

    for inner_fold, (fit_rows, score_rows) in enumerate(inner_folds, start=1):
        X_fit, X_score = _prepare_features(
            X[fit_rows], X[score_rows], feature_set, feature_names, config
        )
        y_fit = y[fit_rows]
        y_score = y[score_rows]
        parameters = dict(config["model_params"]["knn"])
        parameters["n_neighbors"] = max_k
        parameters["weights"] = "uniform"
        model = build_model(
            "knn", parameters, config["preprocessing"], config["project"]["random_seed"]
        )
        model.fit(X_fit, y_fit)
        distances, indices = model.kneighbors(X_score, n_neighbors=max_k)
        neighbour_labels = y_fit[indices]
        support = np.bincount(y_score, minlength=len(LABELS))

        for k in k_values:
            for weight in weights:
                predictions = _knn_vote(neighbour_labels, distances, k, weight)
                class_f1 = f1_score(
                    y_score,
                    predictions,
                    labels=LABELS,
                    average=None,
                    zero_division=0,
                )
                row = {
                    "outer_fold": outer_fold,
                    "inner_fold": inner_fold,
                    "feature_set": feature_set,
                    "scoring_videos": len(np.unique(groups[score_rows])),
                    "n_neighbors": k,
                    "weights": weight,
                    "macro_f1": float(class_f1.mean()),
                }
                for label, score in zip(LABELS, class_f1):
                    row[f"{LABEL_NAMES[label]}_f1"] = float(score)
                    row[f"support_{LABEL_NAMES[label]}"] = int(support[label])
                rows.append(row)

    scores = pd.DataFrame(rows)
    summary = (
        scores.groupby(["n_neighbors", "weights"], sort=False)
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
    summary.insert(0, "outer_fold", outer_fold)
    best = summary.iloc[0]
    parameters = {
        "n_neighbors": int(best["n_neighbors"]),
        "weights": best["weights"],
    }
    return parameters, scores, summary


def _tune_random_forest(
    X, y, groups, feature_names, feature_set, config, inner_folds, outer_fold
):
    grid = config["tuning"]["models"]["random_forest"]
    rows = []

    for inner_fold, (fit_rows, score_rows) in enumerate(inner_folds, start=1):
        X_fit, X_score = _prepare_features(
            X[fit_rows], X[score_rows], feature_set, feature_names, config
        )
        y_fit = y[fit_rows]
        y_score = y[score_rows]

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
                    "outer_fold": outer_fold,
                    "inner_fold": inner_fold,
                    "feature_set": feature_set,
                    "scoring_videos": len(np.unique(groups[score_rows])),
                    "max_depth": "unlimited" if max_depth is None else max_depth,
                    "min_samples_leaf": min_samples_leaf,
                    "macro_f1": metrics["macro_f1"],
                }
                for label, class_metrics in metrics["per_class"].items():
                    row[f"{label}_f1"] = class_metrics["f1"]
                    row[f"support_{label}"] = class_metrics["support"]
                rows.append(row)

    scores = pd.DataFrame(rows)
    summary = (
        scores.groupby(["max_depth", "min_samples_leaf"], sort=False)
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
    summary.insert(0, "outer_fold", outer_fold)
    best = summary.iloc[0]
    parameters = {
        "max_depth": None if best["max_depth"] == "unlimited" else int(best["max_depth"]),
        "min_samples_leaf": int(best["min_samples_leaf"]),
    }
    return parameters, scores, summary


def tune_model(
    model_name, X, y, groups, feature_names, feature_set, config, inner_folds, outer_fold
):
    if model_name == "knn":
        return _tune_knn(
            X, y, groups, feature_names, feature_set, config, inner_folds, outer_fold
        )
    if model_name == "random_forest":
        return _tune_random_forest(
            X, y, groups, feature_names, feature_set, config, inner_folds, outer_fold
        )
