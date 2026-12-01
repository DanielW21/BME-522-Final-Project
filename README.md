# BME 522 Final Project

Frame-level classification of CalMS21 Task 1 mouse behaviors: attack, investigation, mount, and other.

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scikit-learn matplotlib pyyaml ijson
python scripts/setup_data.py
```

## Configure and run

Edit `src/configs/config.yaml`. Choose models and feature sets under `run`, then set `run.use_grouped_cv` to `false` for the saved train/validation split or `true` for grouped cross-validation within the training videos. `cross_validation.k_folds` and `cross_validation.random_seed` control the folds. Each video stays entirely in one fold. Results and the config are saved under `results/runs/<run.name>/`.

```sh
python -m src.run_experiment
```

The majority baseline uses no features and runs once. MLP, k-NN, random forest, and two linear SVM options are in `src/models/`. `sgd_svm` is the SGD-based hinge-loss option and is disabled by default.

## Tune k-NN

The configured k and voting grids are evaluated on the same seeded video-grouped folds. The saved validation videos are excluded.

```sh
python -m src.tune_knn
```

## Tune random forest

`cross_validation.random_forest_tuning` controls the tree-count and parameter grid. The tuning run uses the same seeded, video-grouped folds as k-NN, excludes the validation videos, and saves fold scores plus a summary under `results/runs/`.

```sh
python -m src.tune_rf
```
