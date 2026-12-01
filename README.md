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

Edit `src/configs/config.yaml`. Choose models and feature sets under `run`, then set `run.use_grouped_cv` to `false` for the saved train/validation split or `true` for grouped cross-validation within the training videos. `cross_validation.k_folds` controls outer evaluation folds; `tuning.inner_folds` controls grouped folds used for parameter search. `project.random_seed` is used for the split, folds, and model seeds. Results and the config are saved under `results/runs/<run.name>/`.

```sh
python -m src.run_experiment
```

The majority baseline uses no features and runs once. MLP, k-NN, random forest, and two linear SVM options are in `src/models/`. Set fixed parameters under `model_params`; the existing k-NN and random-forest grids under `tuning.models` are selected inside the outer training folds. SVM and MLP use their configured fixed settings. Inner search scores and selected settings are saved with the run. `sgd_svm` is disabled by default.
