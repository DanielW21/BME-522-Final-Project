"""Grouped cross-validation folds for video-level behavior data."""

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def stratified_group_folds(labels, groups, k_folds, random_seed):
    splitter = StratifiedGroupKFold(
        n_splits=k_folds,
        shuffle=True,
        random_state=random_seed,
    )
    return list(splitter.split(np.zeros(len(labels)), labels, groups))
