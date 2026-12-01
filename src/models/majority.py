"""A simple majority-class baseline."""

import numpy as np

from src.models.base_model import BaseModel


class MajorityClassModel(BaseModel):
    """Always predict the most common label seen during fitting."""

    def fit(self, X, y):
        labels, counts = np.unique(y, return_counts=True)
        self.majority_class_ = labels[counts.argmax()]
        return self

    def predict(self, X):
        return np.full(len(X), self.majority_class_)
