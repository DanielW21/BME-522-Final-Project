from abc import ABC, abstractmethod

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class BaseModel(ABC):
    def __init__(self, preprocessing, model_name):
        self.imputer = SimpleImputer(strategy=preprocessing["imputation"])
        self.scaler = (
            StandardScaler()
            if preprocessing["scaling"][model_name] == "standard"
            else None
        )

    def _fit_features(self, X):
        X = self.imputer.fit_transform(X)
        if self.scaler:
            X = self.scaler.fit_transform(X)
        return X

    def _transform_features(self, X):
        X = self.imputer.transform(X)
        if self.scaler:
            X = self.scaler.transform(X)
        return X

    @abstractmethod
    def fit(self, X, y):
        """Learn from the training features and labels."""

    @abstractmethod
    def predict(self, X):
        """Return one predicted label per input row."""
