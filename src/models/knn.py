"""k-nearest-neighbor classifier for frame-level features."""

from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from src.models.base_model import BaseModel


class KNNModel(BaseModel):
    def __init__(self, parameters, preprocessing):
        self.imputer = SimpleImputer(strategy=preprocessing["imputation"])
        self.scaler = (
            StandardScaler()
            if preprocessing["scaling"]["knn"] == "standard"
            else None
        )
        self.classifier = KNeighborsClassifier(**parameters)

    def _transform(self, X):
        X = self.imputer.transform(X)
        if self.scaler:
            X = self.scaler.transform(X)
        return X

    def fit(self, X, y):
        X = self.imputer.fit_transform(X)
        if self.scaler:
            X = self.scaler.fit_transform(X)
        self.classifier.fit(X, y)
        return self

    def predict(self, X):
        return self.classifier.predict(self._transform(X))

    def kneighbors(self, X, n_neighbors=None):
        return self.classifier.kneighbors(
            self._transform(X), n_neighbors=n_neighbors
        )
