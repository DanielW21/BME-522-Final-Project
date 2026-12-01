"""k-nearest-neighbor classifier for frame-level features."""

from sklearn.neighbors import KNeighborsClassifier

from src.models.base_model import BaseModel


class KNNModel(BaseModel):
    def __init__(self, parameters, preprocessing):
        super().__init__(preprocessing, "knn")
        self.classifier = KNeighborsClassifier(**parameters)

    def fit(self, X, y):
        self.classifier.fit(self._fit_features(X), y)
        return self

    def predict(self, X):
        return self.classifier.predict(self._transform_features(X))

    def kneighbors(self, X, n_neighbors=None):
        return self.classifier.kneighbors(
            self._transform_features(X), n_neighbors=n_neighbors
        )
