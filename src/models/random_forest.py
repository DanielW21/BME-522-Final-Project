"""Random forest classifier for frame-level features."""

from sklearn.ensemble import RandomForestClassifier

from src.models.base_model import BaseModel


class RandomForestModel(BaseModel):
    def __init__(self, parameters, preprocessing, random_seed):
        parameters = dict(parameters)
        parameters["random_state"] = random_seed

        super().__init__(preprocessing, "random_forest")
        self.classifier = RandomForestClassifier(**parameters)

    def fit(self, X, y):
        self.classifier.fit(self._fit_features(X), y)
        return self

    def predict(self, X):
        return self.classifier.predict(self._transform_features(X))
