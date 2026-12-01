"""Small feed-forward classifier for frame-level pose features."""

from sklearn.neural_network import MLPClassifier

from src.models.base_model import BaseModel


class MLPModel(BaseModel):
    def __init__(self, parameters, preprocessing, random_seed):
        parameters = dict(parameters)
        parameters["hidden_layer_sizes"] = tuple(parameters["hidden_layer_sizes"])
        parameters["random_state"] = random_seed

        super().__init__(preprocessing, "mlp")
        self.classifier = MLPClassifier(**parameters)

    def fit(self, X, y):
        self.classifier.fit(self._fit_features(X), y)
        return self

    def predict(self, X):
        return self.classifier.predict(self._transform_features(X))
