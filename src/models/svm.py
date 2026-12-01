"""Linear SVM classifiers for frame-level features."""

from sklearn.linear_model import SGDClassifier
from sklearn.svm import LinearSVC

from src.models.base_model import BaseModel


class SVMModel(BaseModel):
    def __init__(self, parameters, preprocessing, random_seed):
        parameters = dict(parameters)
        parameters["random_state"] = random_seed

        super().__init__(preprocessing, "svm")
        self.classifier = LinearSVC(**parameters)

    def fit(self, X, y):
        self.classifier.fit(self._fit_features(X), y)
        return self

    def predict(self, X):
        return self.classifier.predict(self._transform_features(X))


class SGDSVMModel(BaseModel):
    def __init__(self, parameters, preprocessing, random_seed):
        parameters = dict(parameters)
        parameters["random_state"] = random_seed

        super().__init__(preprocessing, "sgd_svm")
        self.classifier = SGDClassifier(**parameters)

    def fit(self, X, y):
        self.classifier.fit(self._fit_features(X), y)
        return self

    def predict(self, X):
        return self.classifier.predict(self._transform_features(X))
