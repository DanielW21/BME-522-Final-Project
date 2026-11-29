"""Build configured classifiers."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.models.knn import KNNModel
from src.models.majority import MajorityClassModel
from src.models.mlp import MLPModel


def build_model(name, parameters, preprocessing, random_seed):
    parameters = dict(parameters)
    if name == "majority":
        return MajorityClassModel()
    if name == "mlp":
        return MLPModel(parameters, preprocessing, random_seed)
    if name == "knn":
        return KNNModel(parameters, preprocessing)

    steps = [
        ("imputer", SimpleImputer(strategy=preprocessing["imputation"]))
    ]

    if name == "random_forest":
        parameters["random_state"] = random_seed
        classifier = RandomForestClassifier(**parameters)
    elif name == "svm":
        parameters["random_state"] = random_seed
        classifier = LinearSVC(**parameters)
    elif name == "sgd_svm":
        parameters["random_state"] = random_seed
        classifier = SGDClassifier(**parameters)

    if preprocessing["scaling"][name] == "standard":
        steps.append(("scale", StandardScaler()))

    steps.append(("classifier", classifier))
    return Pipeline(steps)
