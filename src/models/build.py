"""Build configured models for the shared experiment runner."""

from src.models.knn import KNNModel
from src.models.majority import MajorityClassModel
from src.models.mlp import MLPModel
from src.models.random_forest import RandomForestModel
from src.models.svm import SGDSVMModel, SVMModel


def build_model(name, parameters, preprocessing, random_seed):
    parameters = dict(parameters)
    if name == "majority":
        return MajorityClassModel()
    if name == "mlp":
        return MLPModel(parameters, preprocessing, random_seed)
    if name == "knn":
        return KNNModel(parameters, preprocessing)
    if name == "random_forest":
        return RandomForestModel(parameters, preprocessing, random_seed)
    if name == "svm":
        return SVMModel(parameters, preprocessing, random_seed)
    if name == "sgd_svm":
        return SGDSVMModel(parameters, preprocessing, random_seed)
