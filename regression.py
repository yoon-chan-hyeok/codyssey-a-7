import numpy as np
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import ALPHAS
from preprocessing import model_pipeline


def fit_regressors(inputs, target):
    return {
        alpha: model_pipeline(Lasso(alpha=alpha, max_iter=10_000)).fit(inputs, target)
        for alpha in ALPHAS
    }


def regression_metrics(actual, predicted):
    return {
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
    }
