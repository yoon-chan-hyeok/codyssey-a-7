import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import CREDIT_SCORE, FEATURES, OVERDUE, SEED


def read_dataset(path):
    data = pd.read_csv(path)
    columns = [*FEATURES, CREDIT_SCORE, OVERDUE]
    if set(data.columns) != set(columns):
        raise ValueError("Unexpected CSV columns. Run data_gen.py to recreate the data.")
    if not np.isfinite(data[columns].to_numpy(dtype=float)).all():
        raise ValueError("The dataset contains missing or non-finite values.")
    if set(data[OVERDUE]) != {0, 1}:
        raise ValueError("The classification target must contain classes 0 and 1.")
    return data


def split_dataset(data):
    development, test = train_test_split(
        data, test_size=0.20, stratify=data[OVERDUE], random_state=SEED,
    )
    train, validation = train_test_split(
        development, test_size=0.25, stratify=development[OVERDUE], random_state=SEED,
    )
    indices = [set(part.index) for part in (train, validation, test)]
    if sum(map(len, indices)) != len(set.union(*indices)):
        raise RuntimeError("Data splits overlap.")
    return train, validation, test


def input_frame(data):
    return data.loc[:, list(FEATURES)]


def model_pipeline(model, *, scale=True, transformer=None):
    steps = []
    if transformer is not None:
        steps.append(("features", transformer))
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline([*steps, ("model", model)])


def observed_ranges(data):
    return {name: (float(data[name].min()), float(data[name].max())) for name in FEATURES}


def training_reference(train):
    return {
        name: {"mean": float(train[name].mean()), "std": float(train[name].std(ddof=0))}
        for name in FEATURES
    }
