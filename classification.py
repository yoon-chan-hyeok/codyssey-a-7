from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from config import SEED
from preprocessing import model_pipeline


RF_GRID = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [5, 10, None],
    "model__min_samples_leaf": [1, 5],
}


def classification_folds():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def fit_classifiers(inputs, target):
    logistic = model_pipeline(
        LogisticRegression(class_weight="balanced", max_iter=1_000, random_state=SEED)
    ).fit(inputs, target)
    forest = model_pipeline(
        RandomForestClassifier(class_weight="balanced", random_state=SEED), scale=False,
    )
    search = GridSearchCV(
        forest, RF_GRID, scoring="average_precision",
        cv=classification_folds(), n_jobs=1, error_score="raise",
    ).fit(inputs, target)
    return logistic, search


def overdue_probabilities(model, inputs):
    positive_column = list(model.classes_).index(1)
    return model.predict_proba(inputs)[:, positive_column]
