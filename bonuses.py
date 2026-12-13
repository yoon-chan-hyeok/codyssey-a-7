import numpy as np
from matplotlib import pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import learning_curve

from classification import classification_folds, overdue_probabilities
from config import CREDIT_SCORE, FEATURES, OVERDUE, SEED
from evaluate import classification_metrics, save_figure
from preprocessing import input_frame, model_pipeline
from regression import regression_metrics


class LoanFeatureTransformer(TransformerMixin, BaseEstimator):
    """Add an income × debt proxy and an overdue-history × debt interaction."""

    def fit(self, inputs, target=None):
        return self

    def transform(self, inputs):
        return inputs.assign(
            debt_amount_proxy=inputs["annual_income"] * inputs["debt_ratio"],
            overdue_debt_interaction=inputs["overdue_count_6m"] * inputs["debt_ratio"],
        )


def run_bonus_experiments(train, validation, regressors, forest, directory):
    train_inputs, validation_inputs = input_frame(train), input_frame(validation)
    plot_training_eda(train, directory)

    # Pick the base regression model by training RMSE only for this comparison.
    alpha = min(
        regressors, key=lambda key: regression_metrics(
            train[CREDIT_SCORE], regressors[key].predict(train_inputs),
        )["rmse"],
    )
    regressor = regressors[alpha]
    enriched_regressor = model_pipeline(
        clone(regressor.named_steps["model"]), transformer=LoanFeatureTransformer(),
    ).fit(train_inputs, train[CREDIT_SCORE])
    enriched_forest = model_pipeline(
        clone(forest.named_steps["model"]), scale=False, transformer=LoanFeatureTransformer(),
    ).fit(train_inputs, train[OVERDUE])

    sizes, train_scores, cv_scores = learning_curve(
        clone(forest), train_inputs, train[OVERDUE], cv=classification_folds(),
        scoring="average_precision", train_sizes=[0.2, 0.4, 0.6, 0.8, 1.0],
        shuffle=True, random_state=SEED, n_jobs=1, error_score="raise",
    )
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for name, scores in (("Train", train_scores), ("CV validation", cv_scores)):
        means, deviations = scores.mean(axis=1), scores.std(axis=1)
        axis.plot(sizes, means, marker="o", label=name)
        axis.fill_between(sizes, means - deviations, means + deviations, alpha=0.16)
    axis.set(xlabel="Training examples per fold", ylabel="Average precision", ylim=(0, 1.04), title="Random Forest learning curve")
    axis.legend()
    save_figure(figure, directory / "learning_curve.png")

    return {
        "alpha": alpha,
        "base_regression": regression_metrics(validation[CREDIT_SCORE], regressor.predict(validation_inputs)),
        "enriched_regression": regression_metrics(
            validation[CREDIT_SCORE], enriched_regressor.predict(validation_inputs),
        ),
        "base_classification": classification_metrics(
            validation[OVERDUE], overdue_probabilities(forest, validation_inputs),
        ),
        "enriched_classification": classification_metrics(
            validation[OVERDUE], overdue_probabilities(enriched_forest, validation_inputs),
        ),
        "learning_curve": [
            {"size": int(size), "train_ap": float(t), "cv_ap": float(v)}
            for size, t, v in zip(sizes, train_scores.mean(axis=1), cv_scores.mean(axis=1))
        ],
    }


def plot_training_eda(train, directory):
    figure, axes = plt.subplots(2, 3, figsize=(11, 6))
    for name, axis in zip(FEATURES, axes.flat):
        edges = np.histogram_bin_edges(train[name], bins=15)
        for label, group in train.groupby(OVERDUE):
            axis.hist(group[name], bins=edges, density=True, histtype="step", label=f"Overdue={label}")
        axis.set_title(name)
    axes.flat[0].legend(fontsize="small")
    save_figure(figure, directory / "feature_distribution.png")

    correlation = train[[*FEATURES, CREDIT_SCORE, OVERDUE]].corr()
    figure, axis = plt.subplots(figsize=(8.5, 7.5))
    colored = axis.imshow(correlation, vmin=-1, vmax=1, cmap="coolwarm")
    ticks = np.arange(len(correlation))
    axis.set_xticks(ticks, correlation.columns, rotation=45, ha="right", fontsize="small")
    axis.set_yticks(ticks, correlation.index, fontsize="small")
    for row in ticks:
        for column in ticks:
            value = correlation.iloc[row, column]
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize="small",
                      color="white" if abs(value) > 0.6 else "black")
    axis.set_title("Train correlations")
    figure.colorbar(colored, ax=axis, shrink=0.8)
    save_figure(figure, directory / "correlation_matrix.png")
