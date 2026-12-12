import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay,
    accuracy_score, auc, average_precision_score, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)

from config import FEATURES


def classification_metrics(actual, scores):
    predicted = np.asarray(scores) >= 0.5
    precision, recall, _ = precision_recall_curve(actual, scores)
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, scores)),
        "pr_auc": float(auc(recall, precision)),
        "ap": float(average_precision_score(actual, scores)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
    }


def save_figure(figure, filename):
    figure.tight_layout()
    figure.savefig(filename, dpi=140)
    plt.close(figure)


def plot_coefficients(regressors, directory):
    figure, axis = plt.subplots(figsize=(8.4, 5))
    alphas = tuple(regressors)
    coefficients = np.vstack([pipeline.named_steps["model"].coef_ for pipeline in regressors.values()])
    for i, name in enumerate(FEATURES):
        axis.plot(alphas, coefficients[:, i], marker="o", label=name)
    axis.axhline(0, color="grey", linewidth=1)
    axis.set(xscale="log", xlabel="Lasso alpha", ylabel="Standardized input coefficient", title="Lasso coefficient paths")
    axis.legend(fontsize="small")
    save_figure(figure, directory / "regression_coefficients.png")


def plot_classification(actual, model_scores, directory):
    figure, axis = plt.subplots(figsize=(5.6, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        actual, model_scores["Random Forest"] >= 0.5,
        labels=[0, 1], display_labels=["Current (0)", "Overdue (1)"],
        cmap="Blues", ax=axis,
    )
    axis.set_title("Random Forest at 0.5")
    save_figure(figure, directory / "confusion_matrix.png")

    roc_figure, roc_axis = plt.subplots(figsize=(6.5, 5))
    pr_figure, pr_axis = plt.subplots(figsize=(6.5, 5))
    for name, scores in model_scores.items():
        RocCurveDisplay.from_predictions(actual, scores, name=name, ax=roc_axis)
        precision, recall, _ = precision_recall_curve(actual, scores)
        pr_axis.step(recall, precision, where="post", label=f"{name} (PR-AUC {auc(recall, precision):.3f})")
    roc_axis.plot([0, 1], [0, 1], ":", color="grey")
    roc_axis.set_title("ROC curves on the held-out test split")
    pr_axis.axhline(np.mean(actual), linestyle=":", color="grey", label="Positive share")
    pr_axis.set(xlabel="Recall", ylabel="Precision", title="Precision–recall curves on the test split")
    pr_axis.legend(fontsize="small")
    save_figure(roc_figure, directory / "roc_curve.png")
    save_figure(pr_figure, directory / "pr_curve.png")
