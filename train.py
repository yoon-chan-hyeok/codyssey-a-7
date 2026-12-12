"""Initial single-file experiment before modularization."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from joblib import dump, load
import math
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay,
    accuracy_score, auc, average_precision_score, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import learning_curve

ROOT = Path(__file__).resolve().parent
FEATURES = (
    "age", "annual_income", "spending_score", "debt_ratio",
    "credit_card_count", "overdue_count_6m",
)
CREDIT_SCORE = "credit_score"
OVERDUE = "is_overdue"
SEED = 42
ALPHAS = (0.01, 1.0, 100.0)

# Synthetic scenario. Fix these values before looking at policy results.
COSTS = {"false_approval": 100, "false_rejection": 20, "hold": 5}
SENSITIVITY_COSTS = {**COSTS, "hold": 35}
COST_UNIT = "10,000 KRW"
MAX_HOLD_RATE = 0.20
THRESHOLD_STEPS = 100
DRIFT_WINDOW = 100
DRIFT_LIMIT = 1.0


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


def baseline_summary(train):
    return {
        str(label): {
            name: {
                "q25": float(group[name].quantile(0.25)),
                "median": float(group[name].median()),
                "q75": float(group[name].quantile(0.75)),
            }
            for name in FEATURES
        }
        for label, group in train.groupby(OVERDUE)
    }


def choose_rule(summary):
    normal, overdue = summary["0"], summary["1"]
    return {
        "annual_income": round((normal["annual_income"]["median"] + overdue["annual_income"]["median"]) / 2, 2),
        "debt_ratio": round((normal["debt_ratio"]["median"] + overdue["debt_ratio"]["median"]) / 2, 2),
        "overdue_count_6m": math.ceil(
            (normal["overdue_count_6m"]["median"] + overdue["overdue_count_6m"]["median"]) / 2
        ),
    }


def rule_predictions(inputs, rule):
    low_income = inputs["annual_income"] <= rule["annual_income"]
    high_debt = inputs["debt_ratio"] >= rule["debt_ratio"]
    overdue_history = inputs["overdue_count_6m"] >= rule["overdue_count_6m"]
    risk_count = low_income.astype(int) + high_debt.astype(int) + overdue_history.astype(int)
    return (risk_count >= 2).to_numpy(dtype=int)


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


APPROVE, HOLD, REJECT = "approve", "hold", "reject"


def single_decisions(probabilities, threshold):
    return np.where(np.asarray(probabilities) >= threshold, REJECT, APPROVE)


def paired_decisions(probabilities, approve_threshold, reject_threshold):
    probabilities = np.asarray(probabilities)
    return np.select(
        [probabilities < approve_threshold, probabilities > reject_threshold],
        [APPROVE, REJECT],
        default=HOLD,
    )


def policy_metrics(actual, decisions, costs):
    actual = np.asarray(actual)
    approved, held, rejected = (decisions == action for action in (APPROVE, HOLD, REJECT))
    false_approvals = int(np.count_nonzero(approved & (actual == 1)))
    false_rejections = int(np.count_nonzero(rejected & (actual == 0)))
    held_count = int(held.sum())
    total = (
        false_approvals * costs["false_approval"]
        + false_rejections * costs["false_rejection"]
        + held_count * costs["hold"]
    )
    return {
        "approval_rate": float(approved.mean()),
        "hold_rate": float(held.mean()),
        "rejection_rate": float(rejected.mean()),
        "false_approvals": false_approvals,
        "false_rejections": false_rejections,
        "average_cost": float(total / len(actual)),
    }


def select_thresholds(actual, probabilities, costs, max_hold_rate):
    grid = np.linspace(0, 1, THRESHOLD_STEPS + 1)
    # Sort once. Prefix counts let each candidate use its exact boundary convention.
    order = np.argsort(probabilities)
    sorted_probabilities = probabilities[order]
    sorted_actual = np.asarray(actual)[order]
    positives = np.r_[0, np.cumsum(sorted_actual, dtype=int)]
    negatives = np.arange(len(actual) + 1) - positives
    left = np.searchsorted(sorted_probabilities, grid, side="left")
    right = np.searchsorted(sorted_probabilities, grid, side="right")
    approval_cost = positives[left] * costs["false_approval"]
    single_cost = approval_cost + (negatives[-1] - negatives[left]) * costs["false_rejection"]
    single_index = int(np.argmin(single_cost))

    best = None
    for i, lower in enumerate(grid[:-1]):
        for j in range(i + 1, len(grid)):
            held = right[j] - left[i]
            if held / len(actual) <= max_hold_rate:
                rejection_cost = (negatives[-1] - negatives[right[j]]) * costs["false_rejection"]
                total_cost = approval_cost[i] + rejection_cost + held * costs["hold"]
                candidate = (total_cost, held, float(lower), float(grid[j]))
                if best is None or candidate < best:
                    best = candidate
    if best is None:
        raise ValueError("The threshold grid has no pair within the validation review capacity.")
    return {"single": float(grid[single_index]), "approve": best[2], "reject": best[3]}


def compare_policies(actual, rule, probabilities, thresholds, costs):
    decisions = {
        "Rule": single_decisions(rule, 0.5),
        "RF default (0.5)": single_decisions(probabilities, 0.5),
        "RF single": single_decisions(probabilities, thresholds["single"]),
        "RF dual": paired_decisions(probabilities, thresholds["approve"], thresholds["reject"]),
    }
    scores = {name: policy_metrics(actual, actions, costs) for name, actions in decisions.items()}
    return scores, decisions["RF dual"]


def age_group_metrics(ages, actual, decisions):
    groups = pd.cut(ages.to_numpy(), bins=[20, 30, 40, 50, 60, 70], right=False)
    actual = np.asarray(actual)
    output = []
    for group in groups.categories:
        in_group = groups == group
        count = int(in_group.sum())
        if not count:
            continue
        normal = in_group & (actual == 0)
        output.append({
            "age": f"{group.left}-{group.right - 1}",
            "count": count,
            "approval_rate": float((decisions[in_group] == APPROVE).mean()),
            "overdue_rate": float(actual[in_group].mean()),
            "false_rejection_rate_good": float((decisions[normal] == REJECT).mean()) if normal.any() else None,
        })
    return output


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
        shuffle=True, random_state=42, n_jobs=1, error_score="raise",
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

BONUS_PLOTS = ("feature_distribution.png", "correlation_matrix.png", "learning_curve.png")


def sha256_file(path):
    with path.open("rb") as source:
        return hashlib.sha256(source.read()).hexdigest()


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def save_artifact(path, artifact):
    with NamedTemporaryFile(dir=path.parent, prefix=path.stem + "-", suffix=".tmp", delete=False) as handle:
        temporary_path = Path(handle.name)
    try:
        dump(artifact, temporary_path, compress=3)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def prepare_experiment(data, train, validation, test_size, work_dir, data_hash, bonuses):
    train_inputs = input_frame(train)
    validation_inputs = input_frame(validation)
    train_target, validation_target = train[OVERDUE], validation[OVERDUE]
    distribution = baseline_summary(train)
    rule = choose_rule(distribution)
    regressors = fit_regressors(train_inputs, train[CREDIT_SCORE])
    logistic, search = fit_classifiers(train_inputs, train_target)
    forest = search.best_estimator_

    validation_probabilities = overdue_probabilities(forest, validation_inputs)
    validation_rule = rule_predictions(validation_inputs, rule)
    thresholds = select_thresholds(validation_target, validation_probabilities, COSTS, MAX_HOLD_RATE)
    policies, _ = compare_policies(validation_target, validation_rule, validation_probabilities, thresholds, COSTS)
    sensitivity, _ = compare_policies(
        validation_target, validation_rule, validation_probabilities, thresholds, SENSITIVITY_COSTS,
    )

    report = {
        "data": {
            "rows": len(data),
            "missing_values": int(data.isna().sum().sum()),
            "duplicate_rows": int(data.duplicated().sum()),
            "dtypes": {name: str(dtype) for name, dtype in data.dtypes.items()},
            "overdue_rate": float(data[OVERDUE].mean()),
            "split": [len(train), len(validation), test_size],
            "seed": SEED,
            "input_ranges": observed_ranges(data),
        },
        "rule": rule,
        "train_distributions_by_target": distribution,
        "rf_grid_size": len(search.cv_results_["params"]),
        "rf_best_params": search.best_params_,
        "rf_cv_average_precision": float(search.best_score_),
        "validation_classification": {
            "Rule": classification_metrics(validation_target, validation_rule),
            "Logistic Regression": classification_metrics(
                validation_target, overdue_probabilities(logistic, validation_inputs),
            ),
            "Random Forest": classification_metrics(validation_target, validation_probabilities),
        },
        "regression_validation": {
            str(alpha): regression_metrics(validation[CREDIT_SCORE], regressor.predict(validation_inputs))
            for alpha, regressor in regressors.items()
        },
        "policy": {
            "costs": COSTS, "unit": COST_UNIT, "max_hold_rate": MAX_HOLD_RATE,
            "thresholds": thresholds, "validation": policies,
            "sensitivity_costs": SENSITIVITY_COSTS, "validation_sensitivity": sensitivity,
        },
        "validation_prediction_sha256": hashlib.sha256(
            np.column_stack([
                validation_rule, overdue_probabilities(logistic, validation_inputs), validation_probabilities,
                *[regressor.predict(validation_inputs) for regressor in regressors.values()],
            ]).astype("<f8").tobytes()
        ).hexdigest(),
    }
    if bonuses:
        report["bonuses"] = run_bonus_experiments(train, validation, regressors, forest, work_dir)

    snapshot = {
        "data_sha256": data_hash, "report": report, "rule": rule,
        "regressors": regressors, "logistic": logistic,
        "artifact": {
            "model": forest,
            "features": FEATURES,
            "thresholds": thresholds,
            "input_ranges": observed_ranges(data),
            "drift_reference": training_reference(train),
            "drift_window": DRIFT_WINDOW,
            "drift_limit": DRIFT_LIMIT,
        },
    }
    write_json(work_dir / "validation.json", report)
    save_artifact(work_dir / "frozen.joblib", snapshot)
    print(json.dumps({
        "data": report["data"], "rule": rule, "rf_best_params": search.best_params_,
        "rf_cv_average_precision": report["rf_cv_average_precision"],
        "thresholds": thresholds, "dual_validation": policies["RF dual"],
        "prediction_sha256": report["validation_prediction_sha256"],
    }, indent=2))


def evaluate_frozen(train, test, work_dir, data_hash):
    snapshot = load(work_dir / "frozen.joblib")
    if snapshot["data_sha256"] != data_hash:
        raise ValueError("CSV changed after validation. Recreate the original CSV before final evaluation.")

    artifact = snapshot["artifact"]
    validation_report = snapshot["report"]
    train_inputs, test_inputs = input_frame(train), input_frame(test)
    test_target = test[OVERDUE]
    model_scores = {
        "Rule": rule_predictions(test_inputs, snapshot["rule"]),
        "Logistic Regression": overdue_probabilities(snapshot["logistic"], test_inputs),
        "Random Forest": overdue_probabilities(artifact["model"], test_inputs),
    }
    policies, decisions = compare_policies(
        test_target, model_scores["Rule"], model_scores["Random Forest"],
        artifact["thresholds"], validation_report["policy"]["costs"],
    )
    report = {
        "classification": {name: classification_metrics(test_target, scores) for name, scores in model_scores.items()},
        "regression": {
            str(alpha): {
                "train": regression_metrics(train[CREDIT_SCORE], regressor.predict(train_inputs)),
                "test": regression_metrics(test[CREDIT_SCORE], regressor.predict(test_inputs)),
            }
            for alpha, regressor in snapshot["regressors"].items()
        },
        "test_policies": policies,
        "age_groups": age_group_metrics(test["age"], test_target, decisions),
    }
    figures = ROOT / "figures"
    figures.mkdir(exist_ok=True)
    plot_coefficients(snapshot["regressors"], figures)
    plot_classification(test_target, model_scores, figures)
    if "bonuses" in validation_report:
        for name in BONUS_PLOTS:
            shutil.copyfile(work_dir / name, figures / name)
    save_artifact(ROOT / "model.joblib", artifact)
    write_json(work_dir / "test.json", report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Run the synthetic loan-risk experiments.")
    parser.add_argument("--stage", choices=["validation", "test", "all"], default="all")
    parser.add_argument("--work-dir", type=Path, default=ROOT / ".experiment")
    parser.add_argument("--bonuses", action="store_true", help="Run Train/Validation feature and learning-curve experiments.")
    args = parser.parse_args()

    csv_path = ROOT / "finance_data.csv"
    if not csv_path.is_file():
        parser.error("finance_data.csv is missing. Run python data_gen.py first.")
    if args.stage == "test" and not (args.work_dir / "frozen.joblib").is_file():
        parser.error("Frozen experiment is missing. Run --stage validation first.")
    args.work_dir.mkdir(parents=True, exist_ok=True)

    data_hash = sha256_file(csv_path)
    data = read_dataset(csv_path)
    train, validation, test = split_dataset(data)
    if args.stage in ("validation", "all"):
        prepare_experiment(data, train, validation, len(test), args.work_dir, data_hash, args.bonuses)
    if args.stage in ("test", "all"):
        evaluate_frozen(train, test, args.work_dir, data_hash)


if __name__ == "__main__":
    main()
