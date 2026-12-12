"""Fit and freeze models on Train/Validation, then evaluate the held-out split."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from joblib import dump, load

from baseline import baseline_summary, choose_rule, rule_predictions
from classification import fit_classifiers, overdue_probabilities
from config import (
    COSTS, COST_UNIT, CREDIT_SCORE, DRIFT_LIMIT, DRIFT_WINDOW,
    FEATURES, MAX_HOLD_RATE, OVERDUE, ROOT, SEED, SENSITIVITY_COSTS,
)
from evaluate import classification_metrics, plot_classification, plot_coefficients
from bonuses import run_bonus_experiments
from policy import age_group_metrics, compare_policies, select_thresholds
from preprocessing import input_frame, observed_ranges, read_dataset, split_dataset, training_reference
from regression import fit_regressors, regression_metrics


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


def prepare_experiment(data, train, validation, test_indices, work_dir, data_hash, bonuses):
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
            "split": [len(train), len(validation), len(test_indices)],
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
        "train_indices": train.index.to_list(), "test_indices": test_indices.to_list(),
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


def evaluate_frozen(data, work_dir, data_hash):
    snapshot = load(work_dir / "frozen.joblib")
    if snapshot["data_sha256"] != data_hash:
        raise ValueError("CSV changed after validation. Recreate the original CSV before final evaluation.")

    train = data.loc[snapshot["train_indices"]]
    test = data.loc[snapshot["test_indices"]]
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
    if args.stage in ("validation", "all"):
        train, validation, test = split_dataset(data)
        prepare_experiment(data, train, validation, test.index, args.work_dir, data_hash, args.bonuses)
    if args.stage in ("test", "all"):
        evaluate_frozen(data, args.work_dir, data_hash)


if __name__ == "__main__":
    main()
