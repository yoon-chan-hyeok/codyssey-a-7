import math

from config import FEATURES, OVERDUE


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
