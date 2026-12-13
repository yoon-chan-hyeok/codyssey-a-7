"""Card-loan policy evaluation on the original split and the saved RF."""
import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import load
from pydantic import BaseModel, ConfigDict, Field, model_validator

from baseline import baseline_summary, choose_rule, rule_predictions
from classification import overdue_probabilities
from config import COSTS, FEATURES, MAX_HOLD_RATE, OVERDUE, ROOT
from policy import APPROVE, HOLD, REJECT, paired_decisions, policy_metrics, select_thresholds, single_decisions
from preprocessing import input_frame, read_dataset, split_dataset, training_reference

Amounts = dict[str, float]
MAX_AMOUNT = 1_000_000


class CostSchedule(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    false_approval: float = Field(ge=0, le=MAX_AMOUNT)
    false_rejection: float = Field(ge=0, le=MAX_AMOUNT)
    hold: float = Field(ge=0, le=MAX_AMOUNT)


class CardLoan(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    principal: float = Field(default=1000, gt=0, le=MAX_AMOUNT)
    average_principal: float = Field(default=1000, gt=0, le=MAX_AMOUNT)
    annual_rate: float = Field(default=.15, ge=0, le=1)
    loss_rate: float = Field(default=.50, ge=0, le=1)
    review_cost: float = Field(default=5, ge=0, le=MAX_AMOUNT)
    funding_cost_rate: float = Field(default=0, ge=0, le=1)

    @model_validator(mode="after")
    def validate_net_margin(self):
        if self.funding_cost_rate > self.annual_rate:
            raise ValueError("Funding cost rate must be no greater than the annual rate.")
        return self

    def costs(self, principal=None) -> Amounts:
        # The Validation population has a common reference principal.
        principal = self.average_principal if principal is None else principal
        return {
            "false_approval": self.average_principal * self.loss_rate,
            "false_rejection": principal * (self.annual_rate - self.funding_cost_rate),
            "hold": self.review_cost,
        }


class PolicyScenario(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    loan: CardLoan = Field(default_factory=CardLoan)
    custom_costs: CostSchedule | None = None
    max_hold_rate: float = Field(default=MAX_HOLD_RATE, ge=0, le=1)
    approve: float = Field(default=.17, ge=0, le=1)
    reject: float = Field(default=.76, ge=0, le=1)
    probability: float = Field(default=.20, ge=0, le=1)

    @model_validator(mode="after")
    def validate_thresholds(self):
        if self.approve >= self.reject:
            raise ValueError("The approval threshold must be lower than the rejection threshold.")
        return self


@dataclass
class ValidationRun:
    train: pd.DataFrame
    actual: np.ndarray
    rule: np.ndarray
    probabilities: np.ndarray
    thresholds: dict
    data_summary: dict

    @classmethod
    def from_csv(cls, path, artifact):
        data = read_dataset(path)
        train, validation, test = split_dataset(data)
        reference = training_reference(train)
        if (len(train), len(validation), len(test)) != (6000, 2000, 2000) or any(
            not np.allclose(list(reference[name].values()), [stats["mean"], stats["std"]])
            for name, stats in artifact["drift_reference"].items()
        ):
            raise ValueError("The CSV does not match the submitted model's split and Train statistics.")
        distribution = baseline_summary(train)
        rule = choose_rule(distribution)
        inputs = input_frame(validation)
        return cls(
            train,
            validation[OVERDUE].to_numpy(),
            rule_predictions(inputs, rule),
            overdue_probabilities(artifact["model"], inputs),
            artifact["thresholds"],
            {
                "rows": len(data), "columns": data.columns.tolist(),
                "overdue_rate": float(data[OVERDUE].mean()),
                "split": [len(train), len(validation), len(test)],
                "target_ranges": {
                    name: [float(data[name].min()), float(data[name].max())]
                    for name in data.columns if name not in FEATURES
                },
                "medians": distribution, "rule": rule,
            },
        )


def expected_actions(probabilities, costs):
    return np.stack((
        probabilities * costs["false_approval"],
        np.broadcast_to(costs["hold"], np.shape(probabilities)),
        (1 - probabilities) * costs["false_rejection"],
    ))


def policy_calculation(scenario):
    portfolio = scenario.loan.costs()
    applicant = scenario.loan.costs(scenario.loan.principal)
    loss, gain = applicant["false_approval"], applicant["false_rejection"]
    probability = scenario.probability
    actions = (APPROVE, HOLD, REJECT)
    effective = applicant if scenario.custom_costs is None else scenario.custom_costs.model_dump()
    expected = expected_actions(probability, effective)
    return {
        "cardloan_portfolio_costs": portfolio,
        "applicant_cardloan_costs": applicant,
        "evaluation_costs": portfolio if scenario.custom_costs is None else effective,
        "expected_costs": dict(zip(actions, expected.tolist())),
        "threshold_decision": paired_decisions(probability, scenario.approve, scenario.reject).item(),
        "least_expected_cost_action": actions[int(np.argmin(expected))],
        "expected_approval_profit": (1 - probability) * gain - probability * loss,
        "breakeven_probability": gain / (gain + loss) if gain + loss else None,
    }


def evaluate_scenario(run, scenario):
    calculation = policy_calculation(scenario)
    costs = calculation["evaluation_costs"]
    actual, probabilities, official = run.actual, run.probabilities, run.thresholds
    selected = None
    grid_warning = None
    try:
        selected = select_thresholds(actual, probabilities, costs, scenario.max_hold_rate)
    except ValueError as exc:
        grid_warning = str(exc)
    unconstrained = select_thresholds(actual, probabilities, costs, 1)
    choices = [
        ("rule", {}, single_decisions(run.rule, .5)),
        ("rf_default", {"single": .5}, single_decisions(probabilities, .5)),
        ("official_single", {"single": official["single"]}, single_decisions(probabilities, official["single"])),
        ("official_dual", official, paired_decisions(probabilities, official["approve"], official["reject"])),
        ("selected_single", {"single": unconstrained["single"]}, single_decisions(probabilities, unconstrained["single"])),
        ("selected_dual_unlimited", unconstrained, paired_decisions(probabilities, unconstrained["approve"], unconstrained["reject"])),
        ("manual_dual", {"approve": scenario.approve, "reject": scenario.reject},
         paired_decisions(probabilities, scenario.approve, scenario.reject)),
        ("expected_minimum", {}, np.array([APPROVE, HOLD, REJECT])[expected_actions(probabilities, costs).argmin(axis=0)]),
    ]
    if selected is not None:
        choices.insert(5, ("selected_dual", selected, paired_decisions(probabilities, selected["approve"], selected["reject"])))
    return {
        **calculation,
        "sample_size": len(actual),
        "positive_count": int(actual.sum()),
        "max_hold_rate": scenario.max_hold_rate,
        "selected_thresholds": selected,
        "grid_warning": grid_warning,
        "histogram": np.histogram(probabilities, bins=20, range=(0, 1))[0].tolist(),
        "rows": {
            name: {
                "thresholds": limits,
                "official_cost": policy_metrics(actual, actions, COSTS)["average_cost"],
                "cardloan_cost": policy_metrics(actual, actions, calculation["cardloan_portfolio_costs"])["average_cost"],
                **policy_metrics(actual, actions, costs),
            }
            for name, limits, actions in choices
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--principal", type=float, default=1000)
    parser.add_argument("--average-principal", type=float, default=1000)
    parser.add_argument("--annual-rate", type=float, default=.15, help="Decimal, 0.15 means 15%%.")
    parser.add_argument("--loss-rate", type=float, default=.50)
    parser.add_argument("--review-cost", type=float, default=5)
    parser.add_argument("--funding-cost-rate", type=float, default=0)
    parser.add_argument("--max-hold-rate", type=float, default=MAX_HOLD_RATE)
    args = vars(parser.parse_args())
    cap = args.pop("max_hold_rate")
    scenario = PolicyScenario(loan=CardLoan(**args), max_hold_rate=cap)
    run = ValidationRun.from_csv(ROOT / "finance_data.csv", load(ROOT / "model.joblib"))
    print(json.dumps({"dataset": run.data_summary, **evaluate_scenario(run, scenario)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
