import numpy as np
import pandas as pd

from config import THRESHOLD_STEPS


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
