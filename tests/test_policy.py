import unittest
from unittest.mock import patch

import numpy as np

from policy import compare_policies, paired_decisions, policy_metrics, select_thresholds, single_decisions


class PolicyTests(unittest.TestCase):
    def test_boundary_semantics(self):
        probabilities = [0.19, 0.20, 0.50, 0.70, 0.71]
        self.assertEqual(
            paired_decisions(probabilities, 0.20, 0.70).tolist(),
            ["approve", "hold", "hold", "hold", "reject"],
        )
        self.assertEqual(single_decisions([0.49, 0.5], 0.5).tolist(), ["approve", "reject"])

    def test_only_errors_and_reviews_cost_money(self):
        actual = [0, 1, 0, 1, 1, 0]
        decisions = np.array(["approve", "reject", "reject", "approve", "hold", "hold"])
        result = policy_metrics(actual, decisions, {"false_approval": 100, "false_rejection": 20, "hold": 5})
        self.assertAlmostEqual(result["average_cost"], 130 / 6)
        self.assertAlmostEqual(sum(result[key] for key in ("approval_rate", "hold_rate", "rejection_rate")), 1)

    def test_threshold_search_matches_brute_force_with_capacity(self):
        probabilities = np.array([0.0, 0.25, 0.25, 0.45, 0.50, 0.75, 0.90, 1.0])
        actual = np.array([0, 0, 0, 1, 0, 1, 0, 1])
        costs = {"false_approval": 100, "false_rejection": 20, "hold": 5}
        max_hold_rate = 0.375
        grid = np.linspace(0, 1, 5)
        choices = []
        for lower in grid:
            for upper in grid[grid > lower]:
                stats = policy_metrics(actual, paired_decisions(probabilities, lower, upper), costs)
                if stats["hold_rate"] <= max_hold_rate:
                    choices.append((stats["average_cost"], stats["hold_rate"], lower, upper))
        expected = min(choices)
        with patch("policy.THRESHOLD_STEPS", 4):
            thresholds = select_thresholds(actual, probabilities, costs, max_hold_rate)
        self.assertEqual((thresholds["approve"], thresholds["reject"]), expected[2:])
        scores, _ = compare_policies(actual, actual, probabilities, thresholds, costs)
        self.assertEqual(scores["RF dual"]["average_cost"], expected[0])
