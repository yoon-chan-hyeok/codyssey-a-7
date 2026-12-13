import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from config import ROOT
from presentation import server
from presentation.experiment import CardLoan, PolicyScenario, policy_calculation


class CardLoanTests(unittest.TestCase):
    def test_per_applicant_economics_and_portfolio_costs_are_separate(self):
        scenario = PolicyScenario(loan=CardLoan(principal=500, funding_cost_rate=.05))
        result = policy_calculation(scenario)
        self.assertEqual(result["cardloan_portfolio_costs"]["false_approval"], 500)
        self.assertAlmostEqual(result["applicant_cardloan_costs"]["false_rejection"], 50)
        self.assertAlmostEqual(result["cardloan_portfolio_costs"]["false_rejection"], 100)
        self.assertAlmostEqual(result["expected_costs"]["approve"], 100)
        self.assertAlmostEqual(result["expected_approval_profit"], -60)
        self.assertAlmostEqual(result["breakeven_probability"], 1 / 11)

    def test_scenario_and_demo_do_not_write_submitted_artifacts(self):
        protected_paths = [ROOT / name for name in ("model.joblib", "decisions.jsonl")]
        official_report = ROOT / ".experiment" / "test.json"
        if official_report.is_file():
            protected_paths.append(official_report)
        hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected_paths}

        with tempfile.TemporaryDirectory() as temporary:
            scratch = Path(temporary)
            subprocess.run(
                [sys.executable, str(ROOT / "data_gen.py")], cwd=scratch, capture_output=True, check=True,
            )
            from_csv = server.ValidationRun.from_csv
            working_log = scratch / "demo.jsonl"
            with (
                patch.object(server, "WORK", scratch),
                patch.object(server.app.state, "log_path", working_log),
                patch.object(server.ValidationRun, "from_csv", side_effect=lambda _, artifact: from_csv(scratch / "finance_data.csv", artifact)),
                TestClient(server.app) as client,
            ):
                self.assertEqual(client.get("/").status_code, 200)
                self.assertEqual(client.get("/drift").json()["checked_requests"], 0)
                report = client.post("/api/policy", json={})
                self.assertEqual(report.status_code, 200)
                results = report.json()
                self.assertEqual(results["sample_size"], 2000)
                self.assertEqual(results["positive_count"], 240)
                self.assertEqual(results["selected_thresholds"], {"single": .49, "approve": .25, "reject": .85})
                official = results["rows"]["official_dual"]
                cardloan = results["rows"]["selected_dual"]
                self.assertAlmostEqual(official["official_cost"], 2.41)
                self.assertAlmostEqual(official["cardloan_cost"], 9.825)
                self.assertAlmostEqual(cardloan["cardloan_cost"], 8.835)
                self.assertFalse(working_log.exists())
                self.assertEqual(client.post("/api/policy", json={"approve": .9}).status_code, 422)
                examples = client.get("/api/project").json()["examples"]
                for expected, payload in examples.items():
                    self.assertEqual(client.post("/predict", json=payload).json()["decision"], expected)
                self.assertEqual(client.post("/predict", json={}).status_code, 422)
                drift = client.get("/drift").json()
                self.assertEqual(drift["checked_requests"], 3)
                self.assertEqual(len(drift["features"]), 6)
                simulated = client.get("/api/demo/drift").json()
                self.assertEqual(simulated["shifted"]["checked_requests"], 100)
                self.assertIn("age", simulated["shifted"]["flagged_features"])
                self.assertEqual(client.get("/drift").json(), drift)
                self.assertEqual(client.get("/evidence/.git/config").status_code, 404)
                self.assertEqual(client.get("/evidence/README.md").status_code, 200)
        self.assertEqual({path: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected_paths}, hashes)
