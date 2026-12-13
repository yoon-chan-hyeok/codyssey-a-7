import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from joblib import load

from app import app

EXAMPLE = {
    "age": 45, "annual_income": 5000, "spending_score": 50, "debt_ratio": 0.50,
    "credit_card_count": 5, "overdue_count_6m": 0,
}


class ApiTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.log = Path(temporary.name) / "decisions.jsonl"
        self.enterContext(patch.object(app.state, "log_path", self.log))
        self.loader = self.enterContext(patch("app.load", wraps=load))
        self.client = self.enterContext(TestClient(app))
        model = app.state.artifact["model"]
        self.inference = self.enterContext(patch.object(model, "predict_proba", wraps=model.predict_proba))

    def test_empty_normal_log_and_drift(self):
        self.assertEqual(self.client.get("/drift").json(), {
            "checked_requests": 0, "features": [], "flagged_features": [],
        })
        response = self.client.post("/predict", json=EXAMPLE)
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertGreaterEqual(result["probability"], 0)
        self.assertLessEqual(result["probability"], 1)
        self.assertIn(result["decision"], ["approve", "hold", "reject"])
        record = json.loads(self.log.read_text(encoding="utf-8"))
        self.assertEqual(record["input"], EXAMPLE)
        self.assertEqual(record["probability"], result["probability"])
        self.assertEqual(record["decision"], result["decision"])
        self.assertIsNotNone(datetime.fromisoformat(record["timestamp"]).tzinfo)
        drift = self.client.get("/drift").json()
        self.assertEqual(drift["checked_requests"], 1)
        self.assertEqual(len(drift["features"]), 6)
        self.loader.assert_called_once()
        self.inference.assert_called_once()

    def test_invalid_inputs_never_call_or_log_prediction(self):
        missing = {key: value for key, value in EXAMPLE.items() if key != "age"}
        invalid = [missing] + [
            {**EXAMPLE, name: value}
            for name, value in [
                ("age", 45.0), ("age", True), ("age", 999), ("age", "45"),
                ("annual_income", None), ("debt_ratio", "0.50"), ("debt_ratio", True),
                ("credit_score", 500), ("is_overdue", 0), ("unknown", 1),
            ]
        ]
        for case in invalid:
            with self.subTest(case=case):
                self.assertEqual(self.client.post("/predict", json=case).status_code, 422)
        int_fields = {"age", "spending_score", "credit_card_count", "overdue_count_6m"}
        for field, (minimum, maximum) in app.state.artifact["input_ranges"].items():
            if field in int_fields:
                candidates = int(minimum) - 1, int(maximum) + 1
            else:
                candidates = minimum - 0.01, maximum + 0.01
            for value in candidates:
                with self.subTest(field=field, value=value):
                    response = self.client.post("/predict", json={**EXAMPLE, field: value})
                    self.assertEqual(response.status_code, 422)
                    issue = response.json()["detail"][0]
                    self.assertEqual(issue["loc"], ["body", field])
                    self.assertEqual(issue["type"], "out_of_observed_range")
        for number in [float("nan"), float("inf"), float("-inf")]:
            raw = json.dumps({**EXAMPLE, "debt_ratio": number})
            response = self.client.post("/predict", content=raw, headers={"Content-Type": "application/json"})
            self.assertEqual(response.status_code, 422)
        self.inference.assert_not_called()
        self.assertFalse(self.log.exists())

    def test_inclusive_ranges_and_shift_from_synthetic_requests(self):
        limits = app.state.artifact["input_ranges"]
        int_fields = {"age", "spending_score", "credit_card_count", "overdue_count_6m"}
        for side in (0, 1):
            payload = {name: int(bounds[side]) if name in int_fields else bounds[side] for name, bounds in limits.items()}
            self.assertEqual(self.client.post("/predict", json=payload).status_code, 200)
        shifted = {**EXAMPLE, "age": int(limits["age"][1])}
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: self.client.post("/predict", json=shifted), range(10)))
        self.assertTrue(all(response.status_code == 200 for response in results))
        lines = self.log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len([json.loads(line) for line in lines]), 12)
        report = self.client.get("/drift").json()
        self.assertEqual(report["checked_requests"], 12)
        self.assertIn("age", report["flagged_features"])
        self.assertEqual(self.inference.call_count, 12)
