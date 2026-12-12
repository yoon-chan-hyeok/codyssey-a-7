import tempfile
import unittest
from pathlib import Path

from monitoring import append_decision, summarize_drift


class DriftTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "decisions.jsonl"
        self.reference = {"age": {"mean": 45.0, "std": 5.0}, "constant": {"mean": 2.0, "std": 0.0}}

    def log(self, age, constant=2):
        append_decision(self.path, {"input": {"age": age, "constant": constant}})

    def test_empty_and_short_window(self):
        self.assertEqual(summarize_drift(self.path, self.reference, 100, 1), {
            "checked_requests": 0, "features": [], "flagged_features": [],
        })
        self.log(50)
        result = summarize_drift(self.path, self.reference, 100, 1)
        self.assertEqual(result["checked_requests"], 1)
        self.assertEqual(result["features"][0]["drift"], 1.0)
        self.assertEqual(result["flagged_features"], [])

    def test_recent_window_skips_incomplete_rows_and_flags_signed_shift(self):
        self.log(63)
        self.log(30)
        self.log(32, constant=3)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write('{"input":\n')
        result = summarize_drift(self.path, self.reference, 2, 1)
        self.assertEqual(result["checked_requests"], 2)
        self.assertAlmostEqual(result["features"][0]["drift"], -2.8)
        self.assertIsNone(result["features"][1]["drift"])
        self.assertEqual(result["flagged_features"], ["age", "constant"])
