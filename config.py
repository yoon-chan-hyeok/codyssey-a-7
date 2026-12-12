from pathlib import Path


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
