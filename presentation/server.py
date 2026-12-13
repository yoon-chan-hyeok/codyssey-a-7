"""Local, offline presentation server using the submitted model and handlers."""
import json
import re
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from joblib import load

from app import drift, predict, validation_error
from classification import overdue_probabilities
from config import FEATURES, ROOT, SEED
from monitoring import LOG_LOCK, append_decision, summarize_drift
from policy import paired_decisions
from preprocessing import input_frame
from presentation.experiment import PolicyScenario, ValidationRun, evaluate_scenario, policy_calculation

STATIC = Path(__file__).with_name("static")
WORK = ROOT / ".experiment"
FIGURES = (
    "feature_distribution.png", "correlation_matrix.png", "confusion_matrix.png", "roc_curve.png",
    "pr_curve.png", "regression_coefficients.png", "learning_curve.png",
)
PUBLIC_FILES = {
    "README.md", "docs/VERIFICATION.md", "docs/CARD_LOAN_EXPERIMENT.md", "requirements.txt", ".gitignore",
    "data_gen.py", "preprocessing.py", "baseline.py", "classification.py", "regression.py", "evaluate.py",
    "policy.py", "monitoring.py", "train.py", "app.py", "bonuses.py", "model.joblib", "decisions.jsonl",
    "tests/test_api.py", "tests/test_drift.py", "tests/test_policy.py", "tests/test_cardloan.py",
    "presentation/experiment.py", "presentation/server.py",
}
EXAMPLES = {
    "approve": [50, 4925, 90, .06, 7, 1],
    "hold": [50, 3406, 54, .29, 1, 1],
    "reject": [25, 2161, 7, .78, 2, 0],
}


@asynccontextmanager
async def lifespan(application):
    WORK.mkdir(exist_ok=True)
    application.state.artifact = load(ROOT / "model.joblib")
    try:
        application.state.validation = ValidationRun.from_csv(ROOT / "finance_data.csv", application.state.artifact)
        application.state.data_error = None
    except (FileNotFoundError, ValueError) as exc:
        application.state.validation = None
        application.state.data_error = (
            "finance_data.csv를 확인하세요. 같은 폴더에서 python data_gen.py를 실행하고 서버를 다시 시작하세요."
        ) if isinstance(exc, FileNotFoundError) else str(exc)
    yield


app = FastAPI(title="대출 심사 발표용 API", lifespan=lifespan)
app.state.log_path = WORK / "presentation-decisions.jsonl"
app.add_exception_handler(RequestValidationError, validation_error)
app.add_api_route("/predict", predict, methods=["POST"])
app.add_api_route("/drift", drift, methods=["GET"])
app.mount("/assets", StaticFiles(directory=STATIC), name="assets")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/figures/{name}", include_in_schema=False)
def figure(name: str):
    path = ROOT / "figures" / name
    if name not in FIGURES or not path.is_file():
        raise HTTPException(404, "등록된 그래프 파일을 찾을 수 없습니다.")
    return FileResponse(path)


@app.get("/evidence/{name:path}", include_in_schema=False)
def evidence(name: str):
    path = ROOT / name
    if name not in PUBLIC_FILES or not path.is_file():
        raise HTTPException(404, "공개 산출물을 찾을 수 없습니다.")
    if name == "model.joblib":
        return FileResponse(path, filename=path.name)
    return FileResponse(path, media_type="text/plain")


def official_test_report():
    local_report = WORK / "test.json"
    if local_report.is_file():
        return json.loads(local_report.read_text(encoding="utf-8")), ".experiment/test.json"
    document = ROOT / "docs" / "VERIFICATION.md"
    if document.is_file():
        match = re.search(r"^## 고정 Test 평가\s*\n.*?^\x60\x60\x60text\n(.*?)^\x60\x60\x60", document.read_text(encoding="utf-8"), re.M | re.S)
        if match:
            return json.loads(match.group(1)), "docs/VERIFICATION.md"
    return None, "공식 Test JSON 미확인"


@app.get("/api/project")
def project(request: Request):
    state = request.app.state
    run = state.validation
    report, report_source = official_test_report()
    validation_report = WORK / "validation.json"
    validation_evidence = json.loads(validation_report.read_text(encoding="utf-8")) if validation_report.is_file() else None
    artifact = state.artifact
    return {
        "dataset": run.data_summary if run else None,
        "data_error": state.data_error,
        "ranges": artifact["input_ranges"],
        "reference": artifact["drift_reference"],
        "thresholds": artifact["thresholds"],
        "drift_window": artifact["drift_window"],
        "drift_limit": artifact["drift_limit"],
        "official_test": report,
        "test_source": report_source,
        "validation_report": validation_evidence,
        "examples": {action: dict(zip(FEATURES, values)) for action, values in EXAMPLES.items()},
    }


@app.post("/api/calculation")
def calculation(scenario: PolicyScenario):
    return policy_calculation(scenario)


@app.post("/api/policy")
def compare(scenario: PolicyScenario, request: Request):
    state = request.app.state
    if state.validation is None:
        raise HTTPException(503, state.data_error)
    return evaluate_scenario(state.validation, scenario)


@app.get("/api/demo/log")
def demo_log(request: Request):
    path = request.app.state.log_path
    with LOG_LOCK:
        try:
            with path.open(encoding="utf-8") as stream:
                return {"path": ".experiment/presentation-decisions.jsonl", "last": next(iter(deque(stream, maxlen=1)), None)}
        except FileNotFoundError:
            return {"path": ".experiment/presentation-decisions.jsonl", "last": None}


@app.get("/api/demo/drift")
def demo_drift(request: Request):
    state = request.app.state
    if state.validation is None:
        raise HTTPException(503, state.data_error)
    artifact = state.artifact
    reference, window, limit = (artifact[key] for key in ("drift_reference", "drift_window", "drift_limit"))
    sample = input_frame(state.validation.train).sample(n=window, random_state=SEED).copy()
    shifted = sample.copy()
    for feature in ("age", "debt_ratio"):
        shifted[feature] = shifted[feature].clip(lower=artifact["input_ranges"][feature][1])
    shifted["age"] = shifted["age"].astype(int)
    thresholds = artifact["thresholds"]
    result = {}
    with TemporaryDirectory(prefix="drift-simulation-", dir=WORK) as temporary:
        for name, frame in (("train_sample", sample), ("shifted", shifted)):
            path = Path(temporary) / f"{name}.jsonl"
            scores = overdue_probabilities(artifact["model"], frame)
            actions = paired_decisions(scores, thresholds["approve"], thresholds["reject"])
            for inputs, probability, decision in zip(frame.to_dict(orient="records"), scores, actions):
                append_decision(path, {
                    "timestamp": datetime.now(timezone.utc).isoformat(), "input": inputs,
                    "probability": float(probability), "decision": decision,
                })
            result[name] = summarize_drift(path, reference, window, limit)
    return result
