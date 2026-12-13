# 실행: uvicorn app:app --port 8000

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from joblib import load
from pydantic import BaseModel, ConfigDict

from classification import overdue_probabilities
from monitoring import append_decision, summarize_drift
from policy import paired_decisions

ROOT = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(app):
    app.state.artifact = load(app.state.artifact_path)
    yield


app = FastAPI(title="대출 심사 예측 API", lifespan=lifespan)
app.state.artifact_path = ROOT / "model.joblib"
app.state.log_path = ROOT / "decisions.jsonl"


class LoanApplication(BaseModel):
    """신청 한 건의 입력 변수 6개 (finance_data.csv의 열과 동일)."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    age: int
    annual_income: float
    spending_score: int
    debt_ratio: float
    credit_card_count: int
    overdue_count_6m: int


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Omit raw inputs so that invalid values such as NaN cannot break JSON encoding.
    issues = [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": issues})


@app.post("/predict")
def predict(application: LoanApplication, request: Request):
    artifact = request.app.state.artifact
    inputs = application.model_dump()
    errors = []
    for name, value in inputs.items():
        minimum, maximum = artifact["input_ranges"][name]
        if not minimum <= value <= maximum:
            errors.append({
                "loc": ["body", name], "msg": f"Must be between {minimum:g} and {maximum:g} (inclusive)",
                "type": "out_of_observed_range",
            })
    if errors:
        raise HTTPException(status_code=422, detail=errors)

    frame = pd.DataFrame([inputs], columns=list(artifact["features"]))
    probability = float(overdue_probabilities(artifact["model"], frame)[0])
    thresholds = artifact["thresholds"]
    decision = paired_decisions(probability, thresholds["approve"], thresholds["reject"]).item()
    result = {"probability": probability, "decision": decision}
    append_decision(request.app.state.log_path, {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "input": inputs,
        **result,
    })
    return result


@app.get("/drift")
def drift(request: Request):
    artifact = request.app.state.artifact
    return summarize_drift(
        request.app.state.log_path,
        artifact["drift_reference"],
        artifact["drift_window"],
        artifact["drift_limit"],
    )
