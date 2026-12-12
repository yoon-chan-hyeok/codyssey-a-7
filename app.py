# 예측 API 서버 뼈대 코드
# 두 경로(POST /predict, GET /drift)와 요청 형식의 틀만 담았다.
# [직접 구현] 표시가 있는 곳은 직접 작성한다.
#   - 시작할 때 model.joblib 읽기
#   - 입력 검증(변수별 범위, 정해지지 않은 열의 거절)
#   - 연체 확률 계산과 approve, hold, reject 판정
#   - decisions.jsonl 기록
#   - 데이터 드리프트 계산
# 실행: uvicorn app:app --port 8000

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="대출 심사 예측 API")


class LoanApplication(BaseModel):
    """신청 한 건의 입력 변수 6개 (finance_data.csv 의 열 이름과 같음)"""

    # [직접 구현] 변수별 허용 범위와 정해지지 않은 열의 처리를 정한다.
    age: int
    annual_income: float
    spending_score: int
    debt_ratio: float
    credit_card_count: int
    overdue_count_6m: int


# [직접 구현] 앱이 시작할 때 model.joblib 을 한 번 읽어 둔다.
# (FastAPI 의 lifespan 또는 모듈을 불러올 때 읽는 방식 가운데 하나를 선택)


@app.post("/predict")
def predict(application: LoanApplication):
    # [직접 구현] 연체 확률 probability 를 계산하고,
    # 승인 임계값과 거절 임계값으로 decision(approve, hold, reject)을 정해 반환한다.
    # 판정한 요청은 입력값, 연체 확률, 판정, 시각을 decisions.jsonl 에 한 줄로 남긴다.
    raise HTTPException(status_code=501, detail="predict 를 직접 구현한다")


@app.get("/drift")
def drift():
    # [직접 구현] decisions.jsonl 의 최근 요청 입력과 학습 데이터를 변수별로 비교해
    # 데이터 드리프트 정도와 판정 기준을 넘은 변수를 반환한다.
    raise HTTPException(status_code=501, detail="drift 를 직접 구현한다")
