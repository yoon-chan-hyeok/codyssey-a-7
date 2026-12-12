# Loan Risk Decision System

합성 금융 데이터 기반 교육용 프로젝트. 입력 변수 6개를 이용해 신용점수 회귀, 연체 분류, 비용 민감형 심사 정책, 예측 API와 입력 변화 모니터링을 구현한다. 실제 대출 심사에 사용하기 위한 시스템이 아니다.

> 초기 개발 문서: 아래 파일명과 실행법은 계획이며, 아직 실행·학습·서빙 결과가 없다. 실제 수행 후 업데이트한다.

## 실행 방법 (계획)

Python 3.10 이상. 실제 의존성 버전은 설치 후 `requirements.txt`에 기록한다.

```bash
pip install -r requirements.txt
python data_gen.py
python train.py
uvicorn app:app --port 8000
```

별도 터미널에서 `curl http://localhost:8000/drift`를 호출한다. 실제 학습 CLI 옵션은 구현에 맞춰 갱신한다. `finance_data.csv`는 제공 생성 코드로 로컬 생성하며 Git에 포함하지 않는다.

## 구현 및 검증 계획

| ID | 검증 대상 | 예정 구현 위치 | 실제 확인 결과 |
|---|---|---|---|
| R1.1 | 제공 생성 코드 및 CSV 제외 | data_gen.py, .gitignore | 미검증 |
| R1.2 | 의존성 버전 기록 | requirements.txt | 미검증 |
| R1.3 | README 개요·실행법·요구사항 점검표 | README.md | 미검증 |
| R1.4 | 점검표 선행 커밋 | Git | 미검증 |
| R2.1 | 비학습 규칙 기반 baseline | baseline.py | 미검증 |
| R3.1 | 스케일링 모듈화 | preprocessing.py | 미검증 |
| R3.2 | 분할 고정 | preprocessing.py | 미검증 |
| R3.3 | 누수 방지 | preprocessing.py, train.py | 미검증 |
| R4.1 | 6개 입력 → credit_score 회귀 | regression.py | 미검증 |
| R4.2 | 서로 크게 다른 Alpha 3개 | regression.py, figures/ | 미검증 |
| R4.3 | 회귀 성능 | regression.py, README.md | 미검증 |
| R5.1 | 6개 입력 → is_overdue 분류 | classification.py | 미검증 |
| R5.2 | 불균형 처리 | classification.py | 미검증 |
| R5.3 | 분류 시각화 | evaluate.py, figures/ | 미검증 |
| R6.1 | RF 튜닝 | classification.py | 미검증 |
| R6.2 | 같은 Test Set 비교 | evaluate.py, README.md | 미검증 |
| R7.1 | 비용 사전 정의 | config.py, README.md | 미검증 |
| R7.2 | 보류 비용 및 정답 비용 | policy.py | 미검증 |
| R7.3 | RF 두 임계값 선택 | policy.py, README.md | 미검증 |
| R7.4 | Test 독립성 | train.py, policy.py | 미검증 |
| R7.5 | 정책 3개 이상 비교 | policy.py, README.md | 미검증 |
| R7.6 | 정책 결과 표 | README.md | 미검증 |
| R7.7 | 배포 정책 및 민감도 | README.md | 미검증 |
| R8.1 | 배포 아티팩트 | model.joblib | 미검증 |
| R8.2 | 시작 시 1회 로딩 | app.py | 미검증 |
| R8.3 | POST /predict | app.py | 미검증 |
| R8.4 | 입력 검증 | app.py, tests/ | 미검증 |
| R8.5 | 판정 로그 | decisions.jsonl | 미검증 |
| R8.6 | GET /drift | monitoring.py, app.py | 미검증 |
| R8.7 | 드리프트 규칙 | README.md, model.joblib | 미검증 |
| R8.8 | 드리프트 예외 | tests/, README.md | 미검증 |

## 실험 설정 및 결과 (실행 후 작성)

- 데이터 크기, 연체 비율, 분할 비율 및 전처리: 미측정
- 규칙 기반 조건과 선정 근거: 미정
- 회귀 Alpha, 계수 변화 그림, Train/Test 오차: 미측정
- 분류 불균형 처리, RF 탐색 조합 및 평가 그래프: 미측정

| 모델 | Accuracy | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| 규칙 기반 | 미측정 | 미측정 | 미측정 | 미측정 |
| 단일 모델 | 미측정 | 미측정 | 미측정 | 미측정 |
| Random Forest | 미측정 | 미측정 | 미측정 | 미측정 |

## 비용 및 심사 정책 (사용자가 직접 이유 작성)

비용은 정책 탐색 결과를 보기 전에 확정한다.

| 항목 | 설정값 | 본인 선정 이유 |
|---|---|---|
| 잘못 승인 | 미정 | 미작성 |
| 잘못 거절 | 미정 | 미작성 |
| 보류 | 미정 | 미작성 |
| 비용 단위/수동 심사 용량 | 미정 | 미작성 |

승인/거절 임계값, 결정 방식, Validation 근거: 미정. Test 재조정 금지.

| 정책 | 승인율 | 보류율 | 거절율 | 신청 1건당 평균 비용 |
|---|---|---|---|---|
| 규칙 기반 | 미측정 | 미측정 | 미측정 | 미측정 |
| RF 단일 경계 | 미측정 | 미측정 | 미측정 | 미측정 |
| RF 이중 경계 | 미측정 | 미측정 | 미측정 | 미측정 |

배포 정책 선정 이유, 다른 정책이 유리해지는 비용 가정 및 age 편향 고려: 미작성.

## API 및 드리프트

- `POST /predict`: 6개 변수, 확률 및 판정. 정상·잘못된 요청 결과: 미검증.
- `GET /drift`: 최근 요청과 학습 기준 비교. 실제 출력: 미검증.
- 드리프트 측정법/단위/최근 요청 수/판정 기준과 본인 이유: 미정.
- JSONL 로그 및 입력 검증: 미검증.

## 실제 실행 증거와 한계

실행 명령 및 stdout, 응답 JSON을 직접 확인하여 텍스트 코드 블록으로 기록한다. 미완료 항목은 사실대로 표시한다.
