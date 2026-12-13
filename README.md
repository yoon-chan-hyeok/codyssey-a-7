# Loan Risk Decision System

합성 금융 데이터의 입력 변수 6개로 신용점수를 예측하고, 연체 위험을 분류해 승인·보류·거절을 제안한다. FastAPI는 입력 검증, 판정 기록, 입력 분포의 평균 이동 감시를 제공한다. 교육용으로 만들었다.

## 제출 안내

과제 포털의 해당 미션에 개인 공개 GitHub 저장소 URL을 등록한다. 제출할 저장소는 [yoon-chan-hyeok/codyssey-a-7](https://github.com/yoon-chan-hyeok/codyssey-a-7)이다. 제출 전에 아래 명령을 직접 재실행하고, 비용·심사 정책·드리프트 설정에 대한 본인 선정 이유를 확인한다.

## 실행 방법

Windows PowerShell과 Python 3.12.7에서 검증했다. 아래 두 학습 명령은 순서대로 실행한다. Validation에서 학습 모델과 정책을 저장하고, Test에서는 저장된 모델과 데이터 인덱스를 읽어 평가한다.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py data_gen.py
& $py train.py --stage validation --bonuses
& $py train.py --stage test
& $py -m unittest discover -s tests -v
& $py -m uvicorn app:app --host 127.0.0.1 --port 8000
```

`python train.py --stage all --bonuses`로 두 학습 단계를 이어서 실행할 수 있다. `data_gen.py`가 만든 `finance_data.csv`는 Git에서 제외한다. 저장된 학습 상태와 상세 실행 리포트는 `.experiment/`에 기록한다. API는 생성한 `model.joblib`을 사용한다.

## 데이터와 실험 설계

- 생성 데이터 **10,000행**, 연체 **12.01%**, 결측 및 완전 중복 행 각각 0개. `is_overdue`를 기준으로 층화하여 Train 6,000건, Validation 2,000건, Test 2,000건으로 분리했다. 시드는 42다.
- 입력은 `age`, `annual_income`, `spending_score`, `debt_ratio`, `credit_card_count`, `overdue_count_6m`이다. 회귀의 `credit_score`와 분류의 `is_overdue`는 두 실험에서 특성에서 제외한다.
- Lasso와 로지스틱 회귀는 Pipeline 내부에서 표준화한다. Random Forest는 원래 척도의 입력을 사용한다. 전처리와 모델은 Train 또는 각 CV의 학습 폴드에서만 적합한다. 전체 CSV에서 얻는 입력 최솟값·최댓값은 API 범위 검증에만 사용한다.
- 단일 분류기는 `LogisticRegression`, 앙상블은 `RandomForestClassifier`를 사용하며 둘 다 `class_weight="balanced"`를 적용했다. RF는 트리 수 100/200, 최대 깊이 5/10/무제한, 리프 최소 표본 수 1/5로 12개 조합을 탐색했다. 5-fold 층화 CV의 AP로 선택한 RF는 트리 200개, 깊이 10, 리프 최소 5건이며 평균 CV AP는 **0.6733**이다.

### 규칙 기반 분류

Train의 정상·연체 중앙값에서 소득, 부채비율, 최근 연체의 방향이 드러났다. 두 집단의 중앙값 중간점을 조건에 사용하고, 횟수는 정수 단위로 올렸다. 세 조건 중 두 개 이상을 만족하면 연체로 분류한다.

| 입력 | 정상 중앙값 | 연체 중앙값 | 기준 |
|---|---:|---:|---|
| 연 소득 | 5,230 | 2,770 | 4,000만 원 이하 |
| 부채비율 | 0.47 | 0.72 | 0.59 이상 |
| 최근 6개월 연체 횟수 | 0 | 1 | 1회 이상 |

### 동일 Test 2,000건에 대한 분류 성능

| 모델 | Accuracy | F1 | ROC-AUC | PR-AUC | AP | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| 규칙 기반 | 0.7655 | 0.4640 | 0.8002 | 0.5920 | 0.2889 | 0.3197 | 0.8458 |
| 로지스틱 회귀 | 0.8780 | 0.6314 | 0.9500 | 0.6847 | 0.6864 | 0.4953 | 0.8708 |
| Random Forest | 0.8960 | 0.6486 | 0.9421 | 0.6563 | 0.6575 | 0.5455 | 0.8000 |

ML의 기본 분류 임계값은 0.5다. 이 기준에서 RF의 F1이 가장 높고, 순위 성능을 나타내는 ROC-AUC와 AP는 로지스틱 회귀가 더 높다. Test 연체는 240건이므로 정상으로만 예측해도 Accuracy는 88%다. RF 혼동행렬은 정상 1,600건과 연체 192건을 맞혔고, 정상 160건과 연체 48건을 틀렸다. PR 그림은 관측점을 직선으로 연결하며, PR-AUC는 이 선의 사다리꼴 면적이다. AP는 Recall 증가량으로 가중한 Precision이다. 0/1만 반환하는 규칙은 비자명한 운영점이 한 개라 사다리꼴 PR-AUC가 보간의 영향을 크게 받는다. 규칙의 PR-AUC 0.5920을 해석할 때 AP 0.2889와 실제 Precision 0.3197을 함께 확인한다.

[혼동행렬](figures/confusion_matrix.png) · [ROC 곡선](figures/roc_curve.png) · [PR 곡선](figures/pr_curve.png)

### 신용점수 회귀

| Lasso alpha | Train RMSE | Test RMSE | Test MAE | Test R² |
|---:|---:|---:|---:|---:|
| 0.01 | 29.4459 | 30.1118 | 23.9241 | 0.8613 |
| 1.0 | 29.4992 | 30.2132 | 23.9696 | 0.8604 |
| 100.0 | 79.4390 | 80.8667 | 64.7233 | -0.0002 |

[표준화 특성의 Lasso 계수 변화](figures/regression_coefficients.png). Alpha 100에서는 규제가 강해져 기울기 계수가 모두 0이 되었고, Test 오차가 커졌다.

표준화된 6개 입력에서 학습한 Lasso 기울기 계수다.

| Alpha | age | annual_income | spending_score | debt_ratio | credit_card_count | overdue_count_6m |
|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | -0.3462 | 58.0878 | 0.0465 | -28.5633 | 0.0162 | -35.4837 |
| 1 | 0.0000 | 57.1064 | 0.0000 | -27.5562 | 0.0000 | -34.4911 |
| 100 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## 비용과 심사 정책

Validation 정책 탐색 전에 다음 합성 시나리오를 고정했다. 비용 단위는 **만원**, 신청당 평균 비용은 전체 신청을 분모로 한다.

| 항목 | 설정값 | 본인 선정 이유 |
|---|---:|---|
| 연체 고객 잘못 승인 | 100 | 직접 작성 |
| 정상 고객 잘못 거절 | 20 | 직접 작성 |
| 수동 심사로 보류 | 5 | 직접 작성 |
| Validation 보류율 상한 | 20% | 직접 작성 |

합성 시나리오의 기술적 해석은 다음과 같다. 잘못 승인 100만 원은 연체 뒤 회수분을 뺀 순손실, 잘못 거절 20만 원은 정상 고객을 거절했을 때 잃는 순수익 기회, 보류 5만 원은 추가 서류 확인과 심사 인력의 처리 비용을 나타낸다. 이 가정에서 오승인 비용은 오거절의 5배이고, 심사 인력은 Validation 2,000건당 최대 400건을 처리한다고 설정했다. 비용 값과 상한은 평가 산출물보다 앞선 커밋 `1520784`에 있다. 이 해석은 결과를 검토할 때 보완했으며 제출자 본인의 선정 근거는 위 표에 기록한다.

맞는 승인·거절의 비용은 0이다. 보류에는 수동 심사 비용만 부과한다. Validation의 RF 확률에서 0.01 간격으로 경계를 비교했다. 이중 정책은 보류 상한을 만족하는 후보 중 총비용이 가장 낮은 조합을 골랐다. 동률이면 보류 건수가 작은 조합, 그다음 낮은 승인 경계와 거절 경계를 차례로 우선했다.

- **RF 단일** — 연체 확률이 **0.42 이상**이면 거절하고, 그 미만이면 승인한다.
- **RF 이중** — 연체 확률이 **0.17 미만**이면 승인, **0.76 초과**면 거절, 양쪽 경계를 포함한 사이 값은 보류한다. Validation에서 보류율 20.00%, 평균 비용 2.4100만 원이었다. 단일 정책의 Validation 평균 비용은 3.7300만 원이었다.
- API는 RF 이중 정책을 사용한다. 배포 정책에 대한 본인 선정 이유는 직접 작성한다.

| 고정 정책 | Test 승인율 | 보류율 | 거절율 | 잘못 승인 | 잘못 거절 | 평균 비용 (만원) |
|---|---:|---:|---:|---:|---:|---:|
| 규칙 기반 | 68.25% | 0.00% | 31.75% | 37 | 432 | 6.1700 |
| RF 기본 0.5 | 82.40% | 0.00% | 17.60% | 48 | 160 | 4.0000 |
| RF 단일 0.42 | 80.40% | 0.00% | 19.60% | 44 | 196 | 4.1600 |
| RF 이중 0.17 / 0.76 | 70.40% | 19.95% | 9.65% | 15 | 64 | **2.3875** |

이중 정책의 전체 비용은 `(15 × 100 + 64 × 20 + 399 × 5) / 2,000 = 2.3875`만 원이다. 보류 상한은 Validation에서 적용한 계획값이다. 실시간 심사 물량은 별도의 운영 변수다.

RF 단일 0.42는 Validation에서 기본 0.5보다 비용이 낮았고, Test에서는 신청당 0.16만 원 높았다. Test에서 오승인 4건 감소로 400만 원이 절감됐고 오거절 36건 증가로 720만 원이 추가됐다. 이중 경계 0.17/0.76은 Validation에서 고정했고 Test에서는 그대로 평가했다.

**민감도.** Validation에서 정책을 고정하고 보류 비용만 35만 원으로 올리면, 이중 정책의 평균 비용은 8.41만 원, 단일은 3.73만 원이다. 두 정책의 Validation 비용이 같아지는 보류 비용은 `(3.73 - 1.41) / 0.20 = 11.6`만 원이다. Test 결과로 정책을 재조정하지 않았다.

**연령별 점검.** 이중 정책의 Test 결과를 연령대로 집계했다. 정상 거절률의 분모는 해당 연령대 정상 신청자다. 집단별 표본 수와 실제 연체율도 함께 봐야 하며, 이 합성 데이터에서 관찰한 차이로 실제 적용 시의 공정성을 판단할 수 없다.

| 연령 | 건수 | 승인율 | 실제 연체율 | 정상 거절률 |
|---|---:|---:|---:|---:|
| 20–29 | 400 | 71.00% | 12.50% | 2.29% |
| 30–39 | 430 | 71.16% | 14.19% | 3.79% |
| 40–49 | 401 | 72.57% | 10.97% | 4.20% |
| 50–59 | 402 | 70.90% | 9.70% | 4.68% |
| 60–69 | 367 | 65.94% | 12.53% | 3.12% |

가중치를 적용한 RF의 `predict_proba`는 이 데이터에서 얻은 모형 점수다. 확률 보정을 검증하지 않았으며, 실제 대출 데이터와 상환 결과로 평가하는 과정이 필요하다.

## API와 드리프트

서버가 시작될 때 `model.joblib`에서 RF, 입력 순서, 관측 범위, 경계, Train의 평균·표준편차를 1회 로드한다.

### 브라우저에서 API 시연

1. 서버를 실행한 뒤 [Swagger UI](http://127.0.0.1:8000/docs)를 연다.
2. 초록색 **POST /predict** 행을 펼치고 오른쪽의 **Try it out**을 누른다. **Request body**에 아래 PowerShell 예시의 JSON을 붙여넣고 **Execute**를 누르면 HTTP 상태 코드와 판정 결과가 나온다.
3. **GET /drift** 행을 펼치고 **Try it out → Execute**를 누른다. 브라우저에서 [드리프트 JSON](http://127.0.0.1:8000/drift)을 직접 열어도 된다.

주소창에서 `/predict`를 직접 열면 브라우저가 `GET`을 보내므로 HTTP 405 `Method Not Allowed`가 표시된다. 예측 요청이 성공하면 로컬 `decisions.jsonl`에 판정 한 건이 추가된다.

다른 PowerShell에서 아래 요청을 실행한다.

```powershell
$body = '{"age":50,"annual_income":4925,"spending_score":90,"debt_ratio":0.06,"credit_card_count":7,"overdue_count_6m":1}'
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/predict' -Method Post -ContentType 'application/json' -Body $body
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/drift' | ConvertTo-Json -Depth 5
```

실제 Uvicorn HTTP 응답의 승인·보류·거절 예시 세 건이다.

```json
[
  {"probability": 0.05118623453371317, "decision": "approve"},
  {"probability": 0.40748496093402464, "decision": "hold"},
  {"probability": 0.8462702341241223, "decision": "reject"}
]
```

정상 입력마다 `decisions.jsonl`에 입력 6개, 확률, 판정, UTC 시각을 한 줄씩 추가한다. 명시된 여섯 필드와 숫자 타입을 검증하고, 실제 CSV의 관측 범위를 양 끝 포함으로 적용한다. 누락·추가 필드, 문자열, null, bool, 비유한수, 범위 밖 값은 HTTP 422를 반환한다. 검증 실패 시 모델을 호출하거나 로그를 남기는 단계에 도달하지 않는다. `credit_score` 추가 요청의 실제 422 응답은 아래와 같다.

```json
{"detail":[{"loc":["body","credit_score"],"msg":"Extra inputs are not permitted","type":"extra_forbidden"}]}
```

변수별 드리프트는 `(최근 요청 평균 − Train 평균) / Train 표준편차`다. 유효 최근 요청 최대 **100건**을 읽으며, 절댓값이 **1.0 초과**면 표시한다. 이 방식으로 나이·소득처럼 척도가 다른 변수의 평균 이동을 같은 단위에서 비교한다. 100건은 최근 입력에 반응하기 위한 고정 창이고, 1.0은 평균이 학습 표준편차 한 개를 넘게 움직였는지 보는 운영 기준이다. 창이 아직 채워지지 않았으면 실제 건수를 함께 반환하여 작은 표본에서 나온 경고임을 판단할 수 있게 한다. 표준편차가 0이고 평균이 같으면 0, 평균이 이동했으면 `drift: null`과 경고를 반환한다. 초기 설정에 대한 본인 선정 이유는 직접 작성한다. 분산 변화나 예측 성능은 별도로 측정한다. 예제의 JSONL 동시 쓰기 검증 범위는 위 실행 명령의 단일 Uvicorn 워커다.

기록이 비어 있을 때의 실제 응답이다.

```json
{"checked_requests":0,"features":[],"flagged_features":[]}
```

검수용 서버에서 정상 요청 103건을 기록했다. 아래는 최근 100건을 대상으로 반환한 6개 변수의 `GET /drift` 전체 응답 원문이다.

```json
{"checked_requests":100,"features":[{"feature":"age","train_mean":44.76466666666666,"recent_mean":69.0,"drift":1.6965579122843464,"flagged":true},{"feature":"annual_income","train_mean":5014.485,"recent_mean":4925.0,"drift":-0.046291903049381106,"flagged":false},{"feature":"spending_score","train_mean":49.88,"recent_mean":90.0,"drift":1.3939468882716473,"flagged":true},{"feature":"debt_ratio","train_mean":0.49971166666666667,"recent_mean":0.06,"drift":-1.526546885726183,"flagged":true},{"feature":"credit_card_count","train_mean":5.05,"recent_mean":7.0,"drift":0.7594489096100274,"flagged":false},{"feature":"overdue_count_6m","train_mean":0.5008333333333334,"recent_mean":1.0,"drift":0.7021936559513676,"flagged":false}],"flagged_features":["age","spending_score","debt_ratio"]}
```

승인·보류·거절의 요청 본문과 누락·자료형·범위·추가 필드의 422 응답은 [실제 HTTP 실행 기록](docs/VERIFICATION.md#http-요청과-응답)에서 확인할 수 있다.

## 보너스

1. [Train 변수 분포](figures/feature_distribution.png)와 [상관행렬](figures/correlation_matrix.png)을 근거로 파생변수를 해석했다. 연체 여부와의 Pearson 상관은 소득 **−0.3945**, 부채비율 **+0.2051**, 과거 연체 횟수 **+0.3244**다. 소득×부채비율은 같은 부채비율에서도 소득 수준에 따라 달라지는 부채 규모의 대용값이며, 과거 연체 횟수×부채비율은 두 위험 요인이 함께 높은 경우를 표현한다. 사용자 정의 Transformer로 두 변수를 추가한 결과 Validation Lasso RMSE **29.8673 → 29.8705**, RF AP **0.6311 → 0.6394**, RF F1 **0.6458 → 0.6438**이었다. 지표에 따라 개선 방향이 달랐고, 최종 Test와 API에는 사전에 정한 기본 6변수 모델을 적용했다.
2. 단일 파일 버전 `1520784`를 먼저 실행하고 모듈화 버전 `08096ec`를 동일 시드·분할·설정으로 실행했다. 두 버전의 Validation 예측 SHA-256과 전체 JSON 결과가 일치했다. Validation 결과 SHA-256은 `e2dbc31541b53e9aef97bc4abdd87ee3d26fe6ee726a201fd58d624c2019f823`이다.
3. [RF 학습 곡선](figures/learning_curve.png)은 Train 내부 5-fold에서 960~4,800건으로 학습 크기를 바꿔 그렸다. 4,800건에서 Train AP 0.8963, CV Validation AP 0.6710으로 0.2253 차이가 남았다. 1,920건 이후 CV AP는 0.6594~0.6713에 머물렀다. 학습량 증가로 격차가 일부 줄었으나, 관측 범위에서는 Train 성능 대비 분산을 점검할 여지가 남았다.

## 추가 카드론 정책 실험 · 발표 UI

공식 RF 점수와 동일 Validation 2,000건에 카드론 비용 가정을 적용한다. 데이터에는 대출원금이 없어 **신청 원금과 평균 신규 원금을 각각 1,000만 원**으로 가정했다. 기본 1년 단순 이자율 **15%**, 연체 손실률 **50%**, 수동 심사비 **5만 원/건**으로 Validation의 공통 비용은 **500 / 150 / 5만 원**이다. 정상 상환 수익은 차감 비용률 0% 기준 **150만 원**이다. 승인 기대손익은 `(1−p)×정상 상환 수익 − p×연체 손실액`, 기본 손익분기는 **23.08%**다. p는 보정이 확인되지 않은 RF의 위험 점수다.

| 같은 Validation 2,000건 | 경계 | 보류율 | 공식 단가 평균비용 (만원) | 카드론 단가 평균비용 (만원) |
|---|---:|---:|---:|---:|
| 공식 이중 | 0.17 / 0.76 | 20.00% | 2.4100 | 9.8250 |
| 추가 카드론 이중 · 보류 상한 20% | 0.25 / 0.85 | 19.70% | 2.4150 | 8.8350 |
| 추가 카드론 이중 · 상한 없음 | 0.05 / 0.95 | 45.10% | 2.3050 | 2.5050 |

추가 실험의 계산 근거는 [카드론 설계·검증 기록](docs/CARD_LOAN_EXPERIMENT.md)에 정리했다. 공식 과제의 비용·임계값·배포 정책·드리프트 선정 이유는 위 공식 제출 안내에 따라 제출자가 직접 작성한다.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py data_gen.py
& $py -m presentation.experiment
& $py -m uvicorn presentation.server:app --host 127.0.0.1 --port 8001
```

[발표 UI](http://127.0.0.1:8001/)에서 **비용 기반 정책 실험실 → 카드론 기본값 → 최적 임계값 재탐색 → 실시간 대출 심사 → 운영 및 드리프트** 순으로 시연한다. 발표 서버의 예측은 `.experiment/presentation-decisions.jsonl`에 기록된다. 공식 서버 명령과 API는 위에서 확인할 수 있다.

## 구현 및 검증 점검표

| ID | 확인 항목 | 파일 | 로컬 실행 증거 |
|---|---|---|---|
| R1.1 | 원본 데이터 생성 및 CSV 제외 | `data_gen.py`, `.gitignore` | 원본 SHA-256 일치, 10,000행, `git check-ignore` 확인 |
| R1.2 | 의존성 기록 | `requirements.txt` | 전용 환경에서 설치 버전 고정, `pip check` 통과 |
| R1.3 | 개요·명령·검증 계획 | `README.md` | 명령과 실측 결과 기록 |
| R1.4 | 점검표 선행 커밋 | Git | 최초 커밋 `31184f2` |
| R2.1 | 규칙 기반 분류 | `baseline.py` | Train 중앙값 기반 3개 조건의 2개 충족, 0/1 출력 |
| R3.1 | 스케일링 Pipeline | `preprocessing.py` | Lasso·로지스틱에 적용 |
| R3.2 | 고정 분할 | `preprocessing.py` | 6,000/2,000/2,000, 층화, 시드 42 |
| R3.3 | 전처리 누수 방지 | `train.py`, `preprocessing.py` | Train·CV 외 적합 없음, 인덱스 중복 검사 |
| R4.1 | 신용점수 회귀 | `regression.py` | 6변수의 Lasso |
| R4.2 | Alpha 3개 계수 그림 | `figures/regression_coefficients.png` | 0.01, 1, 100 |
| R4.3 | 회귀 성능 | `regression.py` | 위 Train/Test 오차 |
| R5.1 | 연체 분류 | `classification.py` | 타깃 2개 입력 제외, 연체율 12.01% |
| R5.2 | 불균형 처리 | `classification.py` | 두 ML 모델의 균형 클래스 가중치 |
| R5.3 | 분류 시각화 | `evaluate.py`, `figures/` | 혼동행렬·ROC·PR 그림 |
| R6.1 | RF 튜닝 | `classification.py` | 12개 조합, 5-fold AP |
| R6.2 | 동일 Test 모델 비교 | `evaluate.py` | 세 모델의 2,000건 비교표 |
| R7.1 | 비용 사전 설정 | `config.py` | 100/20/5만 원, 이유 본인 작성 |
| R7.2 | 비용 정의 | `policy.py` | 오판·보류 비용 단위 테스트 |
| R7.3 | 이중 경계 선택 | `policy.py` | Validation 보류 상한 20%, 0.17/0.76 |
| R7.4 | Test 독립 평가 | `train.py` | Validation에서 모델·경계·인덱스 저장 후 Test 적용 |
| R7.5 | 여러 심사 정책 | `policy.py` | 4개 정책 비교 |
| R7.6 | 정책별 비율·비용 | `README.md` | Test 정책 비교표 |
| R7.7 | 배포 정책·민감도 | `README.md` | Validation 비용 가정 비교, 연령별 표, 이유 본인 작성 |
| R8.1 | 배포 모델 | `model.joblib` | API에서 학습 아티팩트 로드 |
| R8.2 | 최초 1회 로딩 | `app.py`, `tests/test_api.py` | lifespan 로딩 횟수 검사 |
| R8.3 | 예측 API | `app.py` | 실제 HTTP 200 및 세 판정 |
| R8.4 | 입력 검증 | `app.py`, `tests/test_api.py` | 6개 입력의 각 하한·상한 밖에서 422, 타입·누락·추가 필드 검사, 예측 미호출 |
| R8.5 | 판정 로그 | `decisions.jsonl` | 실제 성공 요청 103행, 동시 호출 검사 |
| R8.6 | 드리프트 조회 | `monitoring.py`, `app.py` | 실제 HTTP 200, 최근 100건 |
| R8.7 | 드리프트 기준 | `monitoring.py`, `model.joblib` | Train 표준편차 단위, 1.0 초과, 이유 본인 작성 |
| R8.8 | 드리프트 경계 사례 | `tests/test_drift.py` | 빈 로그·짧은 창·정확한 경계·분산 0 검사 |

## 실제 실행 증거

[동일 설정으로 재현한 검수 원문](docs/VERIFICATION.md)에 데이터 생성, Validation 학습과 RF 최적 파라미터, 고정 Test 평가, 자동 테스트, 서버 기동, HTTP 요청·응답 전체를 기록했다.

```text
데이터 생성 완료: finance_data.csv
전체 샘플 수: 10000
연체(1) 비율: 12.01% (불균형 데이터 확인)
```

| 검증 주체 | 상태 |
|---|---|
| Codex | 제출용 코드에서 실제 재실행. Validation·Test 리포트 일치, 자동 테스트 8개 통과, 승인·보류·거절 및 422·드리프트 확인. |
| 제출자 | 직접 재실행 및 결과 확인 전. 비용·상한·승인/거절 경계·배포 정책·드리프트 창·기준의 본인 선정 이유 작성 전. |

## 개발 커밋 확인

개발 브랜치에서 요구사항 점검표 `31184f2`가 단일 학습·평가 구현 `1520784`에 선행했고, 이후 모듈화 `08096ec`가 이어졌다. 각 커밋의 변경 내용과 순서는 `git log --graph --oneline main`에서 확인할 수 있다.
