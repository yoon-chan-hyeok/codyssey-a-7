# 제출 검수 및 실행 원문

Codex가 제출용 코드의 깨끗한 체크아웃에서 실제로 실행한 결과다. 실행 기준은 `d048e13`이며 이후 변경은 문서와 Git 이력 통합에 한정된다. 기존 Validation 및 Test 리포트와 JSON 값이 일치했다. 모델, 데이터 분할, 비용, 임계값을 변경하거나 Test 결과로 재선정하지 않았다. 아래 로그를 제출자 본인의 실행 증거로 간주하지 않는다.

Python 3.12.7에서 `requirements.txt`의 검증 환경을 사용했다. `pip check`는 설치되어 있는 의존성의 일관성을 확인한다.

## 의존성 확인

```powershell
python -m pip check
```

```text
No broken requirements found.
```

## 데이터 생성

```powershell
python data_gen.py
```

```text
데이터 생성 완료: finance_data.csv
전체 샘플 수: 10000
연체(1) 비율: 12.01% (불균형 데이터 확인)
```

## Validation 학습 및 RF 선택값

```powershell
python train.py --stage validation --bonuses
```

```text
{
  "data": {
    "rows": 10000,
    "missing_values": 0,
    "duplicate_rows": 0,
    "dtypes": {
      "age": "int64",
      "annual_income": "float64",
      "spending_score": "int64",
      "debt_ratio": "float64",
      "credit_card_count": "int64",
      "overdue_count_6m": "int64",
      "credit_score": "float64",
      "is_overdue": "int64"
    },
    "overdue_rate": 0.1201,
    "split": [
      6000,
      2000,
      2000
    ],
    "seed": 42,
    "input_ranges": {
      "age": [
        20.0,
        69.0
      ],
      "annual_income": [
        1500.0,
        12058.0
      ],
      "spending_score": [
        1.0,
        99.0
      ],
      "debt_ratio": [
        0.0,
        1.0
      ],
      "credit_card_count": [
        1.0,
        9.0
      ],
      "overdue_count_6m": [
        0.0,
        4.0
      ]
    }
  },
  "rule": {
    "annual_income": 4000.0,
    "debt_ratio": 0.59,
    "overdue_count_6m": 1
  },
  "rf_best_params": {
    "model__max_depth": 10,
    "model__min_samples_leaf": 5,
    "model__n_estimators": 200
  },
  "rf_cv_average_precision": 0.6732720633484697,
  "thresholds": {
    "single": 0.42,
    "approve": 0.17,
    "reject": 0.76
  },
  "dual_validation": {
    "approval_rate": 0.7055,
    "hold_rate": 0.2,
    "rejection_rate": 0.0945,
    "false_approvals": 14,
    "false_rejections": 71,
    "average_cost": 2.41
  },
  "prediction_sha256": "d99db5af88ce5ed4e96104948e6db855e5e38054433f723f19d53dc2e634e164"
}
```

## 고정 Test 평가

```powershell
python train.py --stage test
```

```text
{
  "classification": {
    "Rule": {
      "accuracy": 0.7655,
      "f1": 0.464,
      "roc_auc": 0.8001893939393938,
      "pr_auc": 0.5920091863517061,
      "ap": 0.28890026246719164,
      "precision": 0.31968503937007875,
      "recall": 0.8458333333333333
    },
    "Logistic Regression": {
      "accuracy": 0.878,
      "f1": 0.6314199395770392,
      "roc_auc": 0.9500000000000001,
      "pr_auc": 0.6847196788459378,
      "ap": 0.6863633940404974,
      "precision": 0.495260663507109,
      "recall": 0.8708333333333333
    },
    "Random Forest": {
      "accuracy": 0.896,
      "f1": 0.6486486486486487,
      "roc_auc": 0.9420667613636363,
      "pr_auc": 0.6563345122168593,
      "ap": 0.6575359466472723,
      "precision": 0.5454545454545454,
      "recall": 0.8
    }
  },
  "regression": {
    "0.01": {
      "train": {
        "rmse": 29.44590044242262,
        "mae": 23.423294952065344,
        "r2": 0.8626014466760936
      },
      "test": {
        "rmse": 30.111818124651332,
        "mae": 23.924120075535875,
        "r2": 0.8613139508835586
      }
    },
    "1.0": {
      "train": {
        "rmse": 29.499203097679153,
        "mae": 23.475639408863607,
        "r2": 0.8621035616558175
      },
      "test": {
        "rmse": 30.21323697176275,
        "mae": 23.969623277461455,
        "r2": 0.860378167745117
      }
    },
    "100.0": {
      "train": {
        "rmse": 79.43899832925612,
        "mae": 63.6560711111111,
        "r2": 0.0
      },
      "test": {
        "rmse": 80.86672299393477,
        "mae": 64.72327,
        "r2": -0.00022684777967030278
      }
    }
  },
  "test_policies": {
    "Rule": {
      "approval_rate": 0.6825,
      "hold_rate": 0.0,
      "rejection_rate": 0.3175,
      "false_approvals": 37,
      "false_rejections": 432,
      "average_cost": 6.17
    },
    "RF default (0.5)": {
      "approval_rate": 0.824,
      "hold_rate": 0.0,
      "rejection_rate": 0.176,
      "false_approvals": 48,
      "false_rejections": 160,
      "average_cost": 4.0
    },
    "RF single": {
      "approval_rate": 0.804,
      "hold_rate": 0.0,
      "rejection_rate": 0.196,
      "false_approvals": 44,
      "false_rejections": 196,
      "average_cost": 4.16
    },
    "RF dual": {
      "approval_rate": 0.704,
      "hold_rate": 0.1995,
      "rejection_rate": 0.0965,
      "false_approvals": 15,
      "false_rejections": 64,
      "average_cost": 2.3875
    }
  },
  "age_groups": [
    {
      "age": "20-29",
      "count": 400,
      "approval_rate": 0.71,
      "overdue_rate": 0.125,
      "false_rejection_rate_good": 0.022857142857142857
    },
    {
      "age": "30-39",
      "count": 430,
      "approval_rate": 0.7116279069767442,
      "overdue_rate": 0.14186046511627906,
      "false_rejection_rate_good": 0.037940379403794036
    },
    {
      "age": "40-49",
      "count": 401,
      "approval_rate": 0.7256857855361596,
      "overdue_rate": 0.10972568578553615,
      "false_rejection_rate_good": 0.04201680672268908
    },
    {
      "age": "50-59",
      "count": 402,
      "approval_rate": 0.7089552238805971,
      "overdue_rate": 0.09701492537313433,
      "false_rejection_rate_good": 0.046831955922865015
    },
    {
      "age": "60-69",
      "count": 367,
      "approval_rate": 0.659400544959128,
      "overdue_rate": 0.12534059945504086,
      "false_rejection_rate_good": 0.03115264797507788
    }
  ]
}
```

## 자동화 테스트

```powershell
python -W ignore -m unittest discover -s tests -v
```

```text
test_empty_normal_log_and_drift (test_api.ApiTests.test_empty_normal_log_and_drift) ... ok
test_inclusive_ranges_and_shift_from_synthetic_requests (test_api.ApiTests.test_inclusive_ranges_and_shift_from_synthetic_requests) ... ok
test_invalid_inputs_never_call_or_log_prediction (test_api.ApiTests.test_invalid_inputs_never_call_or_log_prediction) ... ok
test_empty_and_short_window (test_drift.DriftTests.test_empty_and_short_window) ... ok
test_recent_window_skips_incomplete_rows_and_flags_signed_shift (test_drift.DriftTests.test_recent_window_skips_incomplete_rows_and_flags_signed_shift) ... ok
test_boundary_semantics (test_policy.PolicyTests.test_boundary_semantics) ... ok
test_only_errors_and_reviews_cost_money (test_policy.PolicyTests.test_only_errors_and_reviews_cost_money) ... ok
test_threshold_search_matches_brute_force_with_capacity (test_policy.PolicyTests.test_threshold_search_matches_brute_force_with_capacity) ... ok

----------------------------------------------------------------------
Ran 8 tests in 0.493s

OK
```

## API 서버 기동

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 64721 --no-access-log
```

```text
INFO:     Started server process [29608]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:64721 (Press CTRL+C to quit)
```

## HTTP 요청과 응답

검수는 임시 체크아웃에서 기존 예제 로그를 보존한 상태로, 새 서버 기록이 없는 상태에서 시작했다. 아래의 HTTP 상태와 JSON 본문은 Uvicorn 서버에서 받은 실제 값이다.

### 빈 기록 GET /drift

```http
GET /drift HTTP/1.1
```

```http
HTTP/1.1 200 OK

{"checked_requests":0,"features":[],"flagged_features":[]}
```

### 승인

```http
POST /predict HTTP/1.1
Content-Type: application/json

{"age":50,"annual_income":4925.0,"spending_score":90,"debt_ratio":0.06,"credit_card_count":7,"overdue_count_6m":1}
```

```http
HTTP/1.1 200 OK

{"probability":0.05118623453371317,"decision":"approve"}
```

### 보류

```http
POST /predict HTTP/1.1
Content-Type: application/json

{"age":50,"annual_income":3406.0,"spending_score":54,"debt_ratio":0.29,"credit_card_count":1,"overdue_count_6m":1}
```

```http
HTTP/1.1 200 OK

{"probability":0.40748496093402464,"decision":"hold"}
```

### 거절

```http
POST /predict HTTP/1.1
Content-Type: application/json

{"age":25,"annual_income":2161.0,"spending_score":7,"debt_ratio":0.78,"credit_card_count":2,"overdue_count_6m":0}
```

```http
HTTP/1.1 200 OK

{"probability":0.8462702341241223,"decision":"reject"}
```

### 필수 변수 누락

```http
POST /predict HTTP/1.1
Content-Type: application/json

{"annual_income":4925.0,"spending_score":90,"debt_ratio":0.06,"credit_card_count":7,"overdue_count_6m":1}
```

```http
HTTP/1.1 422 Unprocessable Entity

{"detail":[{"loc":["body","age"],"msg":"Field required","type":"missing"}]}
```

### 잘못된 자료형

```http
POST /predict HTTP/1.1
Content-Type: application/json

{"age":50,"annual_income":4925.0,"spending_score":90,"debt_ratio":"0.06","credit_card_count":7,"overdue_count_6m":1}
```

```http
HTTP/1.1 422 Unprocessable Entity

{"detail":[{"loc":["body","debt_ratio"],"msg":"Input should be a valid number","type":"float_type"}]}
```

### 입력 범위 초과

```http
POST /predict HTTP/1.1
Content-Type: application/json

{"age":70,"annual_income":4925.0,"spending_score":90,"debt_ratio":0.06,"credit_card_count":7,"overdue_count_6m":1}
```

```http
HTTP/1.1 422 Unprocessable Entity

{"detail":[{"loc":["body","age"],"msg":"Must be between 20 and 69 (inclusive)","type":"out_of_observed_range"}]}
```

### credit_score 추가

```http
POST /predict HTTP/1.1
Content-Type: application/json

{"age":50,"annual_income":4925.0,"spending_score":90,"debt_ratio":0.06,"credit_card_count":7,"overdue_count_6m":1,"credit_score":500}
```

```http
HTTP/1.1 422 Unprocessable Entity

{"detail":[{"loc":["body","credit_score"],"msg":"Extra inputs are not permitted","type":"extra_forbidden"}]}
```

정상 3건 이후 위 네 오류 요청은 로그를 추가하지 않았다. 아래 예시로 유효 요청을 100회 보내 로그는 최종 103줄이 되었고 최근 창에는 100줄이 포함됐다.

```json
{"age":69,"annual_income":4925.0,"spending_score":90,"debt_ratio":0.06,"credit_card_count":7,"overdue_count_6m":1}
```

### 최근 100건 GET /drift 전체 출력

```http
GET /drift HTTP/1.1
```

```http
HTTP/1.1 200 OK

{"checked_requests":100,"features":[{"feature":"age","train_mean":44.76466666666666,"recent_mean":69.0,"drift":1.6965579122843464,"flagged":true},{"feature":"annual_income","train_mean":5014.485,"recent_mean":4925.0,"drift":-0.046291903049381106,"flagged":false},{"feature":"spending_score","train_mean":49.88,"recent_mean":90.0,"drift":1.3939468882716473,"flagged":true},{"feature":"debt_ratio","train_mean":0.49971166666666667,"recent_mean":0.06,"drift":-1.526546885726183,"flagged":true},{"feature":"credit_card_count","train_mean":5.05,"recent_mean":7.0,"drift":0.7594489096100274,"flagged":false},{"feature":"overdue_count_6m","train_mean":0.5008333333333334,"recent_mean":1.0,"drift":0.7021936559513676,"flagged":false}],"flagged_features":["age","spending_score","debt_ratio"]}
```

## 원문 기능 및 보너스 검수

| 항목 | 구현 및 로컬 검수 | 제출자 확인 |
|---|---|---|
| 필수 1. 생성·저장소 | 제공 생성 코드 그대로 10,000행, CSV 제외, 의존성 버전과 선행 점검표 커밋 확인 | 직접 재실행 |
| 필수 2. 규칙 | Train의 연체·정상 통계로 2-of-3 규칙 구성, 0/1 예측 | 조건 선택 과정 설명 |
| 필수 3. 전처리·분할 | 시드 42 층화, Train fit, 보존한 분할 인덱스와 데이터 SHA 확인 | 직접 재실행 |
| 필수 4. 규제 회귀 | Lasso 0.01/1/100, 계수 PNG 및 Train/Test 오차 | 직접 재실행 |
| 필수 5. 불균형 분류 | 균형 가중치, 6개 입력, ROC·PR·혼동행렬 | 직접 재실행 |
| 필수 6. 앙상블 | 12개 RF 조합 탐색, 동일 Test에서 3개 모델 비교 | 직접 재실행 |
| 필수 7. 비용 정책 | 비용 사전 설정, Validation 선택, 고정 Test 4개 정책·민감도·연령별 결과 | 비용·상한·경계·배포 이유 본인 작성 |
| 필수 8. API·드리프트 | 원본 뼈대에서 구현, 200/422·JSONL·빈 로그·최근 100건 HTTP 재현 | 직접 재실행 및 드리프트 이유 본인 작성 |
| 보너스 1. 파생변수 | Train EDA·상관, Transformer를 추가한 전후 Validation 비교 | 직접 확인 |
| 보너스 2. 모듈화 | 단일/모듈 두 실제 커밋과 Validation 결과 해시 기록 | 직접 확인 |
| 보너스 3. 학습 곡선 | 튜닝 RF의 Train/CV 성능 곡선, 일반화 격차 기록 | 직접 확인 |

제공된 `data_gen.py`는 원본 바이트와 동일하다. 제공된 `app.py`의 뼈대는 `25efd77`과 일치하고, 현재 `app.py`는 이를 기반으로 구현했다. PNG 7개를 읽었고, 저장소에 포함된 예제 `decisions.jsonl`의 103행을 모두 파싱했다.

## 제출자 직접 검증 기록

상태는 제출자 확인 전이다. 직접 실행한 일시, 명령, 핵심 출력 및 오류와 조치를 본인이 기록한다. 선정 이유는 [README](../README.md)의 해당 부분에 본인의 말로 작성한다.
