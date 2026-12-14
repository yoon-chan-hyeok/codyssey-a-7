"use strict";

const get = (id) => document.getElementById(id);
const number = (value, digits = 2) => value == null ? "미확인" : Number(value).toFixed(digits);
const percent = (value) => value == null ? "미확인" : number(value * 100) + "%";
const setJSON = (id, value) => { get(id).textContent = JSON.stringify(value, null, 2); };
const names = {
  age: ["나이", "세", 1], annual_income: ["연소득", "만원", "any"], spending_score: ["소비 점수", "점", 1],
  debt_ratio: ["부채비율", "0~1", "any"], credit_card_count: ["보유 신용카드", "장", 1],
  overdue_count_6m: ["최근 6개월 연체 횟수", "회", 1],
};
const actions = {approve: "승인", hold: "보류", reject: "거절"};
const models = {"Rule": "규칙 기반", "Logistic Regression": "로지스틱", "Random Forest": "Random Forest"};
const policies = {
  rule: "규칙 기반", rf_default: "RF 기본", official_single: "공식 단일", official_dual: "공식 이중",
  selected_single: "실험 최적 단일", selected_dual: "실험 최적 이중 · 상한 적용",
  selected_dual_unlimited: "실험 최적 이중 · 상한 없음", manual_dual: "수동 경계", expected_minimum: "건별 기대비용 최소",
};
let project;
let activeScenario;
let policyRevision = 0;

async function request(path, body) {
  const options = body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
  };
  const result = await fetch(path, options);
  const data = await result.json();
  return {data, status: result.status};
}

function message(error) {
  return typeof error.detail === "string" ? error.detail : error.detail?.map(item => item.msg).join(" · ") || "요청 처리 실패";
}

function table(id, columns, rows, highlights = []) {
  const wrap = document.createElement("div");
  wrap.className = "table-wrap";
  const result = document.createElement("table");
  const cells = result.createTHead().insertRow();
  for (const value of columns) {
    const heading = document.createElement("th");
    heading.scope = "col";
    heading.textContent = value;
    cells.append(heading);
  }
  const body = result.createTBody();
  for (const [index, values] of rows.entries()) {
    const row = body.insertRow();
    row.classList.toggle("emphasis", highlights.includes(index));
    for (const value of values) row.insertCell().textContent = value;
  }
  wrap.append(result);
  get(id).replaceChildren(wrap);
}

function stats(id, summaries) {
  get(id).replaceChildren(...summaries.map(([label, value]) => {
    const card = document.createElement("div");
    card.className = "stat";
    const heading = document.createElement("small");
    heading.textContent = label;
    const amount = document.createElement("strong");
    amount.textContent = value;
    card.append(heading, amount);
    return card;
  }));
}

function buttonRow(id, entries, callback) {
  get(id).replaceChildren(...entries.map(([key, label]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.dataset.key = key;
    button.addEventListener("click", () => {
      for (const peer of get(id).children) peer.setAttribute("aria-pressed", String(peer === button));
      callback(key);
    });
    button.setAttribute("aria-pressed", "false");
    return button;
  }));
}

function page() {
  const pages = [...document.querySelectorAll("main .page")];
  const requested = location.hash.slice(1);
  const id = pages.some(item => item.id === requested) ? requested : "policy";
  for (const section of pages) section.hidden = section.id !== id;
  for (const link of document.querySelectorAll(".sidebar nav a")) {
    if (link.hash === "#" + id) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (id === "drift") refreshDrift();
}

window.addEventListener("hashchange", () => {
  page();
  window.scrollTo(0, 0);
});
page();

const metrics = {
  accuracy: ["Accuracy", "전체에서 맞힌 비율인 (TP+TN)/N입니다. 정상 고객이 많은 데이터에서는 기준선 88%와 비교합니다."],
  precision: ["Precision", "연체라고 분류한 건 중 실제 연체였던 비율인 TP/(TP+FP)입니다. 낮으면 정상 고객도 연체로 분류하는 경우가 많습니다."],
  recall: ["Recall", "전체 실제 연체 중 찾아낸 비율인 TP/(TP+FN)입니다. 낮으면 실제 연체를 놓치는 경우가 많습니다."],
  f1: ["F1", "Precision과 Recall의 조화평균 2PR/(P+R)입니다. 기본 임계값에서 RF 0.6486이 가장 높습니다."],
  roc_auc: ["ROC-AUC", "임계값을 바꾼 TPR–FPR 곡선 아래 면적입니다. 정상과 연체의 위험 순위를 얼마나 잘 가르는지 보며 로지스틱은 0.9500입니다."],
  pr_auc: ["PR-AUC", "Recall을 가로축, Precision을 세로축으로 둔 곡선의 사다리꼴 면적입니다. 규칙 모델처럼 점수가 0/1이면 보간의 영향이 큽니다."],
  ap: ["AP", "Recall의 증가량으로 Precision을 가중한 값입니다. 연체처럼 드문 클래스의 순위 품질을 비교할 때 함께 봅니다."],
};
const coefficients = {
  "0.01": [-.3462, 58.0878, .0465, -28.5633, .0162, -35.4837],
  "1.0": [0, 57.1064, 0, -27.5562, 0, -34.4911],
  "100.0": [0, 0, 0, 0, 0, 0],
};

function showRegression(alpha) {
  for (const button of get("alpha-buttons").children) {
    button.setAttribute("aria-pressed", String(button.dataset.alpha === alpha));
  }
  const trial = project?.official_test?.regression?.[alpha];
  const coefficientRows = Object.keys(names).map((key, index) => [key, number(coefficients[alpha][index], 4)]);
  table("regression-table", ["공식 기록 · " + (project?.test_source || "README.md"), "값"], [
    ["Train RMSE", number(trial?.train?.rmse, 4)], ["Test RMSE", number(trial?.test?.rmse, 4)],
    ["Test MAE", number(trial?.test?.mae, 4)], ["Test R²", number(trial?.test?.r2, 4)], ...coefficientRows,
  ]);
}

function showProject() {
  const report = project.official_test;
  const dataset = project.dataset;
  const testPolicies = report?.test_policies;
  const ratio = testPolicies ? 1 - testPolicies["RF dual"].average_cost / testPolicies.Rule.average_cost : null;
  stats("project-stats", [
    ["전체 표본", dataset ? dataset.rows.toLocaleString("ko-KR") : "CSV 생성 필요"],
    ["전체 연체율", percent(dataset?.overdue_rate)],
    ["공식 RF Test F1", number(report?.classification?.["Random Forest"]?.f1, 4)],
    ["공식 RF Test ROC-AUC", number(report?.classification?.["Random Forest"]?.roc_auc, 4)],
    ["Test 규칙 대비 공식 비용 절감", percent(ratio)],
  ]);
  table("fields-table", ["변수", "의미", "단위", "관측 범위"], [
    ...Object.entries(names).map(([key, [label, unit]]) => [key, label, unit, project.ranges[key]?.join(" ~ ") || "미확인"]),
    ["credit_score", "회귀 타깃 · 신용점수", "점", dataset?.target_ranges.credit_score?.join(" ~ ") || "CSV 생성 필요"],
    ["is_overdue", "분류 타깃 · 연체 여부", "0 정상 / 1 연체", "0 ~ 1"],
  ]);
  table("medians", ["입력", "Train 정상 중앙값", "Train 연체 중앙값"], Object.entries(names).map(([key, [label]]) => [
    label, number(dataset?.medians["0"][key].median), number(dataset?.medians["1"][key].median),
  ]));
  if (!dataset) {
    get("project-error").hidden = false;
    get("project-error").textContent = project.data_error;
  }
  const keys = Object.keys(metrics);
  table("metrics-table", ["모델 · " + project.test_source, ...keys.map(key => metrics[key][0])],
    Object.entries(report?.classification || {}).map(([key, entry]) => [
      models[key] || key, ...keys.map(metric => number(entry[metric], 4)),
    ]));
  table("age-table", ["연령", "건수", "승인율", "실제 연체율", "정상 고객 거절률"],
    (report?.age_groups || []).map(entry => [entry.age, entry.count, percent(entry.approval_rate), percent(entry.overdue_rate), percent(entry.false_rejection_rate_good)]));
  showRegression("0.01");
  const fields = get("prediction-fields");
  fields.replaceChildren(...Object.entries(names).map(([key, [label, unit, step]]) => {
    const element = document.createElement("label");
    element.textContent = label + " (" + unit + ")";
    const field = document.createElement("input");
    field.type = "number";
    field.name = key;
    field.step = step;
    field.required = true;
    const [min, max] = project.ranges[key];
    field.min = min;
    field.max = max;
    field.value = project.examples.approve[key];
    const bounds = document.createElement("small");
    bounds.textContent = key + " · " + min + " ~ " + max;
    element.append(field, bounds);
    return element;
  }));
}

buttonRow("metric-buttons", Object.entries(metrics).map(([key, [label]]) => [key, label]), (key) => {
  get("metric-note").textContent = metrics[key][1];
});
get("metric-buttons").querySelector('[data-key="f1"]').click();
get("alpha-buttons").addEventListener("click", (event) => {
  if (event.target.dataset.alpha) showRegression(event.target.dataset.alpha);
});

get("rule-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const values = Object.fromEntries(new FormData(event.currentTarget));
  const rule = project?.dataset?.rule || {annual_income: 4000, debt_ratio: .59, overdue_count_6m: 1};
  const matched = Number(+values.income <= rule.annual_income) + Number(+values.debt >= rule.debt_ratio)
    + Number(+values.history >= rule.overdue_count_6m);
  get("rule-output").textContent = "충족 " + matched + "/3 · " + (matched >= 2 ? "연체 분류" : "정상 분류");
});

const form = get("policy-form");
function scenarioInput() {
  const read = (key) => form.elements[key].valueAsNumber;
  return {
    loan: {
      principal: read("principal"), average_principal: read("average_principal"), annual_rate: read("annual_rate") / 100,
      loss_rate: read("loss_rate") / 100, review_cost: read("review_cost"), funding_cost_rate: read("funding_cost_rate") / 100,
    },
    custom_costs: form.elements.custom.checked ? {
      false_approval: read("false_approval"), false_rejection: read("false_rejection"), hold: read("hold"),
    } : null,
    max_hold_rate: read("max_hold_rate") / 100, probability: read("probability"),
    approve: read("approve"), reject: read("reject"),
  };
}

function costText(costs) {
  return ["false_approval", "false_rejection", "hold"].map(key => number(costs[key])).join(" / ");
}

function showCosts(result, scenario) {
  stats("policy-statistics", [
    ["이번 신청의 1년 정상 수익", number(result.applicant_cardloan_costs.false_rejection) + "만원"],
    ["평균 신규 원금 기준 연체 손실", number(result.applicant_cardloan_costs.false_approval) + "만원"],
    ["카드론 승인 기대손익", number(result.expected_approval_profit) + "만원"],
    ["카드론 손익분기 점수", result.breakeven_probability == null ? "수익·손실 모두 0" : percent(result.breakeven_probability)],
  ]);
  table("expected-costs", ["평가 항목", "값"], [
    ["설명용 위험 점수", percent(scenario.probability)],
    ["탐색 단가 · 오승인 / 오거절 / 보류 (만원)", costText(result.evaluation_costs)],
    ...Object.entries(result.expected_costs).map(([action, cost]) => [actions[action] + " 기대비용", number(cost, 4) + "만원"]),
    ["기대비용 최소 행동", actions[result.least_expected_cost_action]],
    ["적용 경계의 행동", actions[result.threshold_decision]],
  ]);
}

function scoreBand(id, lower, upper, probability) {
  const band = document.createElement("div");
  band.className = "score-band";
  const groups = [["approve", lower], ["hold", upper - lower], ["reject", 1 - upper]];
  for (const [name, width] of groups) {
    const segment = document.createElement("span");
    segment.className = name;
    segment.style.flexBasis = width * 100 + "%";
    band.append(segment);
  }
  if (probability != null) {
    const marker = document.createElement("span");
    marker.className = "marker";
    marker.style.left = "min(" + probability * 100 + "%, calc(100% - 3px))";
    band.append(marker);
  }
  const text = document.createElement("p");
  text.className = "band-caption";
  text.textContent = "승인 < " + number(lower) + "  |  보류 " + number(lower) + " ~ " + number(upper)
    + "  |  거절 > " + number(upper) + (probability == null ? "" : "  |  표시 점수 " + number(probability, 3));
  get(id).replaceChildren(band, text);
}

function showHistogram(counts) {
  const graph = document.createElement("div");
  graph.className = "histogram";
  graph.setAttribute("role", "img");
  graph.setAttribute("aria-label", "Validation 위험 점수 구간별 신청 수, 0부터 1까지");
  const maximum = Math.max(...counts);
  counts.forEach((count, index) => {
    const bar = document.createElement("span");
    bar.title = number(index / counts.length) + " ~ " + number((index + 1) / counts.length) + " · " + count + "건";
    bar.style.height = count / maximum * 100 + "%";
    graph.append(bar);
  });
  get("histogram").replaceChildren(graph);
}

async function runPolicy(operation) {
  if (!form.reportValidity()) return;
  const revision = ++policyRevision;
  const scenario = scenarioInput();
  const status = get("policy-status");
  status.textContent = "저장된 RF 점수로 Validation 정책 계산 중…";
  try {
    const response = await request("/api/policy", scenario);
    if (revision !== policyRevision) return;
    const {data, status: code} = response;
    if (code === 503) {
      get("policy-table").replaceChildren();
      get("histogram").replaceChildren();
      const compact = await request("/api/calculation", scenario);
      if (revision !== policyRevision) return;
      if (compact.status === 200) showCosts(compact.data, scenario);
      status.textContent = message(data);
      return;
    }
    if (code !== 200) {
      status.textContent = message(data);
      return;
    }
    const selected = operation === "optimize" && data.selected_thresholds ? data.selected_thresholds : scenario;
    activeScenario = {...scenario, approve: selected.approve, reject: selected.reject};
    if (operation === "optimize" && data.selected_thresholds) {
      form.elements.approve.value = number(selected.approve);
      form.elements.reject.value = number(selected.reject);
      data.rows.manual_dual = data.rows.selected_dual;
    }
    const displayed = await request("/api/calculation", activeScenario);
    if (revision !== policyRevision) return;
    if (displayed.status === 200) showCosts(displayed.data, activeScenario);
    const order = ["selected_dual", ...Object.keys(policies).filter(key => key !== "selected_dual")]
      .filter(key => data.rows[key]);
    table("policy-table", ["정책", "경계", "승인율", "보류율", "거절율", "오승인 (건)", "오거절 (건)",
      "카드론 단가", "공식 단가", "탐색 단가"], order.map(key => {
      const row = data.rows[key];
      const t = row.thresholds;
      const limits = t.approve !== undefined ? number(t.approve) + " / " + number(t.reject)
        : t.single === undefined ? "—" : number(t.single);
      return [policies[key], limits, percent(row.approval_rate), percent(row.hold_rate), percent(row.rejection_rate),
        row.false_approvals, row.false_rejections, number(row.cardloan_cost, 4), number(row.official_cost, 4), number(row.average_cost, 4)];
    }), order.map((key, index) => ["official_dual", "selected_dual"].includes(key) ? index : -1));
    showHistogram(data.histogram);
    scoreBand("policy-band", selected.approve, selected.reject, scenario.probability);
    status.textContent = "Validation " + data.sample_size.toLocaleString("ko-KR") + "건 · 연체 " + data.positive_count
      + "건 · 보류 상한 " + percent(data.max_hold_rate) + (data.grid_warning ? " · 설정을 만족하는 이중 경계 없음" : "")
      + (operation === "optimize" && data.selected_thresholds ? " · 최적 경계를 실시간 시연에 적용" : " · 현재 경계를 실시간 시연에 적용");
  } catch (error) {
    if (revision === policyRevision) status.textContent = "정책 요청 실패 · " + error.message;
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  runPolicy(event.submitter?.value || "optimize");
});
form.elements.custom.addEventListener("change", () => {
  get("custom-costs").disabled = !form.elements.custom.checked;
});
get("cardloan-preset").addEventListener("click", () => {
  form.reset();
  get("custom-costs").disabled = true;
  runPolicy("optimize");
});
get("official-preset").addEventListener("click", () => {
  form.elements.custom.checked = true;
  get("custom-costs").disabled = false;
  Object.entries({false_approval: 100, false_rejection: 20, hold: 5, max_hold_rate: 20}).forEach(([key, value]) => {
    form.elements[key].value = value;
  });
  runPolicy("optimize");
});

let predictionRevision = 0;
async function predict(payload) {
  const revision = ++predictionRevision;
  setJSON("predict-request", payload);
  get("prediction-status").textContent = "POST /predict 요청 중…";
  get("predict-response").textContent = "";
  get("prediction-result").replaceChildren();
  get("prediction-band").replaceChildren();
  try {
    const {data, status} = await request("/predict", payload);
    if (revision !== predictionRevision) return;
    setJSON("predict-response", data);
    get("prediction-status").textContent = "POST /predict · HTTP " + status;
    if (status !== 200) return;
    const scenario = activeScenario || scenarioInput();
    const experiment = await request("/api/calculation", {...scenario, probability: data.probability});
    if (revision !== predictionRevision) return;
    stats("prediction-result", [
      ["발표 정책 판정", actions[experiment.data.threshold_decision] || "미확인"],
      ["RF 위험 점수", percent(data.probability)], ["기존 과제 API 판정", actions[data.decision]],
    ]);
    scoreBand("prediction-band", scenario.approve, scenario.reject, data.probability);
    get("prediction-status").textContent += " · 실험 경계 " + number(scenario.approve) + " / " + number(scenario.reject);
  } catch (error) {
    if (revision === predictionRevision) get("prediction-status").textContent = error.message;
  }
}

get("prediction-form").addEventListener("submit", (event) => {
  event.preventDefault();
  predict(Object.fromEntries([...new FormData(event.currentTarget)].map(([key, value]) => [key, Number(value)])));
});
for (const button of document.querySelectorAll("[data-example]")) {
  button.addEventListener("click", () => {
    if (!project) return;
    const payload = project.examples[button.dataset.example];
    Object.entries(payload).forEach(([key, value]) => { get("prediction-form").elements[key].value = value; });
    predict(payload);
  });
}
get("invalid-request").addEventListener("click", () => {
  if (!project) return;
  const payload = {...project.examples.approve};
  switch (get("invalid-kind").value) {
    case "missing": delete payload.age; break;
    case "type": payload.debt_ratio = String(payload.debt_ratio); break;
    case "range": payload.age = project.ranges.age[1] + 1; break;
    case "extra": payload.credit_score = 500; break;
  }
  predict(payload);
});

async function refreshDrift() {
  try {
    const [drift, log] = await Promise.all([request("/drift"), request("/api/demo/log")]);
    if (drift.status !== 200) throw new Error(message(drift.data));
    const result = drift.data;
    get("drift-status").textContent = "GET /drift · HTTP 200 · 최근 " + result.checked_requests + "건 · 경고 " + result.flagged_features.length + "개";
    const features = result.features.length ? result.features : Object.entries(project?.reference || {}).map(([feature, summary]) => ({
      feature, train_mean: summary.mean,
    }));
    table("drift-table", ["입력", "Train 평균", "Train 표준편차", "최근 평균", "표준화 이동", "경고"], features.map(entry => [
      names[entry.feature][0], number(entry.train_mean, 4), number(project?.reference[entry.feature].std, 4),
      number(entry.recent_mean, 4), entry.flagged && entry.drift == null ? "평균 이동 · σ=0" : number(entry.drift, 4),
      entry.flagged == null ? "미확인" : entry.flagged ? "경고" : "정상",
    ]));
    setJSON("drift-json", result);
    get("drift-log").textContent = log.data.path + "\n" + (log.data.last || "판정 기록 없음");
  } catch (error) {
    get("drift-status").textContent = error.message;
  }
}

get("refresh-drift").addEventListener("click", refreshDrift);
get("simulate-drift").addEventListener("click", async () => {
  try {
    const {data, status} = await request("/api/demo/drift");
    if (status !== 200) throw new Error(message(data));
    table("drift-compare", ["입력", "Train 표본 평균", "이동 점수", "변화 표본 평균", "이동 점수", "변화 표본 경고"],
      data.train_sample.features.map((base, index) => {
        const shift = data.shifted.features[index];
        return [names[base.feature][0], number(base.recent_mean, 4), number(base.drift, 4),
          number(shift.recent_mean, 4), number(shift.drift, 4), shift.flagged ? "경고" : "정상"];
      }));
    get("drift-simulation").hidden = false;
  } catch (error) {
    get("drift-status").textContent = error.message;
  }
});

const evidence = [
  ["저장소·재현", "R1.1–R1.4 · R3.1–R3.3", "데이터·전처리·명령어와 선행 점검표", "data_gen.py · split_dataset · model_pipeline",
    "python data_gen.py · python -m unittest discover -s tests -v",
    ["README.md", "requirements.txt", ".gitignore", "data_gen.py", "preprocessing.py", "docs/VERIFICATION.md"], ["31184f2", "08096ec"], []],
  ["규칙·분류", "R2.1 · R5.1–R5.3 · R6.1–R6.2", "규칙 2개 충족, 단일 모델, RF와 Test 지표", "choose_rule · rule_predictions · fit_classifiers · classification_metrics",
    "python train.py --stage validation --bonuses · python train.py --stage test",
    ["baseline.py", "classification.py", "evaluate.py", "docs/VERIFICATION.md"], ["1520784", "262c85d"], ["confusion_matrix.png", "roc_curve.png", "pr_curve.png"]],
  ["신용점수 회귀", "R4.1–R4.3", "Lasso Alpha 실험과 계수 그림", "fit_regressors · regression_metrics",
    "python train.py --stage validation --bonuses · python train.py --stage test",
    ["regression.py", "docs/VERIFICATION.md"], ["1520784", "08096ec"], ["regression_coefficients.png"]],
  ["비용·정책", "R7.1–R7.7", "Validation 경계 선정, 독립 Test 적용, 추가 카드론 Validation", "select_thresholds · paired_decisions · evaluate_scenario",
    "python -m presentation.experiment",
    ["policy.py", "train.py", "presentation/experiment.py", "docs/CARD_LOAN_EXPERIMENT.md"], ["1520784", "dd18a55"], []],
  ["API·운영", "R8.1–R8.7", "예측·422 검증·판정 기록·드리프트", "predict · drift · summarize_drift",
    "python -m uvicorn app:app --port 8000 · python -m unittest discover -s tests -v",
    ["app.py", "monitoring.py", "model.joblib", "decisions.jsonl", "tests/test_api.py", "tests/test_drift.py", "tests/test_policy.py", "tests/test_cardloan.py", "docs/VERIFICATION.md"], ["1948d49", "8992295"], []],
];

function evidenceTab(index) {
  const [name, requirements, goal, code, command, files, commits, figures] = evidence[index];
  const holder = get("artifact-details");
  const heading = document.createElement("h2");
  heading.textContent = name;
  holder.replaceChildren(heading);
  for (const value of [requirements, goal, "핵심 함수 · " + code]) {
    const paragraph = document.createElement("p");
    paragraph.textContent = value;
    holder.append(paragraph);
  }
  const pre = document.createElement("pre");
  pre.textContent = command;
  holder.append(pre);
  const links = document.createElement("div");
  links.className = "actions";
  const addLink = (url, label) => {
    const link = document.createElement("a");
    link.className = "button";
    link.href = url;
    link.target = "_blank";
    link.rel = "noopener";
    link.textContent = label;
    links.append(link);
  };
  files.forEach(file => addLink("/evidence/" + file, file));
  figures.forEach(file => addLink("/figures/" + file, file));
  commits.forEach(sha => addLink("https://github.com/yoon-chan-hyeok/codyssey-a-7/commit/" + sha, sha + " 커밋"));
  holder.append(links);
}

buttonRow("artifact-tabs", evidence.map(([name], index) => [String(index), name]), (index) => evidenceTab(+index));
get("artifact-tabs").firstChild.click();
table("overview-evidence", ["산출물", "연결 요구사항", "검증 대상"], evidence.map(item => item.slice(0, 3)));

const tour = {
  quick: [
    ["policy", "기본 카드론 비용과 0.25 / 0.85 경계를 확인하고 기존 경계와 비용을 비교합니다.", "docs/CARD_LOAN_EXPERIMENT.md"],
    ["classification", "규칙 판정과 F1 버튼을 누르고 ROC-AUC를 비교합니다.", "classification.py"],
    ["regression", "Alpha 0.01과 100을 번갈아 선택해 계수 변화와 Test 오차를 설명합니다.", "regression.py"],
    ["predict", "보류 예시와 422를 호출한 뒤 JSON을 펼칩니다.", "app.py"],
    ["drift", "GET /drift와 인위적 변화 비교를 차례로 누릅니다.", "monitoring.py"],
    ["evidence", "산출물의 재현 명령과 선행 점검표 커밋을 확인합니다.", "docs/VERIFICATION.md"],
  ],
  full: [
    ["overview", "카드론 기본 정책과 비교에 사용한 과제 정책을 설명합니다.", "README.md"],
    ["data", "입력과 두 타깃, 층화 분할과 전처리 누수를 설명합니다.", "preprocessing.py"],
    ["classification", "2-of-3 규칙, class_weight, GridSearchCV와 Test 지표를 연결합니다.", "classification.py"],
    ["regression", "L1과 L2의 차이 및 Alpha 증가에 따른 과소적합을 설명합니다.", "regression.py"],
    ["policy", "공식과 카드론의 단가를 같은 Validation 표본에서 비교합니다.", "docs/CARD_LOAN_EXPERIMENT.md"],
    ["predict", "세 판정 예시와 422 네 가지 유형을 확인합니다.", "tests/test_api.py"],
    ["drift", "시연 로그와 실험 분포의 평균 이동을 설명합니다.", "monitoring.py"],
    ["bonuses", "파생변수, 학습 곡선과 공정성의 해석을 설명합니다.", "bonuses.py"],
    ["evidence", "산출물 탭을 왼쪽부터 열고 실행 증거와 커밋을 확인합니다.", "docs/VERIFICATION.md"],
  ],
};
let mode;
let position = 0;
function showStep() {
  const steps = tour[mode];
  const [destination, note, file] = steps[position];
  get("presentation").hidden = false;
  get("presentation-step").textContent = (mode === "quick" ? "3분 발표" : "상세 발표") + " · " + (position + 1) + "/" + steps.length;
  get("presentation-note").textContent = note;
  get("step-evidence").href = "/evidence/" + file;
  get("previous-step").disabled = position === 0;
  get("next-step").disabled = position + 1 === steps.length;
  location.hash = destination;
}
for (const [id, value] of [["quick-mode", "quick"], ["full-mode", "full"]]) {
  get(id).addEventListener("click", () => { mode = value; position = 0; showStep(); });
}
get("previous-step").addEventListener("click", () => { position--; showStep(); });
get("next-step").addEventListener("click", () => { position++; showStep(); });
get("close-mode").addEventListener("click", () => { get("presentation").hidden = true; });

request("/api/project").then(({data, status}) => {
  if (status !== 200) throw new Error(message(data));
  project = data;
  showProject();
  runPolicy("optimize");
  if (location.hash === "#drift") refreshDrift();
}).catch(error => {
  get("project-error").hidden = false;
  get("project-error").textContent = "프로젝트 정보 로드 실패 · " + error.message;
});
