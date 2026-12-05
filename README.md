---
title: Credit Recourse Engine
emoji: 🏦
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
app_port: 7860
---

# Credit Recourse Engine

> Most credit risk models tell you *who* will default. This project tells a denied applicant *what to change*, and ranks those changes by effort and success probability.

---

## The problem with SHAP

Every credit risk project ends at the same place:

```
XGBoost → SHAP bar chart → "low EXT_SOURCE_2 is your biggest risk factor"
```

The analyst knows *why*. The applicant still doesn't know *what to do*. The loan officer has a number, not a decision.

This project builds the missing layers.

---

## 4-Layer Pipeline

```
[1] XGBoost Classifier
    Trained on Home Credit Default Risk (307k rows, 300+ engineered features).
    Outputs P(default). Held-out test AUC 0.787 (46,127 applicants; benchmarks/model_eval.json).
    → xgboost, optuna (Bayesian search, not grid search)

        ↓

[2] Conformal Grey Zone: MAPIE LAC
    Wraps the classifier in a conformal predictor.
    Each application gets: Approve / Grey Zone / Deny.
    Grey Zone = model confidence is too low to auto-deny. Treat differently.
    → mapie (LAC method, split conformal, 90% target coverage; RAPS is multiclass-only)

        ↓

[3] Feasibility-Constrained Counterfactuals: DiCE-ML
    For grey-zone and denied applicants only.
    Generates recourse paths with:
      - Immutable features locked (age, gender, history)
      - Business constraints encoded (loan amount ±30%, DTI 0–60%)
      - Genetic algorithm for diverse paths (no differentiable model needed)
    → dice-ml (genetic backend)

        ↓

[4] Effort-Ranked Pathways: the decision layer
    Ranks counterfactual paths by:
      score = (flip_probability × 0.5) + (1 / (1 + effort) × 0.5)
    where:
      effort = Σ |Δfeature_i| / σ_i × time_weight_i

    Output:
      "Path 1 — Increase EXT_SOURCE_2 from 0.45 → 0.61 (~4 months) — 84% flip chance"
      "Path 2 — Reduce loan amount from $454k → $340k (immediately) — 79% flip chance"

    That is a decision, not a model.
```

---

## Key Design Choices

| Choice | What | Why |
|--------|------|-----|
| Bayesian HP search | Optuna TPE instead of grid search | More efficient, signals seniority |
| Conformal prediction | MAPIE LAC at 90% target coverage | Statistically valid uncertainty, better than softmax confidence |
| Genetic DiCE backend | `method='genetic'` | No differentiable model needed, better path diversity with XGBoost |
| Effort normalisation | Δ / σ × time_weight | Comparable across features with different scales and units |
| Imputation at inference | Training medians for missing features | Loan officer enters only key fields; rest imputed realistically |

---

## Stack

| Layer | Library | Version |
|-------|---------|---------|
| Base model | xgboost | 2.0.3 |
| Hyperparameter tuning | optuna | 3.5.0 |
| Conformal prediction | mapie | 0.8.3 |
| Counterfactuals | dice-ml | 0.11 |
| Explainability | shap | 0.44.0 |
| API | fastapi + uvicorn | 0.109.0 |
| Frontend | Tailwind + Alpine.js | CDN |

---

## Setup

### Prerequisites
- Python 3.9+
- Home Credit Default Risk dataset (download from [Kaggle](https://www.kaggle.com/c/home-credit-default-risk))

### Install

```bash
git clone https://github.com/<you>/credit-recourse-engine
cd credit-recourse-engine

make install          # creates .venv, installs all deps
source .venv/bin/activate
```

### Configure dataset path

Edit `backend/ml/config.py`:
```python
DATA_DIR = Path("/path/to/your/home-credit-default-risk")
```

### Train

```bash
make train
```

Expected: **90–180 minutes** on a modern laptop.
Preprocessing (label encoders, feature statistics) is fit after the split, on train + val
only. Calibration and test rows are never fitted on. The run writes held-out test AUC and
conformal set coverage to `benchmarks/model_eval.json`.

Latest run (15 Optuna trials, 45 minutes on an Apple M4): split 169,130 train / 46,127 val /
46,127 calibration / 46,127 test. On the untouched test split, AUC is 0.787 and the 90% conformal
sets contain the true label for 0.900 of applicants. 34.3% land in the grey zone (both labels in
the set) and go to manual review. Earlier README figures (AUC 0.80-0.82) came from a pipeline that
fit encoders on every row and reported the validation AUC used for model selection; they are
withdrawn.

### Segment review

`python -m backend.scripts.segment_review` checks the conformal decisions by borrower segment on
the same test split and writes `benchmarks/segment_review.md` and `.json`. Coverage holds on
average (0.900), but split conformal guarantees it only marginally, not within groups:

- Applicants under 30: coverage 0.828, more than 5 points under nominal (flagged), with 43.7%
  referred to review and 22.1% denied.
- Men: 0.869 vs women 0.915. Ages 60+: 0.956.
- Recourse: DiCE found at least one feasible path for 96.3% of a random sample of 300 referred
  or denied applicants. Per-segment samples are small.

Segments under 200 applicants are flagged rather than read. A group-conditional (Mondrian)
calibration by age band would be the next step if the under-30 gap matters for a decision.

Progress is logged to stdout:
```
[1/6] Building feature matrix…
[2/6] Splitting, then encoding on training rows only…
[3/6] Splitting data…
[4/6] Training XGBoost with Optuna… (60 trials)
[5/6] Calibrating MAPIE grey zone predictor…
[6/6] Setting up DiCE counterfactual generator…
```

### Run locally

```bash
make serve
# → http://localhost:8000
```

### Test

```bash
make test          # all tests
make test-fast     # constraints + ranker only (no ML artifacts needed)
```

---

## Feature Engineering

Six tables aggregated per applicant:

| Table | Rows | Features Added |
|-------|------|---------------|
| application_train | 307k | 122 raw + 20 engineered |
| bureau + bureau_balance | 1.7M + 27M | ~40 aggregations |
| previous_application | 1.7M | ~30 aggregations |
| POS_CASH_balance | 10M | ~15 aggregations |
| credit_card_balance | 3.8M | ~20 aggregations |
| installments_payments | 13.6M | ~25 aggregations |

**Total: ~300 features**, compared to 122 using application only.

---

## API Reference

### `POST /score`

Send the same applicant JSON as `/api/predict`. The response includes `score`
(probability of default), `conformal_tier` (`approve`, `grey`, or `deny`),
and `nominal_coverage` (the calibrated predictor's configured target, computed
as one minus alpha). The `recourse_actions` field contains the top-ranked paths
in the `/api/recourse` path format, including the action steps for each path.
It is empty for approved applicants or when recourse is unavailable. Missing
scoring or conformal artifacts return HTTP Service Unavailable.

### `POST /api/predict`

```json
{
  "AMT_INCOME_TOTAL": 112500,
  "AMT_CREDIT": 454500,
  "AMT_ANNUITY": 22500,
  "DAYS_BIRTH": -11680,
  "EXT_SOURCE_2": 0.52
}
```

Response:
```json
{
  "zone": "grey",
  "zone_label": "Grey Zone — Human Review",
  "zone_color": "#f59e0b",
  "p_default": 0.4821,
  "confidence": 0.5,
  "shap_top_features": [...]
}
```

### `POST /api/recourse`

```json
{
  "applicant": { ...same as predict... },
  "num_paths": 3
}
```

Response:
```json
{
  "zone": "grey",
  "p_default": 0.4821,
  "recourse_available": true,
  "paths": [
    {
      "rank": 1,
      "flip_probability": 0.84,
      "effort_score": 0.31,
      "composite_score": 0.74,
      "time_estimate": "~3–4 months",
      "steps": [
        {
          "action": "Increase External credit score 2 from 0.520 to 0.641 (Δ +0.121)",
          "time_estimate": "~3–5 months of good credit behaviour"
        }
      ]
    }
  ]
}
```

### Scoring latency

`POST /score`, 500 sequential requests after one warm-up request, FastAPI TestClient in process,
Apple M4 (16 GB), Python 3.11. Output with the git revision and platform:
[benchmarks/latency.json](benchmarks/latency.json). The fixture uses a synthetic logistic
regression model, MAPIE and fixed counterfactual candidates with real effort ranking, so the
timings exclude model size effects, DiCE search, startup and network transport.

| Endpoint | p50 | p95 |
|----------|----:|----:|
| `POST /score` | 3.84 ms | 4.50 ms |

```bash
uv run --python 3.11 --no-project --with-requirements requirements.txt \
  python -m scripts.bench_latency --out benchmarks/latency.json
```

---

## Deployment (Free)

### Docker serving target

```bash
docker build --target serving -t credit-recourse-serving .
docker run --rm -p 7860:7860 credit-recourse-serving
```

The container loads the artifacts from `backend/artifacts/` at startup and
serves `POST /score` alongside the existing API.

### Hugging Face Spaces

1. Train locally, commit artifacts to the repo (use Git LFS for `.pkl` files)
2. Create a Space at [huggingface.co/spaces](https://huggingface.co/spaces), **Docker** type
3. Push: the `Dockerfile` is already configured for HF Spaces (port 7860)
4. Get a permanent public URL

### Local network sharing

```bash
make serve-prod
# Share your local IP:8000 on your network
```

---

## Tests

```
backend/tests/
├── test_effort_ranker.py    # 15 tests: ranking logic, effort computation
├── test_constraints.py      # 16 tests: feature bounds, immutability, time weights
└── test_api.py              # 8 tests : endpoint validation, error handling
```

Having tests at all puts you in the top 5% of DS portfolio projects.

---

## Project structure

```
credit-recourse-engine/
├── backend/
│   ├── ml/
│   │   ├── config.py              # paths, constants
│   │   ├── constraints.py         # immutable features, bounds, time weights
│   │   ├── feature_engineering.py # 6-table aggregation pipeline
│   │   ├── classifier.py          # XGBoost + Optuna
│   │   ├── grey_zone.py           # MAPIE conformal prediction
│   │   ├── counterfactuals.py     # DiCE-ML counterfactual generator
│   │   └── effort_ranker.py       # effort scoring + path ranking
│   ├── api/
│   │   ├── main.py                # FastAPI app
│   │   └── routes/
│   │       ├── predict.py         # /api/predict
│   │       └── recourse.py        # /api/recourse
│   ├── scripts/
│   │   └── train.py               # full training pipeline
│   ├── artifacts/                  # saved models (gitignored)
│   └── tests/
├── frontend/
│   └── templates/index.html        # Tailwind + Alpine.js UI
├── Dockerfile                      # HuggingFace Spaces deployment
├── Makefile
├── requirements.txt
└── README.md
```

---

*Built on Home Credit Default Risk dataset. 307k applicants. 6 tables. 4 layers.*
