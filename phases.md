# Credit Survival Analysis — Project Phases

**Student:** 4th year dual degree, IIT Kharagpur
**Role context:** AI/ML intern, CDC
**Goal:** Build a production-quality survival analysis pipeline on Home Credit Default Risk data, demonstrating depth beyond standard binary classification — strong signal for an ML internship.

**Total timeline:** ~3 weeks (a few hours/day)
**Tech stack:** `lifelines` · `scikit-survival` · `xgboost` · `PyTorch` · `optuna` · `shap` · `pandas` · `matplotlib` · `seaborn`

```bash
pip install lifelines scikit-survival xgboost lightgbm optuna shap pandas matplotlib seaborn torch
```

---

## Phase 1 — Data acquisition & EDA

**Duration:** 2–3 days

### Tasks

* [ ] Download the Home Credit Default Risk dataset from Kaggle
* [ ] Load and inspect `application_train.csv`, `bureau.csv`, `previous_application.csv`, `installments_payments.csv`
* [ ] Merge bureau and installments data onto the main application table (left join on `SK_ID_CURR`)
* [ ] Analyze default rates, class imbalance, and missing value patterns per column
* [ ] Plot feature distributions — histograms for numerics, bar charts for categoricals
* [ ] Compute correlation matrix; identify features that relate to  *time-to-default* , not just default/no-default
* [ ] Document key observations in a notebook with clear markdown cells

### What to note for your internship presentation

Standard ML treats this as binary classification (will they default?). Survival analysis asks *when* — which is fundamentally more useful for credit risk decisions like loan pricing and risk-tiered approval. Your EDA should motivate this framing.

---

## Phase 2 — Survival target construction

**Duration:** 2 days

This is the most important conceptual step. Getting `T` and `E` wrong invalidates every downstream model.

### Tasks

* [ ] Engineer duration column `T` — number of months the loan was active, derived from `DAYS_CREDIT` and `DAYS_CREDIT_ENDDATE` in `bureau.csv`
* [ ] Engineer event indicator `E` — `1` if loan ended in default, `0` if repaid or still active (censored)
* [ ] Cross-validate `T` using `DAYS_INSTALMENT` and `DAYS_ENTRY_PAYMENT` from `installments_payments.csv`
* [ ] Handle edge cases: negative durations, missing end dates, loans still open at data cutoff
* [ ] Plot Kaplan-Meier survival curve as a sanity check — the curve should be smooth and monotonically decreasing
* [ ] Validate `T` distribution (should be right-skewed, not bimodal or flat)
* [ ] Write a 1-paragraph comment in your notebook explaining what censoring means in this credit context

```python
from lifelines import KaplanMeierFitter
kmf = KaplanMeierFitter()
kmf.fit(df['T'], event_observed=df['E'])
kmf.plot_survival_function()
```

---

## Phase 3 — Baseline: Cox proportional hazards

**Duration:** 2 days

### Tasks

* [ ] Fit `CoxPHFitter` from `lifelines` with `penalizer=0.1` on a cleaned feature set
* [ ] Check proportional hazards assumption using Schoenfeld residuals (`check_assumptions()`)
* [ ] Plot survival curves for high-risk vs low-risk borrower groups (split by predicted hazard)
* [ ] Record concordance index (C-index) — target > 0.65 for a viable baseline
* [ ] Interpret hazard ratios for top features — which variables accelerate time-to-default?
* [ ] Note which features violate the PH assumption (useful motivation for Phase 4)

```python
from lifelines import CoxPHFitter
cph = CoxPHFitter(penalizer=0.1)
cph.fit(df, duration_col='T', event_col='E')
cph.print_summary()
cph.check_assumptions(df)
```

### Why this matters for your internship

Cox gives you an interpretable baseline and a story: "I started with the standard survival model, found PH violations for nonlinear features, and motivated the need for a more flexible approach." That arc shows methodological thinking, not just model-stacking.

---

## Phase 4 — XGBoost AFT model

**Duration:** 2–3 days

AFT (Accelerated Failure Time) models survival as regression on log-time. XGBoost's `survival:aft` handles non-linear feature interactions that violate Cox's assumptions.

### Tasks

* [ ] Set up XGBoost `DMatrix` with label format for AFT (`y_lower_bound`, `y_upper_bound` for censored observations)
* [ ] Train with `objective="survival:aft"` and `aft_loss_distribution="normal"`
* [ ] Tune hyperparameters with Optuna: `learning_rate`, `max_depth`, `subsample`, `colsample_bytree`, `aft_loss_distribution_scale`
* [ ] Evaluate with C-index and Brier score (measures calibration over time, not just ranking)
* [ ] Compare C-index and Brier score against the Cox baseline from Phase 3
* [ ] Plot predicted vs actual survival curves for a random sample of test loans

```python
import xgboost as xgb
import optuna

def objective(trial):
    params = {
        "objective": "survival:aft",
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": trial.suggest_float("scale", 0.5, 2.0),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
    }
    # ... cross-validation logic
    return c_index

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50)
```

---

## Phase 5 — DeepHit neural survival model (PyTorch)

**Duration:** 3–4 days

DeepHit discretizes time into bins and frames survival as multi-task learning. This is state-of-the-art for non-proportional hazards and competing risks.

### Tasks

* [ ] Discretize time axis `T` into `K` bins (try K = 20, 30, 50; validate with calibration plots)
* [ ] Build the DeepHit architecture: `Input → BatchNorm → [Linear(256) → ReLU → Dropout(0.3)] × 3 → Linear(K)`
* [ ] Implement the combined loss: NLL loss (likelihood) + ranking loss (concordance), weighted by α
* [ ] Train with Adam optimizer; use early stopping on validation C-index
* [ ] Tune α (NLL vs ranking tradeoff), number of layers, dropout rate, and K
* [ ] Evaluate with C-index, time-dependent AUC at 6/12/24-month horizons, and Integrated Brier Score (IBS)
* [ ] Compare all three models (Cox, XGBoost AFT, DeepHit) in a single results table

```python
import torch
import torch.nn as nn

class DeepHit(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, num_bins=30, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_bins),
            nn.Softmax(dim=1)
        )
    def forward(self, x):
        return self.net(x)
```

### IIT KGP angle

If you've taken any deep learning or probabilistic ML course, this is where you can draw explicit connections to what you learned — the ranking loss is related to pairwise learning-to-rank, and the discretized output is related to discrete-time hazard models from biostatistics.

---

## Phase 6 — Competing risks extension

**Duration:** 2 days

Real credit portfolios have two competing exit events: default and early repayment. Standard survival models conflate these. Competing risks models them separately using cause-specific hazards.

### Tasks

* [ ] Identify early repayment events in `installments_payments.csv` (payment before scheduled end date)
* [ ] Create a 3-class event indicator: `0` = censored, `1` = default, `2` = early repayment
* [ ] Fit Aalen-Johansen estimator from `lifelines` for each cause
* [ ] Extend DeepHit to output separate hazard heads for each competing event
* [ ] Plot cause-specific cumulative incidence functions (CIFs) — the probability of each event over time
* [ ] Discuss: why treating early repayment as censoring is statistically incorrect (informative censoring)

```python
from lifelines import AalenJohansenFitter
ajf = AalenJohansenFitter(cause_of_interest=1)
ajf.fit(df['T'], df['event'], event_col='event')
ajf.plot_cumulative_density()
```

### Why this stands out

Most ML engineers (and many data scientists) have never heard of competing risks. Being able to explain why ignoring it introduces bias is a genuine differentiator in a credit risk interview.

---

## Phase 7 — Evaluation, explainability & writeup

**Duration:** 2 days

### Tasks

* [ ] Compile full evaluation table across all models

| Metric               | What it measures                     | Cox | XGB-AFT | DeepHit |
| -------------------- | ------------------------------------ | --- | ------- | ------- |
| C-index              | Discrimination / ranking ability     | —  | —      | —      |
| Brier score @ 12mo   | Calibration at 1 year                | —  | —      | —      |
| IBS                  | Integrated calibration over all time | —  | —      | —      |
| Time-AUC @ 6/12/24mo | AUC at specific horizons             | —  | —      | —      |

* [ ] Run SHAP TreeExplainer on the XGBoost AFT model
* [ ] Generate SHAP waterfall plot for 3 sample loans (one low-risk, one mid-risk, one high-risk)
* [ ] Generate SHAP summary (beeswarm) plot for global feature importance
* [ ] Write a 1-page project summary: problem framing, methods, results, limitations
* [ ] Prepare a 5-slide deck for presenting to CDC interviewers if asked

```python
import shap
explainer = shap.TreeExplainer(xgb_aft_model)
shap_values = explainer(X_test)
shap.plots.waterfall(shap_values[0])
shap.plots.beeswarm(shap_values)
```

---

## Bonus phase — productionization (optional, strong signal)

**Duration:** 1–2 days if time permits

Doing even a minimal version of this shows internship-ready thinking beyond notebooks.

### Tasks

* [ ] Wrap the best model in a `predict_survival_curve(loan_features)` function that returns a survival probability array
* [ ] Build a minimal FastAPI endpoint: `POST /predict` accepts loan features, returns survival curve + 12-month default probability
* [ ] Write a `requirements.txt` and a `README.md` with setup instructions
* [ ] (Stretch) Containerize with Docker

---

## Project folder structure

```
credit_survival/
├── data/               # raw CSVs from Kaggle (gitignored)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_survival_targets.ipynb
│   ├── 03_cox.ipynb
│   ├── 04_xgb_aft.ipynb
│   ├── 05_deephit.ipynb
│   ├── 06_competing_risks.ipynb
│   └── 07_evaluation.ipynb
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── survival_model.py       # Cox + XGB AFT
│   ├── deephit_model.py        # PyTorch DeepHit
│   └── evaluate.py             # C-index, Brier, IBS, time-AUC
├── models/                     # saved model artifacts
├── outputs/                    # plots, SHAP figures
├── requirements.txt
├── README.md
└── main.py                     # end-to-end pipeline runner
```

---

## Key concepts to be able to explain in an interview

* **Why classification fails for time-to-event data** — ignores censoring, treats a 2-month loan and a 5-year loan the same if neither defaulted
* **What censoring means** — you know the loan survived until observation ended, but not what happened after
* **Hazard function vs survival function** — instantaneous risk of event vs cumulative probability of surviving past time t
* **Cox PH assumption and when it breaks** — features whose effect changes over time (e.g., early months vs late months of a loan)
* **Why Brier score is better than accuracy for survival models** — accuracy is threshold-dependent; Brier score evaluates probability calibration across time
* **Competing risks and informative censoring** — early repayment is not random; high-quality borrowers repay early, which biases survival estimates if ignored
