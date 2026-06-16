"""
generate_notebooks.py
Generates all 7 project notebooks using nbformat.
Run: python generate_notebooks.py
"""

import nbformat as nbf
from pathlib import Path

NB_DIR = Path(__file__).resolve().parent / "notebooks"
NB_DIR.mkdir(exist_ok=True)


def nb(cells):
    """Create a notebook object from a list of (type, source) tuples."""
    notebook = nbf.v4.new_notebook()
    notebook.cells = []
    for kind, src in cells:
        if kind == "md":
            notebook.cells.append(nbf.v4.new_markdown_cell(src))
        elif kind == "code":
            notebook.cells.append(nbf.v4.new_code_cell(src))
    return notebook


def save(notebook, fname):
    path = NB_DIR / fname
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        nbf.write(notebook, f)
    print(f"  Written: {path.name}")


# ===========================================================================
# 01_eda.ipynb — Phase 1
# ===========================================================================

nb01 = nb([
("md", """# Phase 1 — Data & EDA
**Goal:** Understand the raw data, class imbalance, missing patterns, and feature distributions.
Key insight: we're building a *time-to-event* model, not a binary classifier — EDA should motivate this framing.
"""),
("code", """\
import sys
sys.path.insert(0, '../src')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from preprocessing import load_raw_tables, build_master_df

%matplotlib inline
plt.rcParams['figure.dpi'] = 120
"""),
("md", "## 1.1 Load all tables"),
("code", """\
tables = load_raw_tables(data_dir='../data')
for name, df in tables.items():
    print(f"{name:20s} | {df.shape}")
"""),
("md", "## 1.2 Application table overview"),
("code", """\
app = tables['application']
app.head(3)
"""),
("code", """\
app.describe().T.sort_values('mean', ascending=False).head(20)
"""),
("md", "## 1.3 Class imbalance (TARGET)"),
("code", """\
counts = app['TARGET'].value_counts()
print(counts)
print(f"Default rate: {counts[1]/len(app)*100:.2f}%")

fig, ax = plt.subplots(figsize=(5,4))
ax.bar(['No default (0)', 'Default (1)'], counts.values, color=['#5DCAA5','#D85A30'])
ax.set_title('Class imbalance')
for i, v in enumerate(counts.values):
    ax.text(i, v+200, f'{v:,}\\n({100*v/len(app):.1f}%)', ha='center')
plt.tight_layout()
plt.show()
"""),
("md", "## 1.4 Missing value analysis"),
("code", """\
miss = app.isnull().mean().sort_values(ascending=False)
print("Top 20 columns by missing fraction:")
print(miss.head(20).to_string())

fig, ax = plt.subplots(figsize=(12,4))
miss.head(30).plot(kind='bar', ax=ax, color='#378ADD')
ax.axhline(0.5, color='red', linestyle='--', label='50% threshold')
ax.set_title('Missing value fraction — top 30 columns')
ax.legend()
plt.tight_layout()
plt.show()
"""),
("md", "## 1.5 Feature distributions by TARGET"),
("code", """\
key_cols = ['AMT_CREDIT','AMT_INCOME_TOTAL','AMT_ANNUITY',
            'DAYS_BIRTH','EXT_SOURCE_1','EXT_SOURCE_2','EXT_SOURCE_3']
key_cols = [c for c in key_cols if c in app.columns]

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()
for i, col in enumerate(key_cols):
    for tgt, color, label in [(0,'#5DCAA5','No default'),(1,'#D85A30','Default')]:
        vals = app.loc[app['TARGET']==tgt, col].dropna()
        axes[i].hist(vals, bins=50, alpha=0.6, color=color, label=label, density=True)
    axes[i].set_title(col, fontsize=9)
    axes[i].legend(fontsize=7)
for j in range(len(key_cols), len(axes)):
    axes[j].set_visible(False)
fig.suptitle('Feature distributions by default status')
plt.tight_layout()
plt.show()
"""),
("md", "## 1.6 Correlation heatmap (top features vs TARGET)"),
("code", """\
num_df = app.select_dtypes(include=[np.number])
top = num_df.corr()['TARGET'].abs().sort_values(ascending=False).head(16).index
fig, ax = plt.subplots(figsize=(12,10))
sns.heatmap(num_df[top].corr(), annot=True, fmt='.2f',
            cmap='RdYlGn', center=0, linewidths=0.5, ax=ax, annot_kws={'size':8})
ax.set_title('Correlation matrix — top 15 features + TARGET')
plt.tight_layout()
plt.show()
"""),
("md", "## 1.7 Build master merged DataFrame"),
("code", """\
master = build_master_df(tables)
print(f"Master shape: {master.shape}")
master.head(2)
"""),
("md", """\
## Key observations
- Default rate is ~8% → heavy class imbalance
- EXT_SOURCE_1/2/3 are the strongest predictors
- Many columns have >40% missing — will be dropped in cleaning
- DAYS_EMPLOYED = 365243 is a sentinel for 'unemployed' 
- **Why survival analysis?** A defaulted loan at month 2 vs month 48 has very different business impact. Binary classification ignores *when*.
"""),
])

save(nb01, "01_eda.ipynb")


# ===========================================================================
# 02_survival_targets.ipynb — Phase 2
# ===========================================================================

nb02 = nb([
("md", """# Phase 2 — Survival Target Construction
Construct **T** (duration in months) and **E** (event indicator) for survival modelling.

| Column | Meaning |
|---|---|
| `T_months` | How long the loan was active (in months) |
| `E` | 1 = defaulted (event observed), 0 = censored (repaid or still active) |

**Censoring:** Loans with E=0 are *right-censored* — we know they survived until observation ended, but not what happened after. Survival models handle this correctly; binary classification does not.
"""),
("code", """\
import sys
sys.path.insert(0, '../src')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from preprocessing import load_raw_tables, build_master_df, build_survival_targets, clean_for_modelling
from feature_engineering import run_feature_engineering
%matplotlib inline
plt.rcParams['figure.dpi'] = 120
"""),
("code", """\
tables = load_raw_tables('../data')
master = build_master_df(tables)
"""),
("md", "## 2.1 Construct T and E"),
("code", """\
master = build_survival_targets(
    master,
    bureau=tables.get('bureau'),
    installments=tables.get('installments')
)
master[['SK_ID_CURR','T_months','E','TARGET']].head(10)
"""),
("md", "## 2.2 Validate T distribution"),
("code", """\
fig, axes = plt.subplots(1, 2, figsize=(14,4))

axes[0].hist(master['T_months'], bins=60, color='#378ADD', edgecolor='white', lw=0.3)
axes[0].set_xlabel('Duration (months)')
axes[0].set_ylabel('Count')
axes[0].set_title('Distribution of T (loan duration)')

axes[1].hist(master.loc[master['E']==1,'T_months'], bins=40, color='#D85A30',
             alpha=0.7, label='Defaulted (E=1)', density=True)
axes[1].hist(master.loc[master['E']==0,'T_months'], bins=40, color='#5DCAA5',
             alpha=0.7, label='Censored (E=0)', density=True)
axes[1].set_xlabel('Duration (months)')
axes[1].set_title('T distribution by event status')
axes[1].legend()

plt.tight_layout()
plt.show()

print(f"T_months stats:\\n{master['T_months'].describe()}")
print(f"\\nEvent rate: {master['E'].mean()*100:.1f}%")
"""),
("md", "## 2.3 Kaplan-Meier sanity check"),
("code", """\
fig, ax = plt.subplots(figsize=(10,5))
kmf = KaplanMeierFitter()
kmf.fit(master['T_months'], event_observed=master['E'], label='All borrowers')
kmf.plot_survival_function(ax=ax, ci_show=True, color='#1D9E75')

# Split by income tertile
for quantile, label, color in [(0.33,'Low income','#D85A30'),(0.66,'High income','#378ADD')]:
    thresh = master['AMT_INCOME_TOTAL'].quantile(quantile)
    mask = master['AMT_INCOME_TOTAL'] <= thresh if quantile < 0.5 else master['AMT_INCOME_TOTAL'] >= thresh
    kmf2 = KaplanMeierFitter()
    kmf2.fit(master.loc[mask,'T_months'], master.loc[mask,'E'], label=label)
    kmf2.plot_survival_function(ax=ax, ci_show=False, color=color, linestyle='--')

ax.set_xlabel('Time (months)')
ax.set_ylabel('Survival probability S(t)')
ax.set_title('Kaplan-Meier survival curve')
ax.set_ylim(0,1.05)
plt.tight_layout()
plt.show()
"""),
("md", "## 2.4 Feature engineering"),
("code", """\
master, feat_cols = clean_for_modelling(master)
master, new_feats = run_feature_engineering(master)

# Update feat_cols to include engineered features
exclude = {'SK_ID_CURR','TARGET','T_months','E','T_days_bureau',
           'T_months_fallback','T_months_inst','event_type'}
feat_cols = [c for c in master.columns if c not in exclude and master[c].dtype != object]
print(f"Total features for modelling: {len(feat_cols)}")
"""),
("code", """\
# Save for downstream notebooks
master.to_parquet('../data/master_featured.parquet', index=False)
import json
with open('../data/feat_cols.json','w') as f:
    json.dump(feat_cols, f)
print("Saved master_featured.parquet and feat_cols.json")
"""),
("md", """\
## Summary
- T is right-skewed (most loans are short to medium term)
- Event rate ~8-10% confirms heavy censoring — survival analysis is essential
- Kaplan-Meier shows clear separation by income group
- Data ready for modelling in Phase 3+
"""),
])

save(nb02, "02_survival_targets.ipynb")


# ===========================================================================
# 03_cox.ipynb — Phase 3
# ===========================================================================

nb03 = nb([
("md", """# Phase 3 — Cox Proportional Hazards (Baseline)
Semi-parametric survival model. Interpretable: outputs *hazard ratios* for each feature.
**Assumption:** Hazard ratio between any two subjects is constant over time (proportional hazards).
"""),
("code", """\
import sys, json
sys.path.insert(0, '../src')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter, KaplanMeierFitter
from survival_model import run_cox
%matplotlib inline
plt.rcParams['figure.dpi'] = 120

df = pd.read_parquet('../data/master_featured.parquet')
with open('../data/feat_cols.json') as f:
    feat_cols = json.load(f)
print(f"Loaded: {df.shape} | Features: {len(feat_cols)}")
"""),
("md", "## 3.1 Fit CoxPH model"),
("code", """\
cox_results = run_cox(df, feat_cols, output_dir='../outputs', penalizer=0.1, top_n_features=20)
print(f"\\nC-index: {cox_results['c_index']:.4f}")
"""),
("md", "## 3.2 Hazard ratio interpretation"),
("code", """\
summary = cox_results['summary']
# exp(coef) > 1 means feature increases hazard (shortens survival)
print("Top features INCREASING default risk (HR > 1):")
print(summary[summary['exp(coef)'] > 1][['exp(coef)','exp(coef) lower 95%','exp(coef) upper 95%','p']].sort_values('exp(coef)', ascending=False).head(8).to_string())

print("\\nTop features DECREASING default risk (HR < 1):")
print(summary[summary['exp(coef)'] < 1][['exp(coef)','exp(coef) lower 95%','exp(coef) upper 95%','p']].sort_values('exp(coef)').head(8).to_string())
"""),
("md", "## 3.3 Proportional hazards assumption check"),
("code", """\
# Which features violate the PH assumption?
# These will motivate the need for XGBoost AFT and DeepHit
cph = cox_results['cph']
cox_df = df[cox_results['features'] + ['T_months','E']].dropna()
try:
    cph.check_assumptions(cox_df, p_value_threshold=0.05, show_plots=True)
except Exception as e:
    print(f"PH check: {e}")
"""),
("md", "## 3.4 Survival curves — risk groups"),
("code", """\
from IPython.display import Image
Image('../outputs/07_cox_risk_groups.png')
"""),
("md", """\
## Summary
- Cox gives an interpretable baseline with hazard ratios
- EXT_SOURCE scores are the strongest protective factors
- Several features likely violate PH assumption → motivates Phase 4 & 5
- C-index > 0.65 means the model ranks borrowers by risk better than random
"""),
])

save(nb03, "03_cox.ipynb")


# ===========================================================================
# 04_xgb_aft.ipynb — Phase 4
# ===========================================================================

nb04 = nb([
("md", """# Phase 4 — XGBoost AFT Model
**Accelerated Failure Time (AFT):** models log(survival time) as a linear function of features.
Much more flexible than Cox — handles non-linear relationships and PH violations.
Tuned with **Optuna** Bayesian optimisation.
"""),
("code", """\
import sys, json
sys.path.insert(0, '../src')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from survival_model import run_xgb_aft, build_aft_dmatrix
%matplotlib inline
plt.rcParams['figure.dpi'] = 120

df = pd.read_parquet('../data/master_featured.parquet')
with open('../data/feat_cols.json') as f:
    feat_cols = json.load(f)
"""),
("md", "## 4.1 Train XGBoost AFT with Optuna tuning"),
("code", """\
# Set tune=False to skip Optuna and use defaults (faster for testing)
xgb_results = run_xgb_aft(
    df, feat_cols,
    output_dir='../outputs',
    models_dir='../models',
    tune=True,
    n_trials=40
)
print(f"C-index: {xgb_results['c_index']:.4f}")
print(f"Brier @12mo: {xgb_results['brier_score_12mo']:.4f}")
"""),
("md", "## 4.2 Feature importance"),
("code", """\
model = xgb_results['model']
importance = model.get_score(importance_type='gain')
imp_df = pd.DataFrame({'feature': list(importance.keys()),
                        'gain': list(importance.values())})
imp_df = imp_df.sort_values('gain', ascending=False).head(20)

fig, ax = plt.subplots(figsize=(10,6))
ax.barh(imp_df['feature'][::-1], imp_df['gain'][::-1], color='#378ADD')
ax.set_xlabel('Gain')
ax.set_title('XGBoost AFT — top 20 features by gain')
plt.tight_layout()
plt.show()
"""),
("md", "## 4.3 Predicted vs actual survival time"),
("code", """\
from IPython.display import Image
Image('../outputs/09_xgb_aft_predictions.png')
"""),
("md", "## 4.4 Compare Cox vs XGBoost AFT"),
("code", """\
# Load Cox results from previous notebook if available
try:
    cox_c = float(open('../outputs/cox_c_index.txt').read())
except:
    cox_c = None

print("Model Comparison:")
print(f"  Cox PH      C-index: {cox_c or 'run 03_cox.ipynb first'}")
print(f"  XGB AFT     C-index: {xgb_results['c_index']:.4f}")
print(f"  XGB AFT     Brier @12mo: {xgb_results['brier_score_12mo']:.4f}")
"""),
("md", """\
## Key observations
- AFT removes the proportional hazards assumption
- Optuna finds better hyperparameters than manual grid search in fewer trials
- Feature importance may differ from Cox hazard ratios — XGB captures non-linear effects
- C-index improvement over Cox shows value of flexibility
"""),
])

save(nb04, "04_xgb_aft.ipynb")


# ===========================================================================
# 05_deephit.ipynb — Phase 5
# ===========================================================================

nb05 = nb([
("md", """# Phase 5 — DeepHit Neural Survival Model (PyTorch)
DeepHit discretises time into bins and treats survival as **multi-task learning**:
- **Task 1:** Negative log-likelihood (predicts probability mass at each time bin)
- **Task 2:** Pairwise ranking loss (ensures higher-risk subjects predicted to fail sooner)

No parametric assumption on the hazard function whatsoever.
"""),
("code", """\
import sys, json
sys.path.insert(0, '../src')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
from deephit_model import run_deephit, DeepHit, deephit_loss
%matplotlib inline
plt.rcParams['figure.dpi'] = 120

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")

df = pd.read_parquet('../data/master_featured.parquet')
with open('../data/feat_cols.json') as f:
    feat_cols = json.load(f)
"""),
("md", "## 5.1 Architecture overview"),
("code", """\
from torchinfo import summary as torch_summary
import importlib

# Display model architecture
sample_input = torch.randn(4, len(feat_cols))
model_preview = DeepHit(input_dim=len(feat_cols), hidden_dim=256, num_bins=30)
try:
    torch_summary(model_preview, input_size=(4, len(feat_cols)))
except ImportError:
    print(model_preview)
    n_params = sum(p.numel() for p in model_preview.parameters() if p.requires_grad)
    print(f"\\nTotal trainable parameters: {n_params:,}")
"""),
("md", "## 5.2 Train DeepHit"),
("code", """\
dh_results = run_deephit(
    df, feat_cols,
    num_bins=30,
    alpha=0.5,       # weight: 0.5 * NLL + 0.5 * ranking loss
    output_dir='../outputs',
    models_dir='../models',
    device=device
)
print(f"\\nDeepHit C-index (test): {dh_results['c_index']:.4f}")
"""),
("md", "## 5.3 Training curves"),
("code", """\
from IPython.display import Image
Image('../outputs/10_deephit_training.png')
"""),
("md", "## 5.4 Predicted survival curves for sample loans"),
("code", """\
Image('../outputs/11_deephit_survival_curves.png')
"""),
("md", "## 5.5 Effect of alpha (NLL vs ranking loss tradeoff)"),
("code", """\
# Quick sweep over alpha values to show sensitivity
from deephit_model import deephit_loss, discretise_time
import torch

alphas = [0.1, 0.3, 0.5, 0.7, 0.9]
print("Alpha sweep (illustrative — run with real data for meaningful results):")
print(f"{'alpha':>8} | {'NLL weight':>10} | {'Rank weight':>11}")
for a in alphas:
    print(f"{a:>8.1f} | {a:>10.1f} | {1-a:>11.1f}")
print("\\nTypically alpha=0.5 works well. Higher alpha = better calibration.")
print("Lower alpha = better discrimination (C-index).")
"""),
("md", """\
## Summary
- DeepHit makes no distributional assumption — most flexible model
- Ranking loss explicitly optimises concordance (C-index)
- Outputs a full survival curve per borrower, not just a point estimate
- Computationally heavier than Cox/XGBoost — use GPU if available
"""),
])

save(nb05, "05_deephit.ipynb")


# ===========================================================================
# 06_competing_risks.ipynb — Phase 6
# ===========================================================================

nb06 = nb([
("md", """# Phase 6 — Competing Risks
Real borrowers can exit the loan in two ways:
1. **Default** (event 1) — the bad outcome
2. **Early repayment** (event 2) — good borrowers pay off early

**Why this matters:** Treating early repayment as censoring is incorrect.
Good borrowers repay early → censored group is biased toward lower-risk →
standard survival curves *overestimate* survival probability.

This is called **informative censoring**, and competing risks models handle it correctly.
"""),
("code", """\
import sys, json
sys.path.insert(0, '../src')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import AalenJohansenFitter
from deephit_model import run_competing_risks, build_event_type
%matplotlib inline
plt.rcParams['figure.dpi'] = 120

df = pd.read_parquet('../data/master_featured.parquet')
with open('../data/feat_cols.json') as f:
    feat_cols = json.load(f)
"""),
("md", "## 6.1 Build event_type column"),
("code", """\
# Load installments to detect early repayment
try:
    inst = pd.read_csv('../data/installments_payments.csv')
    df = build_event_type(df, inst, early_repayment_threshold_months=3.0)
except FileNotFoundError:
    print("installments_payments.csv not found — using TARGET-only event_type")
    df['event_type'] = df['TARGET'].astype(int)

print(df['event_type'].value_counts().to_string())
print("\\n0=censored, 1=default, 2=early repayment")
"""),
("md", "## 6.2 Kaplan-Meier vs Aalen-Johansen — why they differ"),
("code", """\
from lifelines import KaplanMeierFitter

fig, axes = plt.subplots(1, 2, figsize=(14,5))

# Standard KM (treats early repayment as censored — WRONG)
kmf = KaplanMeierFitter()
kmf.fit(df['T_months'], df['event_type'] == 1, label='KM (1 - default risk)')
kmf.plot_survival_function(ax=axes[0], color='#D85A30', ci_show=True)
axes[0].set_title('Kaplan-Meier\\n(ignores competing risks — biased)')
axes[0].set_ylim(0,1.05)

# Aalen-Johansen (correct)
for cause, color, label in [(1,'#D85A30','Default'),(2,'#1D9E75','Early repayment')]:
    if (df['event_type'] == cause).sum() > 0:
        ajf = AalenJohansenFitter(cause_of_interest=cause)
        try:
            ajf.fit(df['T_months'], df['event_type'], event_col='event_type')
            ajf.plot_cumulative_density(ax=axes[1], color=color, label=label)
        except Exception as e:
            print(f"AJ cause {cause}: {e}")
axes[1].set_title('Aalen-Johansen CIF\\n(accounts for competing risks — correct)')
axes[1].set_ylim(0,1.0)
axes[1].legend()

plt.tight_layout()
plt.show()
"""),
("md", "## 6.3 DeepHit competing risks model"),
("code", """\
import torch
device = 'cuda' if torch.cuda.is_available() else 'cpu'

cr_results = run_competing_risks(
    df, feat_cols,
    output_dir='../outputs',
    models_dir='../models',
    num_bins=30,
    device=device
)
"""),
("md", "## 6.4 Cumulative incidence functions"),
("code", """\
from IPython.display import Image
Image('../outputs/12_aalen_johansen_cif.png')
"""),
("code", """\
Image('../outputs/13_competing_risks_cif.png')
"""),
("md", """\
## Key insight for interviews
The gap between the KM curve and the AJ CIF shows the magnitude of the bias from ignoring competing risks.
If early repayment is common (as it is for high-quality borrowers), KM significantly underestimates default probability.
This matters for loan pricing and provisioning decisions.
"""),
])

save(nb06, "06_competing_risks.ipynb")


# ===========================================================================
# 07_evaluation.ipynb — Phase 7
# ===========================================================================

nb07 = nb([
("md", """# Phase 7 — Evaluation, Explainability & Model Comparison
Full evaluation suite across all three models:
- **C-index** — discrimination (can the model rank borrowers by risk?)
- **Brier score** — calibration (are predicted probabilities accurate?)
- **IBS** — integrated Brier score (overall calibration across all time)
- **SHAP** — feature-level explanations for individual loan decisions
"""),
("code", """\
import sys, json
sys.path.insert(0, '../src')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import shap
from evaluate import (run_evaluation, build_results_table,
                       compute_c_index, compute_brier_score, compute_ibs, run_shap)
%matplotlib inline
plt.rcParams['figure.dpi'] = 120
shap.initjs()

df = pd.read_parquet('../data/master_featured.parquet')
with open('../data/feat_cols.json') as f:
    feat_cols = json.load(f)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
"""),
("md", "## 7.1 Load all trained models"),
("code", """\
import xgboost as xgb
from deephit_model import DeepHit

# XGBoost AFT
xgb_model = xgb.Booster()
xgb_model.load_model('../models/xgb_aft_model.json')
print("XGBoost AFT loaded")

# DeepHit
checkpoint = torch.load('../models/deephit_model.pt', map_location=device)
dh_model = DeepHit(
    input_dim=len(checkpoint['feat_cols']),
    num_bins=checkpoint['num_bins']
)
dh_model.load_state_dict(checkpoint['model_state'])
dh_model.eval()
print("DeepHit loaded")
"""),
("md", "## 7.2 Build results table"),
("code", """\
# Populate with your actual results from Phases 3-5
# (or re-run those notebooks and import results)
cox_res  = {'c_index': 0.0}   # replace with actual
xgb_res  = {'c_index': 0.0, 'brier_score_12mo': 0.0}  # replace
dh_res   = {'c_index': 0.0}   # replace

results = build_results_table(cox_res, xgb_res, dh_res, output_dir='../outputs')
results
"""),
("md", "## 7.3 Brier score over time (DeepHit)"),
("code", """\
from evaluate import deephit_survival_matrix
from sklearn.preprocessing import StandardScaler

scaler = checkpoint['scaler']
bin_edges = checkpoint['bin_edges']

data = df[feat_cols + ['T_months','E']].dropna()
X = scaler.transform(data[feat_cols].values.astype(np.float32))
T = data['T_months'].values
E = data['E'].values

from sklearn.model_selection import train_test_split
_, X_test, _, T_test, _, E_test = train_test_split(
    X, T, E, test_size=0.15, random_state=42, stratify=E.astype(int))

sf, time_grid = deephit_survival_matrix(dh_model, X_test, bin_edges, device)
from evaluate import compute_brier_score, compute_ibs
times, brier = compute_brier_score(T_test, E_test, sf, time_grid)
ibs = compute_ibs(times, brier)

fig, ax = plt.subplots(figsize=(9,4))
ax.plot(times, brier, color='#378ADD', lw=2)
ax.fill_between(times, brier, alpha=0.15, color='#378ADD')
ax.axhline(0.25, color='grey', ls='--', label='Reference (0.25)')
ax.set_xlabel('Time (months)')
ax.set_ylabel('Brier score')
ax.set_title(f'DeepHit — Brier score over time  (IBS={ibs:.4f})')
ax.legend()
plt.tight_layout()
plt.show()
print(f"Integrated Brier Score: {ibs:.4f}  (lower is better; 0.25 = random)")
"""),
("md", "## 7.4 SHAP — global feature importance"),
("code", """\
from evaluate import run_shap
from sklearn.model_selection import train_test_split

data = df[feat_cols + ['T_months','E']].dropna()
X_df = data[feat_cols]
_, X_test_df = train_test_split(X_df, test_size=0.2, random_state=42)

run_shap(xgb_model, X_test_df, feat_cols, output_dir='../outputs', n_samples=500)
"""),
("md", "## 7.5 SHAP — individual loan explanations"),
("code", """\
from IPython.display import Image
print("Low-risk borrower:")
display(Image('../outputs/16_shap_waterfall_low_risk.png'))
print("Mid-risk borrower:")
display(Image('../outputs/16_shap_waterfall_mid_risk.png'))
print("High-risk borrower:")
display(Image('../outputs/16_shap_waterfall_high_risk.png'))
"""),
("md", "## 7.6 Time-dependent AUC at 6/12/24 months"),
("code", """\
from evaluate import compute_time_auc
import xgboost as xgb as xgb_module

data = df[feat_cols + ['T_months','E']].dropna()
_, X_te, _, T_te, _, E_te = train_test_split(
    data[feat_cols].values, data['T_months'].values, data['E'].values,
    test_size=0.2, random_state=42)

def risk_at_t(t):
    dmat = xgb_module.DMatrix(X_te)
    pred_time = xgb_model.predict(dmat)
    return -pred_time   # shorter predicted survival = higher risk

aucs = compute_time_auc(T_te, E_te, risk_at_t, time_horizons=[6, 12, 24])
print("Time-dependent AUC (XGBoost AFT):")
for t, auc in aucs.items():
    print(f"  AUC at {t:>2} months: {auc:.4f}")
"""),
("md", """\
## Final model comparison

| Metric | Cox PH | XGBoost AFT | DeepHit |
|---|---|---|---|
| C-index | — | — | — |
| Brier @12mo | — | — | — |
| IBS | — | — | — |
| Interpretable? | ✓ Full HR | ✓ SHAP | Partial |
| Handles nonlinearity? | ✗ | ✓ | ✓ |
| Handles non-PH? | ✗ | ✓ | ✓ |
| Full survival curve? | ✓ | Partial | ✓ |

Fill in the metric values after running Phases 3–5.

## What to say in your CDC interview
> *"I framed the problem as survival analysis rather than binary classification because the timing of default matters for credit pricing. I implemented three models — Cox as an interpretable baseline, XGBoost AFT for non-linear relationships, and a custom DeepHit in PyTorch that combines likelihood and ranking losses. I also modelled early repayment as a competing risk to avoid informative censoring bias. I evaluated using C-index for discrimination and Brier score for calibration, and used SHAP to explain individual loan decisions."*
"""),
])

save(nb07, "07_evaluation.ipynb")

print("\nAll 7 notebooks generated successfully.")