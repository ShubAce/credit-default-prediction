"""
survival_model.py — Phase 3 & 4
Cox Proportional Hazards baseline + XGBoost AFT model with Optuna tuning.
"""

import warnings
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from typing import Any

from config import CFG

log = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Phase 3 — Cox Proportional Hazards
# ---------------------------------------------------------------------------

def run_cox(
    df: pd.DataFrame,
    feat_cols: list[str],
    output_dir: Path | None = None,
    penalizer: float = 0.1,
    top_n_features: int = 20,
) -> dict:
    """
    Fit a CoxPHFitter on the top_n_features most correlated with TARGET.

    Returns dict with keys:
        cph        — fitted CoxPHFitter object
        c_index    — concordance index on full data (use run_evaluate for test split)
        summary    — DataFrame of hazard ratios
    """
    from lifelines import CoxPHFitter

    if output_dir is None:
        output_dir = CFG.output.outputs_dir
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Cox can't handle hundreds of features well — select top N by |correlation with TARGET|
    corr_with_target = (df[feat_cols + ["TARGET"]]
                        .corr()["TARGET"]
                        .abs()
                        .sort_values(ascending=False)
                        .drop("TARGET"))
    selected = corr_with_target.head(top_n_features).index.tolist()
    print(f"  Selected {len(selected)} features for Cox model.")

    cox_df = df[selected + ["T_months", "E"]].dropna()
    print(f"  Cox training rows: {len(cox_df):,}")

    # Fit
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(cox_df, duration_col="T_months", event_col="E", show_progress=False)
    cph.print_summary(style="ascii", decimals=3)

    c_index = cph.concordance_index_
    print(f"\n  C-index (train): {c_index:.4f}  "
          f"{'[OK] viable baseline' if c_index > 0.65 else '[Warning] below 0.65 — check features'}")

    # Check PH assumption
    print("\n  Checking proportional hazards assumption...")
    try:
        cph.check_assumptions(cox_df, p_value_threshold=0.05, show_plots=False)
    except Exception as e:
        print(f"  PH check warning: {e}")

    # Plot 1: Survival curves for high vs low risk groups
    _plot_cox_risk_groups(cph, cox_df, output_dir)

    # Plot 2: Hazard ratios (forest plot)
    _plot_hazard_ratios(cph, output_dir)

    summary = cph.summary

    return {"cph": cph, "c_index": c_index, "summary": summary, "features": selected}


def _plot_cox_risk_groups(cph, cox_df: pd.DataFrame, output_dir: Path) -> None:
    from lifelines import KaplanMeierFitter

    # Split into risk tertiles by partial hazard
    ph = cph.predict_partial_hazard(cox_df)
    low_idx  = ph[ph <= ph.quantile(0.33)].index
    high_idx = ph[ph >= ph.quantile(0.66)].index

    fig, ax = plt.subplots(figsize=(9, 5))
    for idx, label, color in [
        (low_idx,  "Low risk (bottom 33%)",  "#1D9E75"),
        (high_idx, "High risk (top 33%)",    "#D85A30"),
    ]:
        kmf = KaplanMeierFitter()
        kmf.fit(cox_df.loc[idx, "T_months"],
                event_observed=cox_df.loc[idx, "E"],
                label=label)
        kmf.plot_survival_function(ax=ax, ci_show=True, color=color)

    ax.set_xlabel("Time (months)")
    ax.set_ylabel("Survival probability")
    ax.set_title("Cox — survival curves by risk group", fontsize=13)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    fig.savefig(output_dir / "07_cox_risk_groups.png", dpi=150)
    plt.close()
    print("  Saved: 07_cox_risk_groups.png")


def _plot_hazard_ratios(cph, output_dir: Path) -> None:
    summary = cph.summary.sort_values("exp(coef)")
    fig, ax = plt.subplots(figsize=(9, max(5, len(summary) * 0.35)))

    y_pos = np.arange(len(summary))
    ax.barh(y_pos, np.log(summary["exp(coef)"]),
            xerr=[
                np.log(summary["exp(coef)"]) - np.log(summary["exp(coef) lower 95%"]),
                np.log(summary["exp(coef) upper 95%"]) - np.log(summary["exp(coef)"]),
            ],
            color=["#D85A30" if v > 0 else "#1D9E75"
                   for v in np.log(summary["exp(coef)"])],
            alpha=0.8, height=0.6)

    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(summary.index, fontsize=8)
    ax.set_xlabel("log(Hazard Ratio)  — right of 0 = higher default risk")
    ax.set_title("Cox — feature hazard ratios with 95% CI", fontsize=13)
    plt.tight_layout()
    fig.savefig(output_dir / "08_cox_hazard_ratios.png", dpi=150)
    plt.close()
    print("  Saved: 08_cox_hazard_ratios.png")


# ---------------------------------------------------------------------------
# Phase 4 — XGBoost AFT
# ---------------------------------------------------------------------------

def build_aft_dmatrix(
    X: pd.DataFrame,
    T: pd.Series,
    E: pd.Series,
):
    """
    Build XGBoost DMatrix for AFT survival objective.
    Censored observations get y_upper = +inf.
    """
    import xgboost as xgb

    T_list = T.tolist()
    E_list = E.tolist()
    y_lower = np.array(T_list, dtype=float)
    y_upper = np.array([t if e == 1 else np.inf for t, e in zip(T_list, E_list)], dtype=float)

    dtrain = xgb.DMatrix(X)
    dtrain.set_float_info("label_lower_bound", y_lower)
    dtrain.set_float_info("label_upper_bound", y_upper)
    return dtrain


def train_xgb_aft(
    X_train: pd.DataFrame,
    T_train: pd.Series,
    E_train: pd.Series,
    params: dict | None = None,
    num_boost_round: int = 300,
) -> Any:
    """
    Train XGBoost AFT model with given params.
    """
    import xgboost as xgb

    default_params = {
        "objective": "survival:aft",
        "eval_metric": "aft-nloglik",
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": 1.0,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 50,
        "tree_method": "hist",
        "seed": 42,
        "verbosity": 0,
    }
    if params:
        default_params.update(params)

    dtrain = build_aft_dmatrix(X_train, T_train, E_train)
    model = xgb.train(
        default_params,
        dtrain,
        num_boost_round=num_boost_round,
        verbose_eval=False,
    )
    return model


def tune_xgb_aft(
    X_train: pd.DataFrame,
    T_train: pd.Series,
    E_train: pd.Series,
    n_trials: int = 50,
    cv_folds: int = 3,
) -> dict:
    """
    Optuna hyperparameter tuning for XGBoost AFT.
    Optimises C-index via cross-validation.
    Returns best_params dict.
    """
    import xgboost as xgb
    import optuna
    from sklearn.model_selection import KFold
    from lifelines.utils import concordance_index

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {
            "objective": "survival:aft",
            "eval_metric": "aft-nloglik",
            "aft_loss_distribution": trial.suggest_categorical(
                "aft_loss_distribution", ["normal", "logistic", "extreme"]),
            "aft_loss_distribution_scale": trial.suggest_float("scale", 0.5, 2.0),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 10, 100),
            "tree_method": "hist",
            "seed": 42,
            "verbosity": 0,
        }
        num_boost_round = trial.suggest_int("num_boost_round", 100, 500)

        kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        c_indices = []
        for train_idx, val_idx in kf.split(X_train):
            Xtr, Xval = X_train.iloc[train_idx], X_train.iloc[val_idx]
            Ttr, Tval = T_train.iloc[train_idx], T_train.iloc[val_idx]
            Etr, Eval = E_train.iloc[train_idx], E_train.iloc[val_idx]

            dtrain = build_aft_dmatrix(Xtr, Ttr, Etr)
            model = xgb.train(params, dtrain, num_boost_round=num_boost_round,
                              verbose_eval=False)

            dval = xgb.DMatrix(Xval)
            pred_time = model.predict(dval)   # predicted survival time
            ci = concordance_index(Tval, pred_time, Eval)
            c_indices.append(ci)

        return np.mean(c_indices)

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials,
                   show_progress_bar=True, n_jobs=1)

    print(f"\n  Best C-index (CV): {study.best_value:.4f}")
    print(f"  Best params: {study.best_params}")

    return study.best_params


def run_xgb_aft(
    df: pd.DataFrame,
    feat_cols: list[str],
    output_dir: Path | None = None,
    models_dir: Path | None = None,
    tune: bool = True,
    n_trials: int = 50,
) -> dict:
    """
    Full Phase 4 pipeline:
    - train/test split
    - optional Optuna tuning
    - train final model
    - evaluate and plot
    Returns dict with model, c_index, brier_score.
    """
    import xgboost as xgb
    from sklearn.model_selection import train_test_split
    from lifelines.utils import concordance_index

    if output_dir is None:
        output_dir = CFG.output.outputs_dir
    else:
        output_dir = Path(output_dir)
    if models_dir is None:
        models_dir = CFG.model.models_dir
    else:
        models_dir = Path(models_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Prepare data
    data = df[feat_cols + ["T_months", "E"]].dropna()
    X = data[feat_cols]
    T = data["T_months"]
    E = data["E"]

    X_train, X_test, T_train, T_test, E_train, E_test = train_test_split(
        X, T, E, test_size=0.2, random_state=42, stratify=E
    )
    print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")

    model_path = models_dir / "xgb_aft_model.json"
    if model_path.exists():
        print(f"  Pre-trained XGBoost model found at {model_path}. Loading from disk instead of training...")
        model = xgb.Booster()
        model.load_model(str(model_path))
    else:
        # Tune or use defaults
        best_params = None
        if tune:
            print("\n  Running Optuna tuning (this takes a few minutes)...")
            best_params = tune_xgb_aft(X_train, T_train, E_train, n_trials=n_trials)

        # Train final model
        model = train_xgb_aft(X_train, T_train, E_train, params=best_params)

    # Predict (XGBoost AFT predicts survival time, not hazard)
    dtest = xgb.DMatrix(X_test)
    pred_time = model.predict(dtest)

    # C-index (higher predicted time = lower risk)
    c_idx = concordance_index(T_test, pred_time, E_test)
    print(f"\n  XGBoost AFT — C-index (test): {c_idx:.4f}")

    # Brier score at 12 months
    brier = _compute_brier_score_at_t(pred_time, T_test, E_test, t=12.0)
    print(f"  XGBoost AFT — Brier score @12mo: {brier:.4f}")

    # Save model
    model_path = models_dir / "xgb_aft_model.json"
    model.save_model(str(model_path))
    print(f"  Model saved → {model_path}")

    # Plots
    _plot_xgb_survival_samples(model, X_test, T_test, E_test, output_dir)

    return {
        "model": model,
        "c_index": c_idx,
        "brier_score_12mo": brier,
        "X_test": X_test,
        "T_test": T_test,
        "E_test": E_test,
        "feat_cols": feat_cols,
    }


def _compute_brier_score_at_t(
    pred_time: np.ndarray,
    T_test: pd.Series,
    E_test: pd.Series,
    t: float,
) -> float:
    """
    Simplified Brier score at a single time point t.
    Uses a naive step-function estimate: P(survive to t) = sigmoid(pred_time - t).
    For proper IPCW-weighted Brier use scikit-survival's brier_score().
    """
    # Probability of surviving beyond t: logistic mapping of predicted time
    prob_survive = 1 / (1 + np.exp(-(pred_time - t) / np.std(pred_time)))

    T_arr = T_test.to_numpy()
    E_arr = E_test.to_numpy()
    y_true = np.array((T_arr > t) | ((T_arr <= t) & (E_arr == 0)), dtype=float)
    # For Brier: y=1 if survived past t, y=0 if event before t
    y_true_strict = np.array(T_arr > t, dtype=float)

    brier = np.mean((prob_survive - y_true_strict) ** 2)
    return brier


def _plot_xgb_survival_samples(model, X_test, T_test, E_test, output_dir):
    """
    Plot predicted vs actual survival times for 20 random test samples.
    """
    import xgboost as xgb

    np.random.seed(42)
    n = min(20, len(X_test))
    idx = np.random.choice(len(X_test), n, replace=False)

    dtest_sample = xgb.DMatrix(X_test.iloc[idx])
    pred = model.predict(dtest_sample)
    actual = T_test.values[idx]
    events = E_test.values[idx]

    fig, ax = plt.subplots(figsize=(9, 5))
    x_pos = np.arange(n)
    ax.scatter(x_pos, actual, color="#378ADD", label="Actual T", zorder=3, s=60)
    ax.scatter(x_pos, pred,   color="#D85A30", marker="x",
               label="Predicted T", zorder=3, s=80, linewidths=2)
    for i in range(n):
        ax.plot([x_pos[i], x_pos[i]], [actual[i], pred[i]],
                color="grey", alpha=0.4, linewidth=1)
    # Mark defaulted events
    default_pos = x_pos[events == 1]
    ax.scatter(default_pos, actual[events == 1], color="#D85A30",
               s=100, zorder=4, label="Defaulted (E=1)", marker="^")
    ax.set_xticks([])
    ax.set_xlabel("Test samples (random)")
    ax.set_ylabel("Duration (months)")
    ax.set_title("XGBoost AFT — predicted vs actual survival time", fontsize=13)
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_dir / "09_xgb_aft_predictions.png", dpi=150)
    plt.close()
    print("  Saved: 09_xgb_aft_predictions.png")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from preprocessing import load_raw_tables, build_master_df, build_survival_targets, clean_for_modelling

    root = Path(__file__).resolve().parents[1]
    out  = root / "outputs"
    mdl  = root / "models"

    print("=== Loading & preparing data ===")
    processed = root / "data" / "master_processed.parquet"
    if processed.exists():
        df = pd.read_parquet(processed)
        # Reconstruct feat_cols (all numeric except identifiers)
        exclude = {"SK_ID_CURR", "TARGET", "T_months", "E",
                   "T_days_bureau", "T_months_fallback", "T_months_inst"}
        feat_cols = [c for c in df.columns if c not in exclude
                     and df[c].dtype != object]
    else:
        tables = load_raw_tables(root / "data")
        df = build_master_df(tables)
        df = build_survival_targets(df, tables.get("bureau"), tables.get("installments"))
        df, feat_cols = clean_for_modelling(df)

    print("\n=== Phase 3: Cox Proportional Hazards ===")
    cox_results = run_cox(df, feat_cols, output_dir=out)

    print("\n=== Phase 4: XGBoost AFT ===")
    xgb_results = run_xgb_aft(df, feat_cols, output_dir=out, models_dir=mdl,
                               tune=True, n_trials=30)

    print("\n=== Results Summary ===")
    print(f"  Cox     C-index: {cox_results['c_index']:.4f}")
    print(f"  XGB AFT C-index: {xgb_results['c_index']:.4f}")
    print(f"  XGB AFT Brier @12mo: {xgb_results['brier_score_12mo']:.4f}")