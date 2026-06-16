"""
evaluate.py — Phase 7
Full evaluation suite: C-index, Brier/IBS for all models, time-AUC, SHAP.
Produces the final comparison table across Cox, XGBoost AFT, and DeepHit.
"""

import warnings
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from pathlib import Path

from config import CFG

log = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# 1. Metric helpers
# ---------------------------------------------------------------------------

def compute_c_index(T_true: np.ndarray, risk_score: np.ndarray, E: np.ndarray) -> float:
    """Concordance index. risk_score: higher = more risk."""
    from lifelines.utils import concordance_index
    return concordance_index(T_true, -risk_score, E)


def compute_brier_score(
    T_true: np.ndarray,
    E: np.ndarray,
    survival_fn: np.ndarray,     # (n_samples, n_time_points)
    time_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Time-dependent Brier score. Uses IPCW from scikit-survival if available,
    falls back to naive estimate.
    Returns (times, scores).
    """
    try:
        from sksurv.metrics import brier_score as sk_brier
        from sksurv.util import Surv

        y = Surv.from_arrays(E.astype(bool), T_true)
        times_valid = time_grid[
            (time_grid > T_true.min()) & (time_grid < T_true.max())
        ]
        sf_valid = survival_fn[:, np.searchsorted(time_grid, times_valid)]
        _, scores = sk_brier(y, y, sf_valid, times_valid)
        return times_valid, scores

    except Exception:
        # Naive fallback without IPCW
        scores = []
        for j, t in enumerate(time_grid):
            sf_t = survival_fn[:, j]
            y_true = (T_true > t).astype(float)
            scores.append(np.mean((sf_t - y_true) ** 2))
        return time_grid, np.array(scores)


def compute_ibs(times: np.ndarray, brier_scores: np.ndarray) -> float:
    """Integrated Brier Score — area under Brier curve, normalised by time range."""
    trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return trapz(brier_scores, times) / (times[-1] - times[0])


def compute_brier_at_t(
    T_true: np.ndarray,
    E: np.ndarray,
    survival_fn: np.ndarray,
    time_grid: np.ndarray,
    t: float,
) -> float:
    """Brier score at a single time point t."""
    idx = int(np.searchsorted(time_grid, t))
    idx = min(idx, len(time_grid) - 1)
    sf_t = survival_fn[:, idx]
    y_true = (T_true > t).astype(float)
    return float(np.mean((sf_t - y_true) ** 2))


def compute_time_auc(
    T_true: np.ndarray,
    E: np.ndarray,
    risk_score_fn,          # callable: t -> risk scores array (n_samples,)
    time_horizons: list,
) -> dict:
    """Time-dependent AUC at specific time horizons."""
    from sklearn.metrics import roc_auc_score
    results = {}
    for t in time_horizons:
        at_risk = T_true >= t
        if at_risk.sum() < 20:
            continue
        label = ((T_true <= t) & (E == 1)).astype(int)[at_risk]
        score = risk_score_fn(t)[at_risk]
        if label.sum() == 0 or label.sum() == at_risk.sum():
            continue
        try:
            results[t] = roc_auc_score(label, score)
        except Exception as e:
            log.warning(f"Time-AUC skipped at t={t}: {e}")
    return results


# ---------------------------------------------------------------------------
# 2. Model-specific survival function builders
# ---------------------------------------------------------------------------

def cox_survival_matrix(
    cph,
    cox_df: pd.DataFrame,
    time_grid: np.ndarray,
) -> np.ndarray:
    """Survival function matrix from CoxPHFitter. Returns (n_samples, n_times)."""
    sf = cph.predict_survival_function(cox_df, times=time_grid)
    return sf.values.T


def xgb_survival_matrix(
    model,
    X_test: np.ndarray | pd.DataFrame,
    T_test: np.ndarray,
    time_grid: np.ndarray,
    feat_cols: list | None = None,
) -> np.ndarray:
    """
    Approximate survival function from XGBoost AFT predicted survival times.
    Uses a log-normal approximation: S(t) = P(T_pred > t).
    Returns (n_samples, n_times).
    """
    import xgboost as xgb
    from scipy.stats import norm

    # Always pass a named DataFrame to avoid feature_names mismatch
    if isinstance(X_test, np.ndarray):
        if feat_cols is not None:
            X_test = pd.DataFrame(X_test, columns=feat_cols)
        else:
            # Fallback: use model's own feature names
            try:
                cols = model.feature_names
                X_test = pd.DataFrame(X_test, columns=cols)
            except Exception:
                X_test = pd.DataFrame(X_test)

    dm = xgb.DMatrix(X_test)
    pred_time = model.predict(dm)

    sigma = np.std(np.log(np.clip(pred_time, 1e-6, None)))
    mu    = np.log(np.clip(pred_time, 1e-6, None))

    sf = np.zeros((len(pred_time), len(time_grid)), dtype=np.float32)
    for j, t in enumerate(time_grid):
        if t <= 0:
            sf[:, j] = 1.0
        else:
            z = (np.log(t + 1e-6) - mu) / (sigma + 1e-6)
            sf[:, j] = 1.0 - norm.cdf(z)
    return sf


def deephit_survival_matrix(
    model,
    X_test: np.ndarray,
    bin_edges: np.ndarray,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Survival matrix from DeepHit. Returns (n_samples, num_bins), time_grid."""
    # Use the model's actual device, not the passed string
    actual_device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        Xt = torch.tensor(X_test, dtype=torch.float32).to(actual_device)
        sf = model.survival_function(Xt).cpu().numpy()
    time_grid = bin_edges[1:]
    return sf, time_grid


# ---------------------------------------------------------------------------
# 3. SHAP explainability
# ---------------------------------------------------------------------------

def run_shap(
    xgb_model,
    X_test: pd.DataFrame,
    feat_cols: list[str],
    output_dir: Path = None,
    n_samples: int = 500,
) -> None:
    """
    SHAP TreeExplainer on XGBoost AFT.
    Generates: beeswarm, bar, waterfall for low/mid/high risk borrowers.
    """
    import shap
    import xgboost as xgb

    if output_dir is None:
        output_dir = CFG.output.outputs_dir

    print("\n  Computing SHAP values...")
    X_sample = X_test.iloc[:n_samples] if len(X_test) > n_samples else X_test
    explainer  = shap.TreeExplainer(xgb_model)
    shap_values = explainer(X_sample)

    # Global beeswarm
    fig, _ = plt.subplots(figsize=(10, 8))
    shap.plots.beeswarm(shap_values, max_display=20, show=False)
    plt.title("SHAP — global feature importance (XGBoost AFT)", fontsize=13)
    plt.tight_layout()
    fig.savefig(output_dir / "14_shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: 14_shap_beeswarm.png")

    # Bar summary
    fig, _ = plt.subplots(figsize=(10, 6))
    shap.plots.bar(shap_values, max_display=15, show=False)
    plt.title("SHAP — mean absolute impact per feature", fontsize=13)
    plt.tight_layout()
    fig.savefig(output_dir / "15_shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: 15_shap_bar.png")

    # Waterfall: low / mid / high risk
    dm = xgb.DMatrix(X_sample)
    pred_times = xgb_model.predict(dm)
    low_idx  = int(np.argmax(pred_times))
    high_idx = int(np.argmin(pred_times))
    mid_idx  = int(np.argsort(pred_times)[len(pred_times) // 2])

    for name, idx in [("low_risk", low_idx), ("mid_risk", mid_idx), ("high_risk", high_idx)]:
        fig, _ = plt.subplots(figsize=(10, 6))
        shap.plots.waterfall(shap_values[idx], max_display=15, show=False)
        plt.title(f"SHAP waterfall — {name.replace('_', ' ')} borrower", fontsize=13)
        plt.tight_layout()
        fig.savefig(output_dir / f"16_shap_waterfall_{name}.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: 16_shap_waterfall_{name}.png")


# ---------------------------------------------------------------------------
# 4. Full comparison table
# ---------------------------------------------------------------------------

def build_results_table(
    cox_results: dict,
    xgb_results: dict,
    dh_results: dict,
    output_dir: Path = None,
) -> pd.DataFrame:
    """Assemble the final comparison table. Fills all metrics if available."""
    if output_dir is None:
        output_dir = CFG.output.outputs_dir

    rows = []

    if not cox_results and not xgb_results and not dh_results:
        log.warning("No model metrics provided — results table will be empty.")
        print("  No model metrics were provided yet; comparison table will be empty.")

    if cox_results:
        rows.append({
            "Model":        "Cox PH",
            "C-index":      _fmt(cox_results.get("c_index")),
            "Brier @12mo":  _fmt(cox_results.get("brier_12mo")),
            "IBS":          _fmt(cox_results.get("ibs")),
            "AUC @12mo":    _fmt(cox_results.get("auc_12mo")),
            "Notes": "Interpretable baseline; PH assumption violated by 11 features",
        })

    if xgb_results:
        rows.append({
            "Model":        "XGBoost AFT",
            "C-index":      _fmt(xgb_results.get("c_index")),
            "Brier @12mo":  _fmt(xgb_results.get("brier_score_12mo") or xgb_results.get("brier_12mo")),
            "IBS":          _fmt(xgb_results.get("ibs")),
            "AUC @12mo":    _fmt(xgb_results.get("auc_12mo")),
            "Notes": "Non-linear; handles PH violations; tuned with Optuna",
        })

    if dh_results:
        rows.append({
            "Model":        "DeepHit",
            "C-index":      _fmt(dh_results.get("c_index")),
            "Brier @12mo":  _fmt(dh_results.get("brier_12mo")),
            "IBS":          _fmt(dh_results.get("ibs")),
            "AUC @12mo":    _fmt(dh_results.get("auc_12mo")),
            "Notes": "Neural; NLL + ranking loss; no distributional assumption",
        })

    results_df = pd.DataFrame(rows)
    print("\n  ===== Model Comparison =====")
    print(results_df.to_string(index=False))

    results_df.to_csv(output_dir / "model_comparison.csv", index=False)
    print("  Saved: model_comparison.csv")

    # Styled PNG table
    fig, ax = plt.subplots(figsize=(14, 1.5 + len(rows) * 0.7))
    ax.axis("off")
    tbl = ax.table(
        cellText=results_df.values,
        colLabels=results_df.columns,
        loc="center", cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 2.2)
    for j in range(len(results_df.columns)):
        tbl[0, j].set_facecolor("#378ADD")
        tbl[0, j].set_text_props(color="white", weight="bold")
    try:
        c_vals = pd.to_numeric(results_df["C-index"], errors="coerce")
        best_row = int(c_vals.idxmax())
        for j in range(len(results_df.columns)):
            tbl[best_row + 1, j].set_facecolor("#E1F5EE")
    except Exception as e:
        log.warning(f"Could not highlight best row: {e}")
    ax.set_title("Model comparison — credit survival analysis", fontsize=13, pad=20)
    plt.tight_layout()
    fig.savefig(output_dir / "17_results_table.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: 17_results_table.png")

    return results_df


def _fmt(v) -> str:
    """Format a metric value: round floats, leave None/nan as '—'."""
    if v is None:
        return "—"
    try:
        f = float(v)
        return "—" if np.isnan(f) else f"{f:.4f}"
    except (TypeError, ValueError):
        return str(v)


# ---------------------------------------------------------------------------
# 5. Full Phase 7 pipeline
# ---------------------------------------------------------------------------

def run_evaluation(
    cox_results: dict,
    xgb_results: dict,
    dh_results: dict,
    df: pd.DataFrame,
    feat_cols: list[str],
    output_dir: Path = None,
    device: str = "cpu",
) -> dict:
    """
    Run full Phase 7 evaluation:
      - IBS + Brier@12mo + AUC@12mo for all three models
      - SHAP on XGBoost AFT
      - Brier curve plot for DeepHit
      - Final comparison table PNG + CSV
    Returns enriched results dicts with all computed metrics.
    """
    if output_dir is None:
        output_dir = CFG.output.outputs_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    horizons = CFG.eval.time_horizons_months   # [6, 12, 24, 36]

    # ── Prepare shared test set ───────────────────────────────────────────
    data = df[feat_cols + ["T_months", "E"]].dropna()
    # Cast to float32 — parquet may store as object dtype after reload
    X_all = data[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype("float32")
    T_all = data["T_months"].values.astype("float32")
    E_all = data["E"].values.astype("float32")
    from sklearn.model_selection import train_test_split
    _, X_te, _, T_te, _, E_te = train_test_split(
        X_all, T_all, E_all,
        test_size=CFG.eval.test_size,
        random_state=CFG.eval.random_seed,
    )

    # ── XGBoost AFT: IBS + AUC ───────────────────────────────────────────
    if xgb_results and "model" in xgb_results:
        print("\n  Computing XGBoost AFT — IBS & time-AUC...")
        import xgboost as xgb

        # Keep as named DataFrame — never convert to numpy to avoid feature name loss
        X_xgb = xgb_results.get("X_test", X_te)
        T_xgb = xgb_results.get("T_test", T_te)
        E_xgb = xgb_results.get("E_test", E_te)

        # Ensure it's a named DataFrame using model's own feature names
        model_feat_names = xgb_results["model"].feature_names
        if not isinstance(X_xgb, pd.DataFrame):
            X_xgb = pd.DataFrame(X_xgb, columns=model_feat_names)
        elif list(X_xgb.columns) != model_feat_names:
            X_xgb = pd.DataFrame(X_xgb.values, columns=model_feat_names)

        time_grid = np.linspace(1, float(np.asarray(T_xgb).max()) * 0.95, 60)
        sf_xgb = xgb_survival_matrix(
            xgb_results["model"], X_xgb, T_xgb, time_grid,
            feat_cols=model_feat_names,
        )
        times_x, brier_x = compute_brier_score(np.asarray(T_xgb), np.asarray(E_xgb), sf_xgb, time_grid)
        ibs_x = compute_ibs(times_x, brier_x)
        b12_x = compute_brier_at_t(np.asarray(T_xgb), np.asarray(E_xgb), sf_xgb, time_grid, 12.0)

        dm = xgb.DMatrix(X_xgb)
        pred_time_xgb = xgb_results["model"].predict(dm)

        def xgb_risk_at_t(t):
            return -pred_time_xgb  # shorter predicted survival = higher risk

        aucs_x = compute_time_auc(np.asarray(T_xgb), np.asarray(E_xgb), xgb_risk_at_t, horizons)

        xgb_results.update({
            "ibs": ibs_x,
            "brier_12mo": b12_x,
            "auc_12mo": aucs_x.get(12),
        })
        print(f"  XGBoost AFT  IBS={ibs_x:.4f}  Brier@12mo={b12_x:.4f}  "
              f"AUC@12mo={aucs_x.get(12, 'n/a')}")

        # Brier curve plot
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(times_x, brier_x, color="#D85A30", lw=2, label=f"XGBoost AFT (IBS={ibs_x:.4f})")
        ax.axhline(0.25, color="grey", ls="--", label="Reference (0.25)")
        ax.fill_between(times_x, brier_x, alpha=0.12, color="#D85A30")
        ax.set_xlabel("Time (months)")
        ax.set_ylabel("Brier score")
        ax.set_title("XGBoost AFT — Brier score over time", fontsize=13)
        ax.legend()
        plt.tight_layout()
        fig.savefig(output_dir / "19_xgb_brier_curve.png", dpi=150)
        plt.close()
        print("  Saved: 19_xgb_brier_curve.png")

    # ── DeepHit: IBS + AUC ───────────────────────────────────────────────
    if dh_results and "model" in dh_results:
        print("\n  Computing DeepHit — IBS & time-AUC...")
        X_dh      = dh_results["X_test"]
        T_dh      = dh_results["T_test"]
        E_dh      = dh_results["E_test"]
        bin_edges = dh_results["bin_edges"]

        sf_dh, time_grid_dh = deephit_survival_matrix(
            dh_results["model"], X_dh, bin_edges, device
        )
        times_dh, brier_dh = compute_brier_score(T_dh, E_dh, sf_dh, time_grid_dh)
        ibs_dh = compute_ibs(times_dh, brier_dh)
        b12_dh = compute_brier_at_t(T_dh, E_dh, sf_dh, time_grid_dh, 12.0)

        # Risk score = negative expected survival time
        dh_device = next(dh_results["model"].parameters()).device
        with torch.no_grad():
            Xt = torch.tensor(X_dh, dtype=torch.float32).to(dh_device)
            pmf = dh_results["model"](Xt)
            bins_t = torch.arange(pmf.shape[1], dtype=torch.float32).to(dh_device)
            expected_t_dh = (pmf * bins_t).sum(1).cpu().numpy()

        def dh_risk_at_t(t):
            return -expected_t_dh

        aucs_dh = compute_time_auc(T_dh, E_dh, dh_risk_at_t, horizons)

        dh_results.update({
            "ibs": ibs_dh,
            "brier_12mo": b12_dh,
            "auc_12mo": aucs_dh.get(12),
        })
        print(f"  DeepHit      IBS={ibs_dh:.4f}  Brier@12mo={b12_dh:.4f}  "
              f"AUC@12mo={aucs_dh.get(12, 'n/a')}")

        # Brier curve plot
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(times_dh, brier_dh, color="#378ADD", lw=2,
                label=f"DeepHit (IBS={ibs_dh:.4f})")
        ax.axhline(0.25, color="grey", ls="--", label="Reference (0.25)")
        ax.fill_between(times_dh, brier_dh, alpha=0.12, color="#378ADD")
        ax.set_xlabel("Time (months)")
        ax.set_ylabel("Brier score")
        ax.set_title("DeepHit — Brier score over time", fontsize=13)
        ax.legend()
        plt.tight_layout()
        fig.savefig(output_dir / "18_deephit_brier_curve.png", dpi=150)
        plt.close()
        print("  Saved: 18_deephit_brier_curve.png")

    # ── Combined Brier curve comparison ──────────────────────────────────
    if xgb_results.get("ibs") and dh_results.get("ibs"):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(times_x,  brier_x,  color="#D85A30", lw=2,
                label=f"XGBoost AFT (IBS={xgb_results['ibs']:.4f})")
        ax.plot(times_dh, brier_dh, color="#378ADD", lw=2,
                label=f"DeepHit (IBS={dh_results['ibs']:.4f})")
        ax.axhline(0.25, color="grey", ls="--", label="Reference (0.25)", alpha=0.7)
        ax.set_xlabel("Time (months)")
        ax.set_ylabel("Brier score")
        ax.set_title("Brier score comparison — XGBoost AFT vs DeepHit", fontsize=13)
        ax.legend()
        plt.tight_layout()
        fig.savefig(output_dir / "20_brier_comparison.png", dpi=150)
        plt.close()
        print("  Saved: 20_brier_comparison.png")

    # ── SHAP on XGBoost ──────────────────────────────────────────────────
    if xgb_results and "model" in xgb_results and "X_test" in xgb_results:
        X_test_df = xgb_results["X_test"]
        if isinstance(X_test_df, np.ndarray):
            cols = xgb_results.get("feat_cols", feat_cols)
            X_test_df = pd.DataFrame(X_test_df, columns=cols[:X_test_df.shape[1]])
        elif not isinstance(X_test_df, pd.DataFrame):
            X_test_df = pd.DataFrame(X_test_df)
        print("\n  Running SHAP analysis on XGBoost AFT...")
        run_shap(xgb_results["model"], X_test_df, feat_cols, output_dir)

    # ── Final comparison table ────────────────────────────────────────────
    build_results_table(cox_results, xgb_results, dh_results, output_dir)

    print("\n  All evaluation plots saved.")
    return {"cox": cox_results, "xgb": xgb_results, "dh": dh_results}


# ---------------------------------------------------------------------------
# Entry point (standalone smoke test)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== evaluate.py smoke test ===")
    np.random.seed(42)
    n = 500
    T = np.random.exponential(12, n)
    E = np.random.binomial(1, 0.3, n).astype(float)
    risk = np.random.randn(n)

    ci = compute_c_index(T, risk, E)
    print(f"  C-index (random, expected ~0.5): {ci:.4f}")

    time_grid = np.linspace(1, 36, 36)
    sf = np.exp(-np.outer(np.abs(risk), time_grid / 12))
    times, brier = compute_brier_score(T, E, sf, time_grid)
    ibs = compute_ibs(times, brier)
    print(f"  IBS: {ibs:.4f}")
    print("  Smoke test passed.")