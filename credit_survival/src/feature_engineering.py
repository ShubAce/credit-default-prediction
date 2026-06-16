"""
feature_engineering.py
Domain-specific feature engineering for credit survival analysis.
Called between preprocessing.py (raw merge) and model training.

Produces features that relate to *time-to-default*, not just default/no-default.
Grouped into:
  1. Credit utilisation features
  2. Payment behaviour features
  3. Loan structure features
  4. External score interactions
  5. Temporal / trend features
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Any

from config import CFG

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Credit utilisation features
# ---------------------------------------------------------------------------

def add_credit_utilisation(df: pd.DataFrame) -> pd.DataFrame:
    """
    How much of the approved credit is actually being used.
    High utilisation = stress signal that often precedes default.
    """
    df = df.copy()

    # Annuity-to-income ratio (debt burden)
    if "AMT_ANNUITY" in df.columns and "AMT_INCOME_TOTAL" in df.columns:
        df["annuity_income_ratio"] = (
            df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"].replace(0, np.nan)
        )

    # Credit-to-income ratio
    if "AMT_CREDIT" in df.columns and "AMT_INCOME_TOTAL" in df.columns:
        df["credit_income_ratio"] = (
            df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"].replace(0, np.nan)
        )

    # Loan-to-goods ratio (how much of the goods price is financed)
    if "AMT_CREDIT" in df.columns and "AMT_GOODS_PRICE" in df.columns:
        df["loan_to_goods_ratio"] = (
            df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"].replace(0, np.nan)
        )

    # Over-borrowing flag: credit > 2x goods price
    if "loan_to_goods_ratio" in df.columns:
        df["over_borrowed_flag"] = (df["loan_to_goods_ratio"] > 2.0).astype(int)

    # Bureau credit utilisation (from aggregated bureau features)
    amt_credit_sum_col = next(
        (c for c in df.columns if "AMT_CREDIT_SUM_mean" in c), None
    )
    amt_credit_limit_col = next(
        (c for c in df.columns if "AMT_CREDIT_SUM_LIMIT_mean" in c), None
    )
    if amt_credit_sum_col and amt_credit_limit_col:
        df["bureau_util_ratio"] = (
            df[amt_credit_sum_col]
            / df[amt_credit_limit_col].replace(0, np.nan)
        ).clip(0, 5)

    return df


# ---------------------------------------------------------------------------
# 2. Payment behaviour features
# ---------------------------------------------------------------------------

def add_payment_behaviour(df: pd.DataFrame) -> pd.DataFrame:
    """
    Features derived from installments aggregation.
    Late payments and underpayments are strong early-warning signals.
    """
    df = df.copy()

    # Ratio of late payments to total payments
    if "inst_late_days_mean" in df.columns and "inst_count" in df.columns:
        df["late_payment_severity"] = (
            df["inst_late_days_mean"] * df["inst_underpaid_frac"]
            if "inst_underpaid_frac" in df.columns
            else df["inst_late_days_mean"]
        )

    # Chronic late payer: mean late days > 5
    if "inst_late_days_mean" in df.columns:
        df["chronic_late_flag"] = (df["inst_late_days_mean"] > 5).astype(int)

    # High underpayment: more than 20% of instalments underpaid
    if "inst_underpaid_frac" in df.columns:
        df["high_underpayment_flag"] = (df["inst_underpaid_frac"] > 0.2).astype(int)

    # Bureau overdue ratio
    overdue_col = next((c for c in df.columns if "CREDIT_DAY_OVERDUE_mean" in c), None)
    if overdue_col:
        df["bureau_overdue_flag"] = (df[overdue_col] > 0).astype(int)

    return df


# ---------------------------------------------------------------------------
# 3. Loan structure features
# ---------------------------------------------------------------------------

def add_loan_structure(df: pd.DataFrame) -> pd.DataFrame:
    """
    Structural characteristics of the loan that affect time-to-default.
    Longer loans and cash loans have different hazard profiles.
    """
    df = df.copy()

    # Estimated loan term in months
    if "AMT_CREDIT" in df.columns and "AMT_ANNUITY" in df.columns:
        df["loan_term_months"] = (
            df["AMT_CREDIT"] / df["AMT_ANNUITY"].replace(0, np.nan)
        ).clip(1, 360)

    # Age in years (DAYS_BIRTH is negative)
    if "DAYS_BIRTH" in df.columns:
        df["age_years"] = (-df["DAYS_BIRTH"] / 365.25).round(1)
        df["age_bucket"] = pd.cut(
            df["age_years"],
            bins=[0, 25, 35, 45, 55, 100],
            labels=["<25", "25-35", "35-45", "45-55", "55+"],
        ).cat.codes   # ordinal encoding

    # Employment length in years
    if "DAYS_EMPLOYED" in df.columns:
        # DAYS_EMPLOYED = 365243 means unemployed/retired
        employed_years_arr: Any = np.where(
            np.asarray(df["DAYS_EMPLOYED"] == 365243),
            0,
            np.asarray((-df["DAYS_EMPLOYED"] / 365.25).clip(0, 50)),
        )
        df["employed_years"] = employed_years_arr
        df["unemployed_flag"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)

    # Job stability: employed years / age years
    if "employed_years" in df.columns and "age_years" in df.columns:
        df["employment_ratio"] = (
            df["employed_years"] / df["age_years"].replace(0, np.nan)
        ).clip(0, 1)

    # Days since last registration change (instability signal)
    if "DAYS_REGISTRATION" in df.columns:
        df["registration_years"] = (-df["DAYS_REGISTRATION"] / 365.25).clip(0, 50)

    # Days since ID change (financial instability signal)
    if "DAYS_ID_PUBLISH" in df.columns:
        df["id_change_years"] = (-df["DAYS_ID_PUBLISH"] / 365.25).clip(0, 50)

    return df


# ---------------------------------------------------------------------------
# 4. External score interactions
# ---------------------------------------------------------------------------

def add_external_score_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    EXT_SOURCE_1/2/3 are anonymised external credit scores.
    They are the strongest individual predictors — create interactions.
    """
    df = df.copy()

    ext_cols = [c for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
                if c in df.columns]

    if len(ext_cols) >= 2:
        df["ext_score_mean"] = df[ext_cols].mean(axis=1)
        df["ext_score_min"]  = df[ext_cols].min(axis=1)
        df["ext_score_max"]  = df[ext_cols].max(axis=1)
        df["ext_score_range"] = df["ext_score_max"] - df["ext_score_min"]

    if len(ext_cols) == 3:
        df["ext_score_product"] = (
            df["EXT_SOURCE_1"] * df["EXT_SOURCE_2"] * df["EXT_SOURCE_3"]
        )

    # Interaction with annuity burden
    if "ext_score_mean" in df.columns and "annuity_income_ratio" in df.columns:
        df["risk_x_burden"] = (
            (1 - df["ext_score_mean"]) * df["annuity_income_ratio"]
        )

    return df


# ---------------------------------------------------------------------------
# 5. Temporal / trend features
# ---------------------------------------------------------------------------

def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Trend features from bureau history — are things getting better or worse?
    """
    df = df.copy()

    # Number of previous bureau records (credit history depth)
    if "bureau_count" in df.columns:
        df["has_bureau_history"] = (df["bureau_count"] > 0).astype(int)
        df["bureau_count_log"] = np.log1p(df["bureau_count"])

    # Active fraction vs total (many active = higher current obligations)
    if "bureau_active_frac" in df.columns:
        df["bureau_all_closed"] = (df["bureau_active_frac"] == 0).astype(int)
        df["bureau_all_active"] = (df["bureau_active_frac"] == 1).astype(int)

    # Number of previous loan applications
    if "inst_num_prev_loans" in df.columns:
        df["prev_loan_count_log"] = np.log1p(df["inst_num_prev_loans"])

    # Previous application refusal rate
    if "prev_refused_frac" in df.columns:
        df["was_ever_refused"] = (df["prev_refused_frac"] > 0).astype(int)

    return df


# ---------------------------------------------------------------------------
# 6. Main pipeline
# ---------------------------------------------------------------------------

def run_feature_engineering(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Apply all feature engineering steps in order.
    Returns the enriched DataFrame and the list of newly added columns.
    """
    original_cols = set(df.columns)

    df = add_credit_utilisation(df)
    df = add_payment_behaviour(df)
    df = add_loan_structure(df)
    df = add_external_score_features(df)
    df = add_temporal_features(df)

    new_cols = [c for c in df.columns if c not in original_cols]

    # Fill any NaNs introduced by divisions
    for col in new_cols:
        if df[col].dtype in [np.float64, np.float32, float]:
            df[col] = df[col].fillna(df[col].median())

    print(f"  Feature engineering: +{len(new_cols)} new features")
    print(f"  New features: {new_cols}")

    return df, new_cols


# ---------------------------------------------------------------------------
# Diagnostics: show feature importance signals
# ---------------------------------------------------------------------------

def print_feature_correlations(df: pd.DataFrame, new_cols: list[str]) -> None:
    """
    Print correlation of each new engineered feature with TARGET.
    Helps quickly judge which features are actually useful.
    """
    if "TARGET" not in df.columns:
        return
    corrs = (df[new_cols + ["TARGET"]]
             .corr()["TARGET"]
             .drop("TARGET")
             .abs()
             .sort_values(ascending=False))
    print("\n  Engineered feature correlations with TARGET:")
    print(corrs.to_string())


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    processed = root / "data" / "master_processed.parquet"

    if not processed.exists():
        print("Run preprocessing.py first.")
        exit(1)

    df = pd.read_parquet(processed)
    print(f"  Loaded: {df.shape}")

    df, new_cols = run_feature_engineering(df)
    print_feature_correlations(df, new_cols)

    # Save enriched version
    out_path = root / "data" / "master_featured.parquet"
    df.to_parquet(out_path, index=False)
    print(f"\n  Saved enriched data → {out_path}")