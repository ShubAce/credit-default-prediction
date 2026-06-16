"""
preprocessing.py — Phase 1 & 2
Data loading, merging, cleaning, and survival target construction.
Home Credit Default Risk dataset.
"""

import logging
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Any

from config import CFG

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------------

DATA_DIR = CFG.data.raw_dir


def load_raw_tables(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    """
    Load the four core CSVs. Returns a dict keyed by table name.
    Prints shape and memory usage for each.
    """
    files = {
        "application":   "application_train.csv",
        "bureau":        "bureau.csv",
        "bureau_bal":    "bureau_balance.csv",
        "prev_app":      "previous_application.csv",
        "installments":  "installments_payments.csv",
        "pos_cash":      "POS_CASH_balance.csv",
        "credit_card":   "credit_card_balance.csv",
    }
    tables = {}
    for key, fname in files.items():
        path = data_dir / fname
        if not path.exists():
            print(f"  [SKIP] {fname} not found — skipping.")
            continue
        df = pd.read_csv(path)
        mem = df.memory_usage(deep=True).sum() / 1e6
        print(f"  Loaded {key:15s} | rows={len(df):>8,} | cols={df.shape[1]:>4} | {mem:.1f} MB")
        tables[key] = df
    return tables


def reduce_memory(df: pd.DataFrame) -> pd.DataFrame:
    """
    Downcast numerics to reduce RAM. Safe for all downstream operations.
    """
    for col in df.columns:
        col_type = df[col].dtype
        if col_type == object:
            continue
        c_min, c_max = df[col].min(), df[col].max()
        if str(col_type)[:3] == "int":
            for dtype in [np.int8, np.int16, np.int32]:
                if c_min > np.iinfo(dtype).min and c_max < np.iinfo(dtype).max:
                    df[col] = df[col].astype(dtype)
                    break
        elif str(col_type)[:5] == "float":
            for dtype in [np.float32]:
                if c_min > np.finfo(dtype).min and c_max < np.finfo(dtype).max:
                    df[col] = df[col].astype(dtype)
                    break
    return df


# ---------------------------------------------------------------------------
# 2. Aggregation helpers for side tables
# ---------------------------------------------------------------------------

def aggregate_bureau(bureau: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate bureau.csv to one row per SK_ID_CURR.
    Returns features useful for survival modelling (credit history depth,
    past defaults, average credit duration, etc.)
    """
    # Numeric aggregations
    num_cols = bureau.select_dtypes(include="number").columns.tolist()
    num_cols = [c for c in num_cols if c != "SK_ID_CURR"]

    agg_dict: dict[str, Any] = {c: ["mean", "max", "min", "std"] for c in num_cols}
    # Count of past bureau records (credit history length)
    bureau_agg = bureau.groupby("SK_ID_CURR").agg(agg_dict)
    bureau_agg.columns = ["_".join(c).strip() for c in bureau_agg.columns]
    bureau_agg["bureau_count"] = bureau.groupby("SK_ID_CURR").size()

    # Categorical: fraction of active / closed credits
    if "CREDIT_ACTIVE" in bureau.columns:
        active = (bureau.groupby("SK_ID_CURR")["CREDIT_ACTIVE"]
                  .apply(lambda x: (x == "Active").mean())
                  .rename("bureau_active_frac"))
        bureau_agg = bureau_agg.join(active)

    # Past defaults: any credit with STATUS == "2","3","4","5" in bureau_balance
    if "CREDIT_DAY_OVERDUE" in bureau.columns:
        bureau_agg["bureau_overdue_mean"] = (
            bureau.groupby("SK_ID_CURR")["CREDIT_DAY_OVERDUE"].mean()
        )

    bureau_agg = bureau_agg.reset_index()
    print(f"  bureau_agg: {bureau_agg.shape}")
    return bureau_agg


def aggregate_installments(inst: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate installments_payments.csv to one row per SK_ID_CURR.
    Key engineered features: payment lateness, underpayment ratio.
    """
    inst = inst.copy()

    # Days late = actual payment day minus scheduled instalment day
    # Both are negative (days before application); later date = closer to 0
    inst["days_late"] = inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]
    inst["days_late"] = inst["days_late"].clip(lower=0)   # only count late payments

    # Underpayment: paid less than owed
    inst["amt_underpaid"] = (inst["AMT_INSTALMENT"] - inst["AMT_PAYMENT"]).clip(lower=0)
    inst["underpaid_flag"] = (inst["amt_underpaid"] > 0).astype(int)

    agg = inst.groupby("SK_ID_CURR").agg(
        inst_count=("AMT_INSTALMENT", "count"),
        inst_late_days_mean=("days_late", "mean"),
        inst_late_days_max=("days_late", "max"),
        inst_underpaid_frac=("underpaid_flag", "mean"),
        inst_amt_underpaid_mean=("amt_underpaid", "mean"),
        inst_num_prev_loans=("SK_ID_PREV", "nunique"),
    ).reset_index()

    print(f"  installments_agg: {agg.shape}")
    return agg


def aggregate_prev_app(prev: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate previous_application.csv to one row per SK_ID_CURR.
    """
    num_cols = prev.select_dtypes(include="number").columns.tolist()
    num_cols = [c for c in num_cols if c not in ["SK_ID_CURR", "SK_ID_PREV"]]

    agg = prev.groupby("SK_ID_CURR")[num_cols].agg(["mean", "max"]).reset_index()
    agg.columns = ["SK_ID_CURR"] + [f"prev_{a}_{b}" for a, b in agg.columns[1:]]

    if "NAME_CONTRACT_STATUS" in prev.columns:
        refused = (prev.groupby("SK_ID_CURR")["NAME_CONTRACT_STATUS"]
                   .apply(lambda x: (x == "Refused").mean())
                   .rename("prev_refused_frac")
                   .reset_index())
        agg = agg.merge(refused, on="SK_ID_CURR", how="left")

    print(f"  prev_app_agg: {agg.shape}")
    return agg


# ---------------------------------------------------------------------------
# 3. Master merge
# ---------------------------------------------------------------------------

def build_master_df(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Merge all aggregated side tables onto application_train.
    Returns the master feature DataFrame (one row per loan application).
    """
    df = tables["application"].copy()
    print(f"  Base application: {df.shape}")

    if "bureau" in tables:
        bureau_agg = aggregate_bureau(tables["bureau"])
        df = df.merge(bureau_agg, on="SK_ID_CURR", how="left")
        print(f"  After bureau merge: {df.shape}")

    if "installments" in tables:
        inst_agg = aggregate_installments(tables["installments"])
        df = df.merge(inst_agg, on="SK_ID_CURR", how="left")
        print(f"  After installments merge: {df.shape}")

    if "prev_app" in tables:
        prev_agg = aggregate_prev_app(tables["prev_app"])
        df = df.merge(prev_agg, on="SK_ID_CURR", how="left")
        print(f"  After prev_app merge: {df.shape}")

    df = reduce_memory(df)
    print(f"  Master df final: {df.shape} | "
          f"{df.memory_usage(deep=True).sum()/1e6:.1f} MB")
    return df


# ---------------------------------------------------------------------------
# 4. Survival target construction  (Phase 2)
# ---------------------------------------------------------------------------

def build_survival_targets(
    df: pd.DataFrame,
    bureau: pd.DataFrame | None = None,
    installments: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Construct T (duration in months) and E (event indicator) for survival analysis.

    Strategy:
    - Primary source: DAYS_CREDIT + DAYS_CREDIT_ENDDATE from bureau (per-loan level)
      Aggregated to the application level by taking the longest bureau credit as proxy.
    - Fallback: use AMT_CREDIT / AMT_ANNUITY from application to estimate loan term.
    - E = 1 if TARGET == 1 (defaulted), 0 otherwise (repaid or censored).

    Censoring note:
        Loans with TARGET=0 are censored — we know they survived until the
        observation window closed, but we don't know if they later defaulted.
        This is right-censoring, the most common type in credit data.

    Edge cases handled:
        - Negative T (data error): set to NaN, then drop.
        - T == 0: set to 0.5 months (survival models require T > 0).
        - Missing DAYS_CREDIT_ENDDATE: impute from AMT_CREDIT / AMT_ANNUITY.
    """
    df = df.copy()

    # --- Primary: derive T from bureau credit dates ---
    if bureau is not None and "DAYS_CREDIT" in bureau.columns and "DAYS_CREDIT_ENDDATE" in bureau.columns:
        bur = bureau.copy()

        # Duration in days for each bureau entry
        bur["credit_duration_days"] = bur["DAYS_CREDIT_ENDDATE"] - bur["DAYS_CREDIT"]

        # Take the median duration per applicant (robust to outliers)
        bur_dur = (bur.groupby("SK_ID_CURR")["credit_duration_days"]
                   .median()
                   .rename("T_days_bureau")
                   .reset_index())
        df = df.merge(bur_dur, on="SK_ID_CURR", how="left")
        df["T_months"] = df["T_days_bureau"] / 30.4375
    else:
        df["T_months"] = np.nan

    # --- Fallback: estimate term from loan amount and annuity ---
    # Monthly instalment count = AMT_CREDIT / AMT_ANNUITY
    if "AMT_CREDIT" in df.columns and "AMT_ANNUITY" in df.columns:
        df["T_months_fallback"] = df["AMT_CREDIT"] / df["AMT_ANNUITY"].replace(0, np.nan)
        # Fill missing T_months from fallback
        mask = pd.isna(df["T_months"])
        df.loc[mask, "T_months"] = df.loc[mask, "T_months_fallback"]

    # --- Installments cross-validation ---
    if installments is not None and "DAYS_INSTALMENT" in installments.columns:
        inst_dur = (installments.groupby("SK_ID_CURR")["DAYS_INSTALMENT"]
                    .apply(lambda x: (x.max() - x.min()) / 30.4375)
                    .rename("T_months_inst")
                    .reset_index())
        df = df.merge(inst_dur, on="SK_ID_CURR", how="left")

        # Where bureau T is missing, use installments T
        mask = pd.isna(df["T_months"])
        df.loc[mask, "T_months"] = df.loc[mask, "T_months_inst"]

    # --- Edge case cleanup ---
    df["T_months"] = df["T_months"].clip(lower=0)     # no negative durations
    df["T_months"] = df["T_months"].replace(0, 0.5)   # survival models need T > 0

    # Drop rows where T is still missing (can't model these)
    before = len(df)
    df = df.dropna(subset=["T_months"])
    after = len(df)
    if before - after > 0:
        print(f"  Dropped {before - after} rows with missing T_months "
              f"({100*(before-after)/before:.1f}%)")

    # --- Event indicator ---
    df["E"] = df["TARGET"].astype(int)   # 1 = defaulted, 0 = censored

    # Sanity checks
    print(f"\n  Survival target summary:")
    print(f"    T_months  — mean: {df['T_months'].mean():.1f}  "
          f"median: {df['T_months'].median():.1f}  "
          f"max: {df['T_months'].max():.1f}")
    print(f"    Events (E=1): {df['E'].sum():,}  "
          f"({100*df['E'].mean():.1f}%)")
    print(f"    Censored (E=0): {(df['E']==0).sum():,}  "
          f"({100*(df['E']==0).mean():.1f}%)")

    return df


# ---------------------------------------------------------------------------
# 5. Basic cleaning for modelling
# ---------------------------------------------------------------------------

def clean_for_modelling(df: pd.DataFrame, max_missing_frac: float = 0.5) -> tuple[pd.DataFrame, list[str]]:
    """
    - Drop columns with > max_missing_frac missing values.
    - One-hot encode low-cardinality categoricals (≤ 10 unique values).
    - Label-encode high-cardinality categoricals.
    - Fill remaining numeric NaNs with column median.
    Returns cleaned DataFrame + list of feature columns.
    """
    df = df.copy()

    # Drop high-missing columns
    miss_frac = df.isnull().mean()
    drop_cols = miss_frac[miss_frac > max_missing_frac].index.tolist()
    df = df.drop(columns=drop_cols)
    print(f"  Dropped {len(drop_cols)} columns with >{max_missing_frac*100:.0f}% missing")

    cat_types: list[Any] = ["object", "category"]
    cat_cols = df.select_dtypes(include=cat_types).columns.tolist()
    low_card = [c for c in cat_cols if df[c].nunique() <= 10]
    high_card = [c for c in cat_cols if df[c].nunique() > 10]

    # One-hot encode low cardinality
    if low_card:
        df = pd.get_dummies(df, columns=low_card, drop_first=True)

    # Label encode high cardinality
    for col in high_card:
        df[col] = pd.Categorical(df[col]).codes

    # Fill numeric NaNs with median
    num_cols = df.select_dtypes(include="number").columns
    for col in num_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    # Feature columns = everything except identifiers and targets
    exclude = {"SK_ID_CURR", "TARGET", "T_months", "E",
               "T_days_bureau", "T_months_fallback", "T_months_inst"}
    feat_cols = [c for c in df.columns if c not in exclude
                 and df[c].dtype != object]

    print(f"  Final shape: {df.shape} | Features: {len(feat_cols)}")
    return df, feat_cols


# ---------------------------------------------------------------------------
# 6. EDA plots  (Phase 1)
# ---------------------------------------------------------------------------

def plot_eda(df: pd.DataFrame, output_dir: Path | None = None) -> None:
    """
    Generate and save core EDA plots:
    1. Default rate (class imbalance)
    2. Missing value heatmap (top 30 columns)
    3. Distribution of top numeric features by TARGET
    4. Correlation heatmap of top 20 numeric features
    """
    if output_dir is None:
        output_dir = CFG.output.outputs_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Class imbalance
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df["TARGET"].value_counts()
    counts_list = counts.tolist()
    ax.bar(["No default (0)", "Default (1)"], counts_list,
           color=["#5DCAA5", "#D85A30"])
    ax.set_title("Default rate (class imbalance)", fontsize=13)
    ax.set_ylabel("Count")
    for i, v in enumerate(counts_list):
        ax.text(i, v + 500, f"{v:,}\n({100*v/len(df):.1f}%)",
                ha="center", fontsize=10)
    plt.tight_layout()
    fig.savefig(output_dir / "01_class_imbalance.png", dpi=150)
    plt.close()
    print("  Saved: 01_class_imbalance.png")

    # 2. Missing value heatmap
    miss = df.isnull().mean().sort_values(ascending=False).head(30)
    if miss.max() > 0:
        fig, ax = plt.subplots(figsize=(10, 5))
        miss.plot.bar(ax=ax, color="#378ADD")
        ax.set_title("Missing value fraction — top 30 columns", fontsize=13)
        ax.set_ylabel("Fraction missing")
        ax.axhline(0.5, color="red", linestyle="--", label="50% threshold")
        ax.legend()
        plt.xticks(rotation=45, ha="right", fontsize=8)
        plt.tight_layout()
        fig.savefig(output_dir / "02_missing_values.png", dpi=150)
        plt.close()
        print("  Saved: 02_missing_values.png")

    # 3. Key numeric distributions split by TARGET
    key_cols = [c for c in [
        "AMT_CREDIT", "AMT_INCOME_TOTAL", "AMT_ANNUITY",
        "DAYS_BIRTH", "DAYS_EMPLOYED", "EXT_SOURCE_1",
        "EXT_SOURCE_2", "EXT_SOURCE_3",
    ] if c in df.columns][:6]

    if key_cols:
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        axes = axes.flatten()
        for i, col in enumerate(key_cols):
            for tgt, color, label in [(0, "#5DCAA5", "No default"), (1, "#D85A30", "Default")]:
                vals = df.loc[df["TARGET"] == tgt, col].dropna()
                axes[i].hist(np.asarray(vals), bins=50, alpha=0.6, color=color,
                             label=label, density=True)
            axes[i].set_title(col, fontsize=10)
            axes[i].legend(fontsize=8)
        for j in range(len(key_cols), len(axes)):
            axes[j].set_visible(False)
        fig.suptitle("Feature distributions by default status", fontsize=13)
        plt.tight_layout()
        fig.savefig(output_dir / "03_feature_distributions.png", dpi=150)
        plt.close()
        print("  Saved: 03_feature_distributions.png")

    # 4. Correlation heatmap
    num_df = df.select_dtypes(include="number")
    # Pick top 20 most correlated with TARGET
    if "TARGET" in num_df.columns:
        top_feats = (num_df.corr()["TARGET"].abs()
                     .sort_values(ascending=False)
                     .head(21).index.tolist())
        corr = num_df[top_feats].corr()
        fig, ax = plt.subplots(figsize=(12, 10))
        ax: Any = ax
        mask: Any = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
                    center=0, linewidths=0.5, ax=ax, annot_kws={"size": 7})
        ax.set_title("Correlation matrix — top 20 features vs TARGET", fontsize=13)
        plt.tight_layout()
        fig.savefig(output_dir / "04_correlation_heatmap.png", dpi=150)
        plt.close()
        print("  Saved: 04_correlation_heatmap.png")


def plot_survival_targets(df: pd.DataFrame, output_dir: Path | None = None) -> None:
    """
    Plot T distribution and Kaplan-Meier curve. (Phase 2 sanity check)
    """
    from lifelines import KaplanMeierFitter

    if output_dir is None:
        output_dir = CFG.output.outputs_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # T distribution
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(np.asarray(df["T_months"]), bins=60, color="#378ADD", edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Duration (months)")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of T — loan duration", fontsize=13)
    plt.tight_layout()
    fig.savefig(output_dir / "05_T_distribution.png", dpi=150)
    plt.close()
    print("  Saved: 05_T_distribution.png")

    # Kaplan-Meier
    fig, ax = plt.subplots(figsize=(9, 5))
    kmf = KaplanMeierFitter()
    kmf.fit(df["T_months"], event_observed=df["E"], label="All borrowers")
    kmf.plot_survival_function(ax=ax, ci_show=True, color="#1D9E75")
    ax.set_xlabel("Time (months)")
    ax.set_ylabel("Survival probability")
    ax.set_title("Kaplan-Meier survival curve — overall", fontsize=13)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    fig.savefig(output_dir / "06_kaplan_meier.png", dpi=150)
    plt.close()
    print("  Saved: 06_kaplan_meier.png")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Phase 1: Loading data ===")
    tables = load_raw_tables()

    print("\n=== Merging into master DataFrame ===")
    master = build_master_df(tables)

    print("\n=== Phase 2: Constructing survival targets ===")
    master = build_survival_targets(
        master,
        bureau=tables.get("bureau"),
        installments=tables.get("installments"),
    )

    print("\n=== Cleaning for modelling ===")
    master, feat_cols = clean_for_modelling(master)

    print("\n=== EDA plots ===")
    out = Path(__file__).resolve().parents[1] / "outputs"
    plot_eda(master, output_dir=out)
    plot_survival_targets(master, output_dir=out)

    # Save processed data
    save_path = Path(__file__).resolve().parents[1] / "data" / "master_processed.parquet"
    master.to_parquet(save_path, index=False)
    print(f"\n  Saved processed data → {save_path}")