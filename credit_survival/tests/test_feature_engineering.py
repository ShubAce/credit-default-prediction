"""
tests/test_feature_engineering.py
Unit tests for feature_engineering.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    add_credit_utilisation,
    add_payment_behaviour,
    add_loan_structure,
    add_external_score_features,
    add_temporal_features,
    run_feature_engineering,
)


@pytest.fixture
def base_df():
    np.random.seed(0)
    n = 100
    return pd.DataFrame({
        "SK_ID_CURR":         range(n),
        "TARGET":             np.random.binomial(1, 0.1, n),
        "AMT_CREDIT":         np.random.uniform(100_000, 600_000, n),
        "AMT_ANNUITY":        np.random.uniform(5_000, 30_000, n),
        "AMT_INCOME_TOTAL":   np.random.uniform(60_000, 300_000, n),
        "AMT_GOODS_PRICE":    np.random.uniform(80_000, 500_000, n),
        "EXT_SOURCE_1":       np.random.uniform(0.1, 0.9, n),
        "EXT_SOURCE_2":       np.random.uniform(0.1, 0.9, n),
        "EXT_SOURCE_3":       np.random.uniform(0.1, 0.9, n),
        "DAYS_BIRTH":         np.random.randint(-20000, -8000, n).astype(float),
        "DAYS_EMPLOYED":      np.random.randint(-4000, -100, n).astype(float),
        "DAYS_REGISTRATION":  np.random.randint(-5000, -10, n).astype(float),
        "DAYS_ID_PUBLISH":    np.random.randint(-3000, -10, n).astype(float),
        "inst_late_days_mean": np.random.uniform(0, 10, n),
        "inst_underpaid_frac": np.random.uniform(0, 0.3, n),
        "inst_count":          np.random.randint(10, 100, n).astype(float),
        "bureau_count":        np.random.randint(0, 10, n).astype(float),
        "bureau_active_frac":  np.random.uniform(0, 1, n),
        "prev_refused_frac":   np.random.uniform(0, 0.4, n),
        "inst_num_prev_loans": np.random.randint(1, 20, n).astype(float),
    })


class TestCreditUtilisation:
    def test_annuity_income_ratio_created(self, base_df):
        df = add_credit_utilisation(base_df.copy())
        assert "annuity_income_ratio" in df.columns

    def test_ratios_positive(self, base_df):
        df = add_credit_utilisation(base_df.copy())
        assert (df["annuity_income_ratio"].dropna() > 0).all()

    def test_over_borrowed_flag_binary(self, base_df):
        df = add_credit_utilisation(base_df.copy())
        assert set(df["over_borrowed_flag"].unique()).issubset({0, 1})


class TestPaymentBehaviour:
    def test_chronic_late_flag_binary(self, base_df):
        df = add_payment_behaviour(base_df.copy())
        assert set(df["chronic_late_flag"].unique()).issubset({0, 1})

    def test_high_underpayment_flag_binary(self, base_df):
        df = add_payment_behaviour(base_df.copy())
        assert set(df["high_underpayment_flag"].unique()).issubset({0, 1})


class TestLoanStructure:
    def test_age_years_positive(self, base_df):
        df = add_loan_structure(base_df.copy())
        assert (df["age_years"] > 0).all()

    def test_loan_term_clipped(self, base_df):
        df = add_loan_structure(base_df.copy())
        assert (df["loan_term_months"] >= 1).all()
        assert (df["loan_term_months"] <= 360).all()

    def test_unemployed_flag_for_sentinel(self, base_df):
        df = base_df.copy()
        df.loc[0, "DAYS_EMPLOYED"] = 365243   # sentinel for unemployed
        df = add_loan_structure(df)
        assert df.loc[0, "unemployed_flag"] == 1
        assert df.loc[0, "employed_years"] == 0

    def test_employment_ratio_in_range(self, base_df):
        df = add_loan_structure(base_df.copy())
        if "employment_ratio" in df.columns:
            assert (df["employment_ratio"].dropna().between(0, 1)).all()


class TestExternalScores:
    def test_ext_score_mean_in_range(self, base_df):
        df = add_external_score_features(base_df.copy())
        assert (df["ext_score_mean"].between(0, 1)).all()

    def test_ext_score_range_non_negative(self, base_df):
        df = add_external_score_features(base_df.copy())
        assert (df["ext_score_range"] >= 0).all()

    def test_product_in_range(self, base_df):
        df = add_external_score_features(base_df.copy())
        assert (df["ext_score_product"].between(0, 1)).all()


class TestTemporalFeatures:
    def test_bureau_count_log_non_negative(self, base_df):
        df = add_temporal_features(base_df.copy())
        assert (df["bureau_count_log"] >= 0).all()

    def test_prev_loan_count_log_non_negative(self, base_df):
        df = add_temporal_features(base_df.copy())
        assert (df["prev_loan_count_log"] >= 0).all()

    def test_was_ever_refused_binary(self, base_df):
        df = add_temporal_features(base_df.copy())
        assert set(df["was_ever_refused"].unique()).issubset({0, 1})


class TestRunFeatureEngineering:
    def test_returns_more_columns(self, base_df):
        n_before = len(base_df.columns)
        df, new_cols = run_feature_engineering(base_df.copy())
        assert len(df.columns) > n_before
        assert len(new_cols) > 0

    def test_no_nan_introduced(self, base_df):
        df, new_cols = run_feature_engineering(base_df.copy())
        assert df[new_cols].isnull().sum().sum() == 0

    def test_original_rows_preserved(self, base_df):
        df, _ = run_feature_engineering(base_df.copy())
        assert len(df) == len(base_df)