"""
tests/test_preprocessing.py
Unit tests for preprocessing.py — survival target construction and data cleaning.
Run: pytest tests/ -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from preprocessing import (
    reduce_memory,
    aggregate_bureau,
    aggregate_installments,
    build_survival_targets,
    clean_for_modelling,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def dummy_application():
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        "SK_ID_CURR":       range(1, n + 1),
        "TARGET":           np.random.binomial(1, 0.1, n),
        "AMT_CREDIT":       np.random.uniform(100_000, 900_000, n),
        "AMT_ANNUITY":      np.random.uniform(5_000, 40_000, n),
        "AMT_INCOME_TOTAL": np.random.uniform(50_000, 400_000, n),
        "AMT_GOODS_PRICE":  np.random.uniform(80_000, 800_000, n),
        "EXT_SOURCE_1":     np.random.uniform(0, 1, n),
        "EXT_SOURCE_2":     np.random.uniform(0, 1, n),
        "EXT_SOURCE_3":     np.random.uniform(0, 1, n),
        "DAYS_BIRTH":       np.random.randint(-25000, -7000, n).astype(float),
        "DAYS_EMPLOYED":    np.random.randint(-5000, -100, n).astype(float),
    })


@pytest.fixture
def dummy_bureau():
    np.random.seed(42)
    n = 600
    return pd.DataFrame({
        "SK_ID_CURR":          np.repeat(range(1, 201), 3),
        "DAYS_CREDIT":         np.random.randint(-3000, -100, n).astype(float),
        "DAYS_CREDIT_ENDDATE": np.random.randint(-100, 1000, n).astype(float),
        "CREDIT_DAY_OVERDUE":  np.random.randint(0, 30, n).astype(float),
        "AMT_CREDIT_SUM":      np.random.uniform(10_000, 500_000, n),
        "CREDIT_ACTIVE":       np.random.choice(["Active", "Closed"], n),
    })


@pytest.fixture
def dummy_installments():
    np.random.seed(42)
    n = 1000
    sk_ids = np.random.choice(range(1, 201), n)
    days_inst = np.random.randint(-2000, -10, n).astype(float)
    return pd.DataFrame({
        "SK_ID_CURR":         sk_ids,
        "SK_ID_PREV":         np.random.randint(1, 50, n),
        "DAYS_INSTALMENT":    days_inst,
        "DAYS_ENTRY_PAYMENT": days_inst + np.random.randint(-5, 20, n),
        "AMT_INSTALMENT":     np.random.uniform(1000, 20_000, n),
        "AMT_PAYMENT":        np.random.uniform(900, 21_000, n),
    })


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestReduceMemory:
    def test_reduces_size(self, dummy_application):
        before = dummy_application.memory_usage(deep=True).sum()
        reduced = reduce_memory(dummy_application.copy())
        after = reduced.memory_usage(deep=True).sum()
        assert after <= before

    def test_values_preserved(self, dummy_application):
        reduced = reduce_memory(dummy_application.copy())
        pd.testing.assert_series_equal(
            dummy_application["SK_ID_CURR"].astype(float),
            reduced["SK_ID_CURR"].astype(float),
            check_names=False,
        )


class TestAggregateBureau:
    def test_one_row_per_applicant(self, dummy_bureau):
        agg = aggregate_bureau(dummy_bureau)
        assert agg["SK_ID_CURR"].nunique() == len(agg)

    def test_bureau_count_correct(self, dummy_bureau):
        agg = aggregate_bureau(dummy_bureau)
        expected = dummy_bureau.groupby("SK_ID_CURR").size().reset_index(name="bureau_count")
        merged = agg.merge(expected, on="SK_ID_CURR")
        assert (merged["bureau_count_x"] == merged["bureau_count_y"]).all()

    def test_active_frac_in_range(self, dummy_bureau):
        agg = aggregate_bureau(dummy_bureau)
        if "bureau_active_frac" in agg.columns:
            assert agg["bureau_active_frac"].between(0, 1).all()


class TestAggregateInstallments:
    def test_one_row_per_applicant(self, dummy_installments):
        agg = aggregate_installments(dummy_installments)
        assert agg["SK_ID_CURR"].nunique() == len(agg)

    def test_late_days_non_negative(self, dummy_installments):
        agg = aggregate_installments(dummy_installments)
        assert (agg["inst_late_days_mean"] >= 0).all()

    def test_underpaid_frac_in_range(self, dummy_installments):
        agg = aggregate_installments(dummy_installments)
        assert agg["inst_underpaid_frac"].between(0, 1).all()


class TestBuildSurvivalTargets:
    def test_T_positive(self, dummy_application, dummy_bureau, dummy_installments):
        df = build_survival_targets(dummy_application, dummy_bureau, dummy_installments)
        assert (df["T_months"] > 0).all(), "All T_months must be positive"

    def test_E_binary(self, dummy_application, dummy_bureau, dummy_installments):
        df = build_survival_targets(dummy_application, dummy_bureau, dummy_installments)
        assert set(df["E"].unique()).issubset({0, 1})

    def test_no_negative_T(self, dummy_application, dummy_bureau, dummy_installments):
        df = build_survival_targets(dummy_application, dummy_bureau, dummy_installments)
        assert (df["T_months"] >= 0).all()

    def test_T_fallback_without_bureau(self, dummy_application):
        """Should still produce T using AMT_CREDIT / AMT_ANNUITY fallback."""
        df = build_survival_targets(dummy_application, bureau=None, installments=None)
        assert "T_months" in df.columns
        assert df["T_months"].notna().sum() > 0

    def test_event_rate_reasonable(self, dummy_application, dummy_bureau, dummy_installments):
        df = build_survival_targets(dummy_application, dummy_bureau, dummy_installments)
        event_rate = df["E"].mean()
        assert 0.0 < event_rate < 1.0, f"Unreasonable event rate: {event_rate}"


class TestCleanForModelling:
    def test_no_object_features(self, dummy_application, dummy_bureau, dummy_installments):
        df = build_survival_targets(dummy_application, dummy_bureau, dummy_installments)
        df_clean, feat_cols = clean_for_modelling(df)
        assert all(df_clean[feat_cols].dtypes != object)

    def test_no_nan_in_features(self, dummy_application, dummy_bureau, dummy_installments):
        df = build_survival_targets(dummy_application, dummy_bureau, dummy_installments)
        df_clean, feat_cols = clean_for_modelling(df)
        assert df_clean[feat_cols].isnull().sum().sum() == 0

    def test_target_not_in_features(self, dummy_application, dummy_bureau, dummy_installments):
        df = build_survival_targets(dummy_application, dummy_bureau, dummy_installments)
        _, feat_cols = clean_for_modelling(df)
        assert "TARGET" not in feat_cols
        assert "T_months" not in feat_cols
        assert "E" not in feat_cols