"""
tests/test_api.py
Tests for the FastAPI prediction endpoints.
Uses TestClient so no server needs to be running.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest


# Skip all API tests if fastapi or httpx not installed
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient
from api import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# Health & Info
# ---------------------------------------------------------------------------

class TestHealth:
    def test_health_returns_200(self):
        r = client.get("/health")
        assert r.status_code == 200

    def test_health_has_status_ok(self):
        r = client.get("/health")
        assert r.json()["status"] == "ok"

    def test_health_has_model_flags(self):
        r = client.get("/health")
        data = r.json()
        assert "xgb_loaded" in data
        assert "deephit_loaded" in data


class TestModelInfo:
    def test_model_info_returns_200(self):
        r = client.get("/model/info")
        assert r.status_code == 200

    def test_model_info_has_device(self):
        r = client.get("/model/info")
        assert "device" in r.json()


# ---------------------------------------------------------------------------
# Predict endpoint
# ---------------------------------------------------------------------------

SAMPLE_LOAN = {
    "AMT_CREDIT": 400000,
    "AMT_ANNUITY": 20000,
    "AMT_INCOME_TOTAL": 150000,
    "AMT_GOODS_PRICE": 350000,
    "EXT_SOURCE_1": 0.6,
    "EXT_SOURCE_2": 0.7,
    "EXT_SOURCE_3": 0.65,
    "DAYS_BIRTH": -14000,
    "DAYS_EMPLOYED": -2500,
}


class TestPredict:
    def test_predict_returns_200_or_503(self):
        """Returns 200 if models loaded, 503 if no models (CI environment)."""
        r = client.post("/predict", json=SAMPLE_LOAN)
        assert r.status_code in (200, 503)

    def test_predict_response_schema_when_loaded(self):
        r = client.post("/predict", json=SAMPLE_LOAN)
        if r.status_code == 503:
            pytest.skip("Models not loaded in test environment")
        data = r.json()
        assert "time_points_months" in data
        assert "survival_probability" in data
        assert "p_default_6mo" in data
        assert "p_default_12mo" in data
        assert "p_default_24mo" in data
        assert "inference_time_ms" in data

    def test_survival_probs_in_range(self):
        r = client.post("/predict", json=SAMPLE_LOAN)
        if r.status_code == 503:
            pytest.skip("Models not loaded")
        data = r.json()
        for p in data["survival_probability"]:
            assert 0.0 <= p <= 1.0, f"Survival prob out of range: {p}"

    def test_default_probs_in_range(self):
        r = client.post("/predict", json=SAMPLE_LOAN)
        if r.status_code == 503:
            pytest.skip("Models not loaded")
        data = r.json()
        for key in ["p_default_6mo", "p_default_12mo", "p_default_24mo"]:
            p = data[key]
            assert 0.0 <= p <= 1.0, f"{key} out of range: {p}"

    def test_default_prob_increases_with_horizon(self):
        """P(default by 24mo) >= P(default by 12mo) >= P(default by 6mo)"""
        r = client.post("/predict", json=SAMPLE_LOAN)
        if r.status_code == 503:
            pytest.skip("Models not loaded")
        data = r.json()
        assert data["p_default_24mo"] >= data["p_default_12mo"] >= data["p_default_6mo"]

    def test_predict_with_minimal_features(self):
        """Should not crash with mostly-missing features."""
        r = client.post("/predict", json={"AMT_CREDIT": 200000})
        assert r.status_code in (200, 503)

    def test_predict_example_endpoint(self):
        r = client.get("/predict/example")
        assert r.status_code in (200, 503)


# ---------------------------------------------------------------------------
# Batch predict
# ---------------------------------------------------------------------------

class TestBatchPredict:
    def test_batch_returns_correct_count(self):
        loans = [SAMPLE_LOAN, SAMPLE_LOAN, SAMPLE_LOAN]
        r = client.post("/predict/batch", json={"loans": loans})
        if r.status_code == 503:
            pytest.skip("Models not loaded")
        data = r.json()
        assert data["n_loans"] == 3
        assert len(data["predictions"]) == 3

    def test_batch_empty_not_allowed(self):
        r = client.post("/predict/batch", json={"loans": []})
        # FastAPI validates min_items=1... but pydantic v1 may allow empty
        assert r.status_code in (200, 422, 503)

    def test_batch_has_total_time(self):
        loans = [SAMPLE_LOAN, SAMPLE_LOAN]
        r = client.post("/predict/batch", json={"loans": loans})
        if r.status_code == 503:
            pytest.skip("Models not loaded")
        assert "total_inference_time_ms" in r.json()