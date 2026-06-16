"""
api.py — Bonus Phase: Production API
FastAPI endpoint for credit survival predictions.

Exposes:
  POST /predict          — survival curve + default probabilities for a loan
  POST /predict/batch    — batch predictions for multiple loans
  GET  /health           — health check
  GET  /model/info       — loaded model metadata

Usage:
  uvicorn src.api:app --reload --port 8000

Then test:
  curl -X POST http://localhost:8000/predict \
    -H "Content-Type: application/json" \
    -d '{"AMT_CREDIT": 500000, "AMT_ANNUITY": 25000, "AMT_INCOME_TOTAL": 150000,
         "EXT_SOURCE_1": 0.6, "EXT_SOURCE_2": 0.5, "EXT_SOURCE_3": 0.7,
         "DAYS_BIRTH": -12000, "DAYS_EMPLOYED": -2000}'
"""

from __future__ import annotations

import json
import time
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("credit_survival_api")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent)); from config import CFG; ROOT = CFG.root
MODELS_DIR = CFG.model.models_dir
DATA_DIR   = CFG.data.raw_dir

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Credit Survival Analysis API",
    description=(
        "Predicts survival curve and default probability over time for a loan application. "
        "Powered by XGBoost AFT + DeepHit. IIT KGP — CDC AI/ML Internship Project."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Global model state (loaded once at startup)
# ---------------------------------------------------------------------------
_state: dict[str, Any] = {
    "xgb_model":   None,
    "dh_model":    None,
    "dh_scaler":   None,
    "dh_bin_edges": None,
    "feat_cols":   None,
    "loaded_at":   None,
    "device":      "cpu",
}


# ---------------------------------------------------------------------------
# Startup — load models
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def load_models() -> None:
    import sys
    sys.path.insert(0, str(ROOT / "src"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _state["device"] = device
    log.info(f"Device: {device}")

    # --- Feature columns ---
    feat_path = DATA_DIR / "feat_cols.json"
    if not feat_path.exists():
        log.warning("feat_cols.json not found — API will accept raw feature dicts.")
        _state["feat_cols"] = None
    else:
        with open(feat_path) as f:
            _state["feat_cols"] = json.load(f)
        log.info(f"Feature columns loaded: {len(_state['feat_cols'])} features")

    # --- XGBoost AFT ---
    xgb_path = MODELS_DIR / "xgb_aft_model.json"
    if xgb_path.exists():
        try:
            import xgboost as xgb
            model = xgb.Booster()
            model.load_model(str(xgb_path))
            _state["xgb_model"] = model
            log.info("XGBoost AFT model loaded")
        except Exception as e:
            log.warning(f"XGBoost load failed: {e}")
    else:
        log.warning(f"XGBoost model not found at {xgb_path} — train first (Phase 4)")

    # --- DeepHit ---
    dh_path = MODELS_DIR / "deephit_model.pt"
    if dh_path.exists():
        try:
            from deephit_model import DeepHit
            ckpt = torch.load(dh_path, map_location=device, weights_only=False)  # scaler is a sklearn object
            dh = DeepHit(
                input_dim=len(ckpt["feat_cols"]),
                num_bins=ckpt["num_bins"],
            ).to(device)
            dh.load_state_dict(ckpt["model_state"])
            dh.eval()
            _state["dh_model"]     = dh
            _state["dh_scaler"]    = ckpt["scaler"]
            _state["dh_bin_edges"] = ckpt["bin_edges"]
            # Override feat_cols with what DeepHit was trained on
            if _state["feat_cols"] is None:
                _state["feat_cols"] = ckpt["feat_cols"]
            log.info("DeepHit model loaded")
        except Exception as e:
            log.warning(f"DeepHit load failed: {e}")
    else:
        log.warning(f"DeepHit model not found at {dh_path} — train first (Phase 5)")

    _state["loaded_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    log.info("Startup complete")


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class LoanFeatures(BaseModel):
    """
    Input features for a single loan application.
    All fields are optional — missing fields will be imputed with 0
    (median-imputed values from preprocessing should be used in production).

    Key fields for accurate predictions:
      - AMT_CREDIT, AMT_ANNUITY, AMT_INCOME_TOTAL
      - EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3  (strongest predictors)
      - DAYS_BIRTH (negative = days before application), DAYS_EMPLOYED
    """
    AMT_CREDIT:         float | None = Field(None, description="Loan amount")
    AMT_ANNUITY:        float | None = Field(None, description="Monthly annuity")
    AMT_INCOME_TOTAL:   float | None = Field(None, description="Annual income")
    AMT_GOODS_PRICE:    float | None = Field(None, description="Goods price")
    EXT_SOURCE_1:       float | None = Field(None, ge=0, le=1)
    EXT_SOURCE_2:       float | None = Field(None, ge=0, le=1)
    EXT_SOURCE_3:       float | None = Field(None, ge=0, le=1)
    DAYS_BIRTH:         float | None = Field(None, description="Days before application (negative)")
    DAYS_EMPLOYED:      float | None = Field(None, description="Days employed before application (negative)")
    DAYS_REGISTRATION:  float | None = None
    DAYS_ID_PUBLISH:    float | None = None
    # Extra fields passed through as-is
    extra_features:     dict[str, float] = Field(default_factory=dict)

    @validator("DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_REGISTRATION", "DAYS_ID_PUBLISH",
               pre=True, always=True)
    def validate_negative_days(cls, v):
        # Days fields should be negative; warn but don't reject
        return v

    class Config:
        extra = "allow"


class SurvivalPrediction(BaseModel):
    """Response schema for a single loan prediction."""
    # Survival curve
    time_points_months:  list[float]
    survival_probability: list[float]

    # Default probability at key horizons
    p_default_6mo:   float = Field(..., description="P(default within 6 months)")
    p_default_12mo:  float = Field(..., description="P(default within 12 months)")
    p_default_24mo:  float = Field(..., description="P(default within 24 months)")

    # XGBoost AFT point estimate
    predicted_survival_time_months: float | None = None
    risk_score: float | None = Field(None, description="Higher = more risk")

    # Metadata
    model_used: str
    inference_time_ms: float


class BatchRequest(BaseModel):
    loans: list[LoanFeatures] = Field(..., max_length=100)


class BatchResponse(BaseModel):
    predictions: list[SurvivalPrediction]
    total_inference_time_ms: float
    n_loans: int


class HealthResponse(BaseModel):
    status: str
    xgb_loaded:     bool
    deephit_loaded: bool
    n_features:     int | None
    loaded_at:      str | None


class ModelInfoResponse(BaseModel):
    xgb_loaded:     bool
    deephit_loaded: bool
    n_features:     int | None
    feature_names:  list[str] | None
    deephit_bins:   int | None
    device:         str
    loaded_at:      str | None


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------

def _features_to_array(loan: LoanFeatures) -> np.ndarray:
    """
    Convert a LoanFeatures object to a numpy array aligned with feat_cols.
    Missing fields are zero-filled (should be median-imputed in production).
    """
    feat_cols = _state["feat_cols"]
    if feat_cols is None:
        raise HTTPException(status_code=503,
                            detail="feat_cols.json not loaded — run Phase 2 first.")

    # Build a flat dict from the loan object
    raw = loan.dict(exclude={"extra_features"})
    raw.update(loan.extra_features)

    # Add engineered features where possible
    raw = _engineer_features(raw)

    # Align to feat_cols order; fill missing with 0
    arr = np.array([raw.get(c, 0.0) or 0.0 for c in feat_cols], dtype=np.float32)
    return arr.reshape(1, -1)


def _engineer_features(raw: dict) -> dict:
    """Apply the same feature engineering as feature_engineering.py inline."""
    r = dict(raw)

    # Credit utilisation
    if r.get("AMT_ANNUITY") and r.get("AMT_INCOME_TOTAL"):
        r["annuity_income_ratio"] = r["AMT_ANNUITY"] / max(r["AMT_INCOME_TOTAL"], 1)
    if r.get("AMT_CREDIT") and r.get("AMT_INCOME_TOTAL"):
        r["credit_income_ratio"] = r["AMT_CREDIT"] / max(r["AMT_INCOME_TOTAL"], 1)
    if r.get("AMT_CREDIT") and r.get("AMT_GOODS_PRICE"):
        r["loan_to_goods_ratio"] = r["AMT_CREDIT"] / max(r["AMT_GOODS_PRICE"], 1)

    # Loan term
    if r.get("AMT_CREDIT") and r.get("AMT_ANNUITY"):
        r["loan_term_months"] = min(r["AMT_CREDIT"] / max(r["AMT_ANNUITY"], 1), 360)

    # Age & employment
    if r.get("DAYS_BIRTH"):
        r["age_years"] = -r["DAYS_BIRTH"] / 365.25
    if r.get("DAYS_EMPLOYED"):
        if r["DAYS_EMPLOYED"] == 365243:
            r["employed_years"] = 0
            r["unemployed_flag"] = 1
        else:
            r["employed_years"] = min(-r["DAYS_EMPLOYED"] / 365.25, 50)
            r["unemployed_flag"] = 0

    # EXT_SOURCE interactions
    ext = [r.get(f"EXT_SOURCE_{i}") for i in [1,2,3]]
    ext = [v for v in ext if v is not None]
    if len(ext) >= 2:
        r["ext_score_mean"]  = float(np.mean(ext))
        r["ext_score_min"]   = float(np.min(ext))
        r["ext_score_max"]   = float(np.max(ext))
        r["ext_score_range"] = r["ext_score_max"] - r["ext_score_min"]
    if len(ext) == 3:
        r["ext_score_product"] = float(np.prod(ext))

    if r.get("ext_score_mean") and r.get("annuity_income_ratio"):
        r["risk_x_burden"] = (1 - r["ext_score_mean"]) * r["annuity_income_ratio"]

    return r


def _predict_xgb(arr: np.ndarray) -> tuple[float, float]:
    """Returns (predicted_time_months, risk_score). risk_score: higher = more risk."""
    import xgboost as xgb
    model = _state["xgb_model"]
    dm = xgb.DMatrix(arr, feature_names=_state["feat_cols"])
    pred_time = float(model.predict(dm)[0])
    # Normalise to a 0-1 risk score (sigmoid of negative pred_time / scale)
    risk_score = float(1 / (1 + np.exp((pred_time - 12) / 6)))
    return pred_time, risk_score


def _predict_deephit(arr: np.ndarray) -> tuple[list[float], list[float]]:
    """
    Returns (time_points, survival_probs) using DeepHit.
    """
    scaler    = _state["dh_scaler"]
    model     = _state["dh_model"]
    bin_edges = _state["dh_bin_edges"]
    device    = _state["device"]

    arr_scaled = scaler.transform(arr).astype(np.float32)
    xt = torch.tensor(arr_scaled).to(device)

    with torch.no_grad():
        sf = model.survival_function(xt).cpu().numpy()[0]   # (num_bins,)

    time_points = bin_edges[1:].tolist()   # right edge of each bin
    return time_points, sf.tolist()


def _survival_to_default_prob(
    time_points: list[float],
    survival_probs: list[float],
    horizon: float,
) -> float:
    """P(default by horizon) = 1 - S(horizon)."""
    if horizon > max(time_points):
        return float(1 - survival_probs[-1])
    idx = int(np.searchsorted(time_points, horizon))
    idx = min(idx, len(survival_probs) - 1)
    return float(1 - survival_probs[idx])


def _predict_single(loan: LoanFeatures) -> SurvivalPrediction:
    t0 = time.perf_counter()

    if _state["xgb_model"] is None and _state["dh_model"] is None:
        raise HTTPException(
            status_code=503,
            detail="No models loaded. Run Phase 4 (XGBoost) and Phase 5 (DeepHit) first."
        )

    arr = _features_to_array(loan)

    # Prefer DeepHit for survival curve; fallback to XGBoost-based curve
    time_points: list[float] | None = None
    survival_probs: list[float] | None = None
    pred_time = risk_score = None
    model_used_list = []

    if _state["dh_model"] is not None:
        time_points, survival_probs = _predict_deephit(arr)
        model_used_list.append("DeepHit")

    if _state["xgb_model"] is not None:
        pred_time, risk_score = _predict_xgb(arr)
        model_used_list.append("XGBoost-AFT")

        # If no DeepHit, build approximate survival curve from XGBoost
        if time_points is None:
            t_max = 60
            time_points = [float(t) for t in range(1, t_max + 1)]
            scale = max(pred_time, 1)
            survival_probs = [
                float(np.exp(-((t / scale) ** 1.2)))
                for t in time_points
            ]

    elapsed_ms = (time.perf_counter() - t0) * 1000

    return SurvivalPrediction(
        time_points_months=time_points or [],
        survival_probability=survival_probs or [],
        p_default_6mo=_survival_to_default_prob(time_points or [], survival_probs or [], 6.0),
        p_default_12mo=_survival_to_default_prob(time_points or [], survival_probs or [], 12.0),
        p_default_24mo=_survival_to_default_prob(time_points or [], survival_probs or [], 24.0),
        predicted_survival_time_months=pred_time,
        risk_score=risk_score,
        model_used=" + ".join(model_used_list),
        inference_time_ms=round(elapsed_ms, 2),
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """Health check — returns model load status."""
    return HealthResponse(
        status="ok",
        xgb_loaded=_state["xgb_model"] is not None,
        deephit_loaded=_state["dh_model"] is not None,
        n_features=len(_state["feat_cols"]) if _state["feat_cols"] else None,
        loaded_at=_state["loaded_at"],
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["System"])
async def model_info():
    """Detailed model metadata."""
    n_bins = None
    if _state["dh_bin_edges"] is not None:
        n_bins = len(_state["dh_bin_edges"]) - 1
    return ModelInfoResponse(
        xgb_loaded=_state["xgb_model"] is not None,
        deephit_loaded=_state["dh_model"] is not None,
        n_features=len(_state["feat_cols"]) if _state["feat_cols"] else None,
        feature_names=_state["feat_cols"],
        deephit_bins=n_bins,
        device=_state["device"],
        loaded_at=_state["loaded_at"],
    )


@app.post("/predict", response_model=SurvivalPrediction, tags=["Prediction"])
async def predict(loan: LoanFeatures):
    """
    Predict survival curve and default probabilities for a single loan.

    Returns:
    - Full survival curve S(t) over time
    - P(default) at 6, 12, 24 month horizons
    - Predicted survival time (XGBoost AFT point estimate)
    - Risk score 0-1 (higher = more likely to default)
    """
    try:
        return _predict_single(loan)
    except HTTPException:
        raise
    except Exception as e:
        log.exception("Prediction error")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchResponse, tags=["Prediction"])
async def predict_batch(request: BatchRequest):
    """
    Batch predictions for up to 100 loans.
    Returns a prediction for each loan in the same order.
    """
    t0 = time.perf_counter()
    results = []
    for loan in request.loans:
        try:
            results.append(_predict_single(loan))
        except HTTPException:
            raise   # propagate 503 (no models) unchanged
        except Exception as e:
            log.warning(f"Batch loan error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    total_ms = (time.perf_counter() - t0) * 1000
    return BatchResponse(
        predictions=results,
        total_inference_time_ms=round(total_ms, 2),
        n_loans=len(results),
    )


@app.get("/predict/example", tags=["Prediction"])
async def predict_example():
    """
    Returns a sample prediction using a synthetic low-risk borrower profile.
    Useful for testing the API without real data.
    """
    example = LoanFeatures(
        AMT_CREDIT=300000,
        AMT_ANNUITY=15000,
        AMT_INCOME_TOTAL=180000,
        AMT_GOODS_PRICE=280000,
        EXT_SOURCE_1=0.75,
        EXT_SOURCE_2=0.80,
        EXT_SOURCE_3=0.70,
        DAYS_BIRTH=-14600,    # ~40 years old
        DAYS_EMPLOYED=-2000,  # ~5.5 years employed
    )
    return await predict(example)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )