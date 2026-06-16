"""
tests/test_models.py
Smoke tests for survival models — ensure they train, predict, and return
valid outputs without requiring real data.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest
import torch


# ---------------------------------------------------------------------------
# Fixtures — synthetic survival data
# ---------------------------------------------------------------------------

@pytest.fixture
def survival_df():
    """Minimal DataFrame with T, E, features, and TARGET for model testing."""
    np.random.seed(42)
    n = 300
    df = pd.DataFrame({
        "SK_ID_CURR":    range(n),
        "TARGET":        np.random.binomial(1, 0.15, n),
        "T_months":      np.random.exponential(12, n).clip(0.5, 60),
        "E":             np.random.binomial(1, 0.15, n).astype(float),
        "feat_1":        np.random.randn(n),
        "feat_2":        np.random.uniform(0, 1, n),
        "feat_3":        np.random.randn(n),
        "feat_4":        np.random.uniform(0, 100, n),
        "feat_5":        np.random.randn(n),
    })
    return df


@pytest.fixture
def feat_cols():
    return ["feat_1", "feat_2", "feat_3", "feat_4", "feat_5"]


# ---------------------------------------------------------------------------
# DeepHit architecture tests
# ---------------------------------------------------------------------------

class TestDeepHitArchitecture:
    def test_output_shape(self):
        from src.deephit_model import DeepHit
        model = DeepHit(input_dim=10, hidden_dim=64, num_bins=20, n_layers=2)
        x = torch.randn(8, 10)
        out = model(x)
        assert out.shape == (8, 20), f"Expected (8,20) got {out.shape}"

    def test_output_sums_to_one(self):
        from src.deephit_model import DeepHit
        model = DeepHit(input_dim=10, hidden_dim=64, num_bins=20, n_layers=2)
        x = torch.randn(8, 10)
        out = model(x)
        sums = out.sum(dim=1)
        assert torch.allclose(sums, torch.ones(8), atol=1e-5)

    def test_survival_function_monotone(self):
        """S(t) should be non-increasing."""
        from src.deephit_model import DeepHit
        model = DeepHit(input_dim=5, hidden_dim=32, num_bins=15, n_layers=2)
        x = torch.randn(4, 5)
        sf = model.survival_function(x)
        diffs = sf[:, 1:] - sf[:, :-1]
        assert (diffs <= 1e-5).all(), "Survival function must be non-increasing"

    def test_survival_starts_near_one(self):
        from src.deephit_model import DeepHit
        model = DeepHit(input_dim=5, hidden_dim=32, num_bins=15, n_layers=2)
        x = torch.randn(4, 5)
        sf = model.survival_function(x)
        assert (sf[:, 0] > 0.5).all(), "S(t=0) should be near 1"

    def test_competing_risks_output_shape(self):
        from src.deephit_model import DeepHitCompetingRisks
        model = DeepHitCompetingRisks(input_dim=8, hidden_dim=32, num_bins=10, num_causes=2)
        x = torch.randn(6, 8)
        out = model(x)
        assert out.shape == (6, 2, 10), f"Expected (6,2,10) got {out.shape}"

    def test_competing_risks_sums_to_one(self):
        from src.deephit_model import DeepHitCompetingRisks
        model = DeepHitCompetingRisks(input_dim=8, hidden_dim=32, num_bins=10, num_causes=2)
        x = torch.randn(6, 8)
        out = model(x)
        # Sum over all causes and bins should be 1
        sums = out.sum(dim=[1, 2])
        assert torch.allclose(sums, torch.ones(6), atol=1e-5)


# ---------------------------------------------------------------------------
# Loss function tests
# ---------------------------------------------------------------------------

class TestLossFunctions:
    def test_nll_loss_positive(self):
        from src.deephit_model import nll_loss
        pmf = torch.softmax(torch.randn(16, 20), dim=1)
        T = torch.randint(0, 20, (16,))
        E = torch.randint(0, 2, (16,)).float()
        loss = nll_loss(pmf, T, E)
        assert loss.item() > 0

    def test_ranking_loss_non_negative(self):
        from src.deephit_model import ranking_loss
        pmf = torch.softmax(torch.randn(16, 20), dim=1)
        T = torch.randint(0, 20, (16,))
        E = torch.ones(16)   # all events
        loss = ranking_loss(pmf, T, E)
        assert loss.item() >= 0

    def test_combined_loss_finite(self):
        from src.deephit_model import deephit_loss
        pmf = torch.softmax(torch.randn(16, 20), dim=1)
        T = torch.randint(0, 20, (16,))
        E = torch.randint(0, 2, (16,)).float()
        loss = deephit_loss(pmf, T, E, alpha=0.5)
        assert torch.isfinite(loss), "Combined loss must be finite"

    def test_loss_decreases_with_training(self):
        """A model should be able to overfit a tiny dataset."""
        from src.deephit_model import DeepHit, deephit_loss
        torch.manual_seed(42)
        model = DeepHit(input_dim=5, hidden_dim=64, num_bins=10)
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        x = torch.randn(32, 5)
        T = torch.randint(0, 10, (32,))
        E = torch.ones(32)

        losses = []
        for _ in range(20):
            opt.zero_grad()
            pmf = model(x)
            loss = deephit_loss(pmf, T, E)
            loss.backward()
            opt.step()
            losses.append(loss.item())

        assert losses[-1] < losses[0], "Loss should decrease during training"


# ---------------------------------------------------------------------------
# Discretisation tests
# ---------------------------------------------------------------------------

class TestDiscretiseTime:
    def test_bins_in_range(self):
        from src.deephit_model import discretise_time
        T = pd.Series(np.random.exponential(10, 100).clip(0.1))
        _, T_disc = discretise_time(T, num_bins=20)
        assert (T_disc >= 0).all()
        assert (T_disc <= 19).all()

    def test_correct_number_of_bins(self):
        from src.deephit_model import discretise_time
        T = pd.Series(np.linspace(0, 60, 100))
        bin_edges, _ = discretise_time(T, num_bins=30)
        assert len(bin_edges) == 31   # 30 bins = 31 edges


# ---------------------------------------------------------------------------
# Evaluation metric tests
# ---------------------------------------------------------------------------

class TestEvaluationMetrics:
    def test_c_index_random_is_near_half(self):
        from src.evaluate import compute_c_index
        np.random.seed(42)
        T = np.random.exponential(10, 500)
        E = np.random.binomial(1, 0.3, 500).astype(float)
        risk = np.random.randn(500)
        ci = compute_c_index(T, risk, E)
        assert 0.3 < ci < 0.7, f"Random C-index should be near 0.5, got {ci:.3f}"

    def test_c_index_perfect_is_one(self):
        from src.evaluate import compute_c_index
        T = np.array([10.0, 5.0, 2.0, 8.0, 1.0])
        E = np.ones(5)
        # Perfect risk = inverse of T (shorter survival = higher risk)
        risk = -T
        ci = compute_c_index(T, risk, E)
        assert ci == 1.0

    def test_ibs_in_unit_interval(self):
        from src.evaluate import compute_ibs
        times = np.linspace(1, 36, 36)
        brier = np.random.uniform(0, 0.25, 36)
        ibs = compute_ibs(times, brier)
        assert 0.0 <= ibs <= 0.25


# ---------------------------------------------------------------------------
# XGBoost AFT DMatrix test
# ---------------------------------------------------------------------------

class TestXGBDMatrix:
    def test_dmatrix_builds(self):
        try:
            import xgboost as xgb
        except ImportError:
            pytest.skip("xgboost not installed")
        from src.survival_model import build_aft_dmatrix
        X = pd.DataFrame(np.random.randn(50, 5))
        T = pd.Series(np.random.exponential(10, 50).clip(0.5))
        E = pd.Series(np.random.binomial(1, 0.2, 50).astype(float))
        dm = build_aft_dmatrix(X, T, E)
        assert isinstance(dm, xgb.DMatrix)
        assert dm.num_row() == 50


# ---------------------------------------------------------------------------
# Config test
# ---------------------------------------------------------------------------

class TestConfig:
    def test_config_loads(self):
        from config import CFG
        assert CFG.root.exists()
        assert CFG.model.dh_num_bins == 30
        assert CFG.eval.random_seed == 42
        assert len(CFG.eval.time_horizons_months) > 0

    def test_ensure_dirs_creates_dirs(self, tmp_path, monkeypatch):
        from config import ProjectConfig, DataConfig, ModelConfig, EvalConfig, APIConfig, OutputConfig
        cfg = ProjectConfig(
            data=DataConfig(raw_dir=tmp_path / "data"),
            model=ModelConfig(models_dir=tmp_path / "models"),
            output=OutputConfig(outputs_dir=tmp_path / "outputs",
                                notebooks_dir=tmp_path / "notebooks"),
        )
        cfg.ensure_dirs()
        assert (tmp_path / "data").exists()
        assert (tmp_path / "models").exists()
        assert (tmp_path / "outputs").exists()