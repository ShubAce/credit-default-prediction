"""
config.py — Central project configuration.
All paths, hyperparameter defaults, and constants live here.
Import this instead of hardcoding paths in every file.

Usage:
    from config import CFG
    df = pd.read_parquet(CFG.data.featured)
"""

from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# Root detection — works whether you run from project root or src/
# ---------------------------------------------------------------------------
def _find_root() -> Path:
    here = Path(__file__).resolve()
    # Walk up until we find main.py (project root marker)
    for parent in [here.parent, here.parent.parent]:
        if (parent / "main.py").exists():
            return parent
    return here.parent.parent   # fallback


ROOT = _find_root()


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------

@dataclass
class DataConfig:
    raw_dir:         Path = ROOT / "data"
    processed:       Path = ROOT / "data" / "master_processed.parquet"
    featured:        Path = ROOT / "data" / "master_featured.parquet"
    feat_cols_json:  Path = ROOT / "data" / "feat_cols.json"

    # Raw CSV filenames (relative to raw_dir)
    application_csv:    str = "application_train.csv"
    bureau_csv:         str = "bureau.csv"
    bureau_bal_csv:     str = "bureau_balance.csv"
    prev_app_csv:       str = "previous_application.csv"
    installments_csv:   str = "installments_payments.csv"
    pos_cash_csv:       str = "POS_CASH_balance.csv"
    credit_card_csv:    str = "credit_card_balance.csv"


@dataclass
class ModelConfig:
    models_dir: Path = ROOT / "models"

    # XGBoost AFT
    xgb_model_path:     Path = ROOT / "models" / "xgb_aft_model.json"
    xgb_n_trials:       int  = 40
    xgb_num_boost_round: int = 300

    # Cox PH
    cox_penalizer:      float = 0.1
    cox_top_n_features: int   = 20

    # DeepHit
    dh_model_path:  Path  = ROOT / "models" / "deephit_model.pt"
    dh_num_bins:    int   = 30
    dh_hidden_dim:  int   = 256
    dh_n_layers:    int   = 3
    dh_dropout:     float = 0.3
    dh_alpha:       float = 0.5    # NLL vs ranking loss weight
    dh_sigma:       float = 0.1    # ranking loss temperature
    dh_lr:          float = 1e-3
    dh_batch_size:  int   = 512
    dh_max_epochs:  int   = 100
    dh_patience:    int   = 10


@dataclass
class EvalConfig:
    time_horizons_months: list = field(default_factory=lambda: [6, 12, 24, 36])
    test_size:   float = 0.2
    val_size:    float = 0.15
    random_seed: int   = 42


@dataclass
class APIConfig:
    host:     str = "0.0.0.0"
    port:     int = 8000
    reload:   bool = True
    max_batch_size: int = 100


@dataclass
class OutputConfig:
    outputs_dir:   Path = ROOT / "outputs"
    notebooks_dir: Path = ROOT / "notebooks"


@dataclass
class ProjectConfig:
    data:    DataConfig    = field(default_factory=DataConfig)
    model:   ModelConfig   = field(default_factory=ModelConfig)
    eval:    EvalConfig    = field(default_factory=EvalConfig)
    api:     APIConfig     = field(default_factory=APIConfig)
    output:  OutputConfig  = field(default_factory=OutputConfig)
    root:    Path          = ROOT

    def ensure_dirs(self) -> None:
        """Create all required directories if they don't exist."""
        for d in [
            self.data.raw_dir,
            self.model.models_dir,
            self.output.outputs_dir,
            self.output.notebooks_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Singleton — import CFG everywhere
# ---------------------------------------------------------------------------
CFG = ProjectConfig()


if __name__ == "__main__":
    print(f"Project root : {CFG.root}")
    print(f"Data dir     : {CFG.data.raw_dir}")
    print(f"Models dir   : {CFG.model.models_dir}")
    print(f"Outputs dir  : {CFG.output.outputs_dir}")
    print(f"DeepHit bins : {CFG.model.dh_num_bins}")
    print(f"Eval horizons: {CFG.eval.time_horizons_months}")