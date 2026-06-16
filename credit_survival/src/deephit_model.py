"""
deephit_model.py — Phase 5 & 6
PyTorch DeepHit: discretised survival + competing risks extension.
"""

import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt

from config import CFG

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Time discretisation
# ---------------------------------------------------------------------------

def discretise_time(
    T: pd.Series,
    num_bins: int = 30,
    t_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Discretise continuous duration T into num_bins equal-width bins.

    t_max: upper bound of the time axis. Defaults to the 99th percentile
           of T to eliminate outliers (e.g. AMT_CREDIT/AMT_ANNUITY fallback
           producing 900+ month values) blowing the axis to absurdity.
           Observations beyond t_max are clipped into the last bin.

    Returns:
        bin_edges  — array of bin boundaries (length num_bins + 1)
        T_disc     — integer bin index for each observation (0-indexed)
    """
    T_arr = np.asarray(T, dtype=np.float64)
    if t_max is None:
        t_max = float(np.percentile(T_arr, 99))

    t_max = t_max + 1e-6
    bin_edges = np.linspace(0, t_max, num_bins + 1)
    T_disc = np.digitize(T_arr, bin_edges) - 1
    T_disc = np.clip(T_disc, 0, num_bins - 1)

    n_clipped = int((T_arr > t_max).sum())
    if n_clipped > 0:
        log.info(f"discretise_time: clipped {n_clipped} observations beyond "
                 f"t_max={t_max:.1f} months into last bin")

    return bin_edges, T_disc


# ---------------------------------------------------------------------------
# Model architecture
# ---------------------------------------------------------------------------

class DeepHit(nn.Module):
    """
    DeepHit for single-risk survival analysis.

    Architecture:
        Input → BatchNorm → [Linear → ReLU → Dropout] × n_layers → Linear(num_bins) → Softmax

    The output is a probability mass function over time bins:
        h[t] = P(event in bin t | survived to bin t-1)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_bins: int = 30,
        n_layers: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        layers = [nn.BatchNorm1d(input_dim)]
        in_dim = input_dim
        for _ in range(n_layers):
            layers += [nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = hidden_dim
        layers += [nn.Linear(hidden_dim, num_bins), nn.Softmax(dim=1)]
        self.net = nn.Sequential(*layers)
        self.num_bins = num_bins

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns PMF over time bins. Shape: (batch, num_bins)."""
        return self.net(x)

    def survival_function(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute S(t) = P(T > t) = 1 - CDF(t).
        Shape: (batch, num_bins).
        """
        pmf = self.forward(x)
        cdf = torch.cumsum(pmf, dim=1)
        return 1.0 - cdf


class DeepHitCompetingRisks(nn.Module):
    """
    DeepHit extended for competing risks (Phase 6).
    Separate output head for each risk cause.

    Causes:
        0 — default
        1 — early repayment
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_bins: int = 30,
        num_causes: int = 2,
        n_layers: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.num_causes = num_causes
        self.num_bins = num_bins

        # Shared layers
        shared = [nn.BatchNorm1d(input_dim)]
        in_dim = input_dim
        for _ in range(n_layers - 1):
            shared += [nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = hidden_dim
        self.shared = nn.Sequential(*shared)

        # Cause-specific heads
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, num_bins),
            )
            for _ in range(num_causes)
        ])
        self.num_bins = num_bins

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns cause-specific PMFs after joint softmax.
        Shape: (batch, num_causes, num_bins).
        """
        h = self.shared(x)
        cause_logits = torch.stack([head(h) for head in self.heads], dim=1)
        # Joint softmax across causes and bins
        batch = x.shape[0]
        flat = cause_logits.view(batch, -1)
        flat = torch.softmax(flat, dim=1)
        return flat.view(batch, self.num_causes, self.num_bins)

    def cumulative_incidence(self, x: torch.Tensor) -> torch.Tensor:
        """
        Cumulative incidence function (CIF) for each cause.
        Shape: (batch, num_causes, num_bins).
        """
        pmf = self.forward(x)
        return torch.cumsum(pmf, dim=2)


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def nll_loss(
    pmf: torch.Tensor,
    T_disc: torch.Tensor,
    E: torch.Tensor,
) -> torch.Tensor:
    """
    Negative log-likelihood loss for DeepHit (single risk).

    For events   (E=1): -log P(T = t_i)
    For censored (E=0): -log P(T > t_i) = -log sum(pmf[t_i+1:])
    """
    batch_size = pmf.shape[0]
    eps = 1e-8

    loss = torch.zeros(batch_size, device=pmf.device)

    event_mask = (E == 1)
    censor_mask = (E == 0)

    if event_mask.any():
        t_event = T_disc[event_mask]
        pmf_event = pmf[event_mask]
        # P(T = t_i)
        prob_event = pmf_event[torch.arange(event_mask.sum().item()), t_event]
        loss[event_mask] = -torch.log(prob_event + eps)

    if censor_mask.any():
        t_censor = T_disc[censor_mask]
        pmf_censor = pmf[censor_mask]
        # P(T > t_i) = sum of pmf beyond bin t_i
        # Build mask: 1 for bins > t_i
        bin_indices = torch.arange(pmf.shape[1], device=pmf.device).unsqueeze(0)
        t_expanded = t_censor.unsqueeze(1)
        future_mask = (bin_indices > t_expanded).float()
        prob_censor = (pmf_censor * future_mask).sum(dim=1)
        loss[censor_mask] = -torch.log(prob_censor + eps)

    return loss.mean()


def ranking_loss(
    pmf: torch.Tensor,
    T_disc: torch.Tensor,
    E: torch.Tensor,
    sigma: float = 0.1,
) -> torch.Tensor:
    """
    Fully vectorised pairwise ranking loss for DeepHit.

    For all pairs (i, j) where E_i=1 and T_i < T_j:
        loss += exp(-(CDF_i(T_i) - CDF_j(T_i)) / sigma)

    Replaces the original Python for-loop (O(events) sequential GPU calls)
    with a single batched gather — 10-50x faster on GPU, enables proper training.
    Subsamples events per batch to keep memory bounded.
    """
    cdf = torch.cumsum(pmf, dim=1)       # (B, num_bins)
    event_mask = E.bool()
    event_idx = event_mask.nonzero(as_tuple=True)[0]
    n_events = len(event_idx)

    if n_events == 0:
        return torch.tensor(0.0, device=pmf.device)

    # Subsample events to keep memory O(max_events * B)
    max_events = 128
    if n_events > max_events:
        perm = torch.randperm(n_events, device=pmf.device)[:max_events]
        event_idx = event_idx[perm]

    T_i = T_disc[event_idx]              # (E,)
    E_sz = len(event_idx)
    B = pmf.shape[0]

    # CDF of each event subject at its own event time  →  (E,)
    cdf_i_at_ti = cdf[event_idx, T_i]

    # CDF of ALL subjects at each event time  →  (E, B)
    # Expand cdf: (B, bins) → (E, B, bins), then gather bin=T_i
    cdf_exp = cdf.unsqueeze(0).expand(E_sz, -1, -1)          # (E, B, bins)
    ti_exp  = T_i.view(E_sz, 1, 1).expand(-1, B, 1)          # (E, B, 1)
    cdf_j_at_ti = torch.gather(cdf_exp, 2, ti_exp).squeeze(2) # (E, B)

    # Valid pairs: T_j > T_i  →  (E, B)
    T_j    = T_disc.unsqueeze(0).expand(E_sz, -1)             # (E, B)
    valid  = (T_j > T_i.unsqueeze(1)).float()

    # Ranking penalty
    diff = cdf_i_at_ti.unsqueeze(1) - cdf_j_at_ti            # (E, B)
    eta  = torch.exp(-diff / sigma) * valid

    n_valid = valid.sum()
    if n_valid == 0:
        return torch.tensor(0.0, device=pmf.device)
    return eta.sum() / n_valid


def deephit_loss(
    pmf: torch.Tensor,
    T_disc: torch.Tensor,
    E: torch.Tensor,
    alpha: float = 0.5,
    sigma: float = 0.1,
) -> torch.Tensor:
    """
    Combined DeepHit loss = alpha * NLL + (1-alpha) * Ranking loss.
    """
    l_nll = nll_loss(pmf, T_disc, E)
    l_rank = ranking_loss(pmf, T_disc, E, sigma=sigma)
    return alpha * l_nll + (1.0 - alpha) * l_rank


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_deephit(
    model: DeepHit,
    X_train: Any,
    T_train_disc: Any,
    E_train: Any,
    X_val: Any,
    T_val_disc: Any,
    E_val: Any,
    T_val_cont: Any,         # continuous T for C-index on val
    alpha: float = 0.5,
    sigma: float = 0.1,
    lr: float = 1e-3,
    batch_size: int = 512,
    max_epochs: int = 100,
    patience: int = 10,
    device: str = "cpu",
) -> tuple[DeepHit, list[float], list[float]]:
    """
    Train DeepHit with early stopping on validation C-index.

    Returns:
        model (best weights loaded), train_losses, val_c_indices
    """
    from lifelines.utils import concordance_index

    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    # patience=10: don't cut LR until 10 epochs with no val improvement
    # min_lr: stop reducing LR below 1e-6
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5, min_lr=1e-6)

    # DataLoader
    Xt = torch.tensor(X_train, dtype=torch.float32)
    Tt = torch.tensor(T_train_disc, dtype=torch.long)
    Et = torch.tensor(E_train, dtype=torch.float32)
    dataset = TensorDataset(Xt, Tt, Et)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    Xv = torch.tensor(X_val, dtype=torch.float32).to(device)
    Tv_disc = torch.tensor(T_val_disc, dtype=torch.long).to(device)
    Ev = torch.tensor(E_val, dtype=torch.float32).to(device)

    train_losses = []
    val_c_indices = []
    best_c_index = 0.0
    best_state = None
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        epoch_loss = 0.0
        for xb, tb, eb in loader:
            xb, tb, eb = xb.to(device), tb.to(device), eb.to(device)
            optimizer.zero_grad()
            pmf = model(xb)
            loss = deephit_loss(pmf, tb, eb, alpha=alpha, sigma=sigma)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(loader)
        train_losses.append(avg_loss)

        # Validation C-index
        model.eval()
        with torch.no_grad():
            sf_val = model.survival_function(Xv)           # (N, num_bins)
            # Risk score = mean survival time (expected T)
            bins_t = torch.arange(model.num_bins, dtype=torch.float32).to(device)
            pmf_val = model(Xv)
            expected_t = (pmf_val * bins_t).sum(dim=1).cpu().numpy()

        ci = concordance_index(T_val_cont, expected_t, E_val)
        val_c_indices.append(ci)
        scheduler.step(-ci)

        if epoch % 10 == 0:
            print(f"  Epoch {epoch:3d} | loss={avg_loss:.4f} | val C-index={ci:.4f}")

        min_delta = 5e-4   # ignore improvements smaller than 0.05%
        if ci > best_c_index + min_delta:
            best_c_index = ci
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch} (best C-index={best_c_index:.4f})")
                break

    if best_state:
        model.load_state_dict(best_state)
    print(f"  Best validation C-index: {best_c_index:.4f}")
    return model, train_losses, val_c_indices


# ---------------------------------------------------------------------------
# Full Phase 5 pipeline
# ---------------------------------------------------------------------------

def run_deephit(
    df: pd.DataFrame,
    feat_cols: list[str],
    num_bins: int = 30,
    alpha: float = 0.5,
    output_dir: Path | None = None,
    models_dir: Path | None = None,
    device: str = "cpu",
    # Training hyperparams — exposed so notebooks can tune without editing src
    hidden_dim: int = 256,
    n_layers: int = 3,
    dropout: float = 0.3,
    lr: float = 3e-4,
    batch_size: int = 1024,
    max_epochs: int = 200,
    patience: int = 25,
    sigma: float = 0.1,
    force_retrain: bool = False,
) -> dict:
    """
    Full Phase 5 pipeline: discretise → train → evaluate → plot.

    Key hyperparams to tune for better C-index:
        num_bins  : 30-60 (coarser = faster, finer = more expressive)
        alpha     : 0.3-0.7 (lower = more ranking loss weight → higher C-index)
        lr        : 1e-4 to 5e-4 (3e-4 is a good default with 200+ features)
        patience  : 20-30 (let model train longer before early stopping)
        hidden_dim: 256-512
    """
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    if output_dir is None:
        output_dir = CFG.output.outputs_dir
    if models_dir is None:
        models_dir = CFG.model.models_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    data = df[feat_cols + ["T_months", "E"]].dropna()
    X = data[feat_cols].values.astype(np.float32)
    T_cont = data["T_months"].values
    E = data["E"].values.astype(np.float32)

    # Discretise time
    bin_edges, T_disc = discretise_time(pd.Series(T_cont), num_bins=num_bins)
    print(f"  Time bins: {num_bins} | bin width: {bin_edges[1]-bin_edges[0]:.2f} months")

    # Train/val/test split
    idx = np.arange(len(X))
    idx_tv, idx_test = train_test_split(idx, test_size=0.15, random_state=42, stratify=E.astype(int).tolist())
    idx_train, idx_val = train_test_split(idx_tv, test_size=0.15, random_state=42,
                                          stratify=E[idx_tv].astype(int).tolist())

    # Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[idx_train])
    X_val   = scaler.transform(X[idx_val])
    X_test  = scaler.transform(X[idx_test])

    # Check for pretrained model (skip training if exists and force_retrain=False)
    model_path = models_dir / "deephit_model.pt"
    model = DeepHit(
        input_dim=X.shape[1],
        hidden_dim=hidden_dim,
        num_bins=num_bins,
        n_layers=n_layers,
        dropout=dropout,
    )
    use_pretrained = False
    if model_path.exists() and not force_retrain:
        log.info(f"Pre-trained DeepHit found at {model_path} — loading from disk.")
        print(f"  Pre-trained DeepHit model found at {model_path}. Loading from disk instead of training...")
        ckpt = torch.load(model_path, map_location=device, weights_only=False)  # scaler is a sklearn object
        ckpt_state = ckpt["model_state"]
        ckpt_bin_edges = ckpt.get("bin_edges")
        saved_num_bins = ckpt.get("num_bins")
        if saved_num_bins is None:
            for key, value in reversed(list(ckpt_state.items())):
                if key.endswith("weight") and getattr(value, "ndim", 0) == 2:
                    saved_num_bins = int(value.shape[0])
                    break
        if saved_num_bins is not None and int(saved_num_bins) != num_bins:
            log.info(
                f"DeepHit checkpoint uses num_bins={int(saved_num_bins)}; rebuilding model to match checkpoint."
            )
            model = DeepHit(
                input_dim=X.shape[1],
                hidden_dim=hidden_dim,
                num_bins=int(saved_num_bins),
                n_layers=n_layers,
                dropout=dropout,
            )
            num_bins = int(saved_num_bins)
        try:
            model.load_state_dict(ckpt_state)
            model = model.to(device)
            if ckpt_bin_edges is not None:
                ckpt_bin_edges = np.asarray(ckpt_bin_edges)
                if ckpt_bin_edges.shape[0] == num_bins + 1:
                    bin_edges = ckpt_bin_edges
                else:
                    bin_edges, _ = discretise_time(pd.Series(T_cont), num_bins=num_bins)
            else:
                bin_edges, _ = discretise_time(pd.Series(T_cont), num_bins=num_bins)
            model.eval()
            train_losses, val_c_indices = [], []
            use_pretrained = True
        except RuntimeError as exc:
            log.warning(f"Could not load DeepHit checkpoint; retraining from scratch. Reason: {exc}")
            print("  Saved DeepHit checkpoint is incompatible with the current model; retraining from scratch...")
    else:
        model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  DeepHit — parameters: {n_params:,}")

    if not use_pretrained:
        # Train
        print("\n  Training DeepHit...")
        model, train_losses, val_c_indices = train_deephit(
            model,
            X_train, T_disc[idx_train], E[idx_train],
            X_val,   T_disc[idx_val],   E[idx_val],   T_cont[idx_val],
            alpha=alpha,
            sigma=sigma,
            lr=lr,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            device=device,
        )

    # Test evaluation
    from lifelines.utils import concordance_index
    model.eval()
    with torch.no_grad():
        Xt_test = torch.tensor(X_test, dtype=torch.float32).to(device)
        pmf_test = model(Xt_test)
        bins_t = torch.arange(num_bins, dtype=torch.float32).to(device)
        expected_t_test = (pmf_test * bins_t).sum(dim=1).cpu().numpy()

    ci_test = concordance_index(T_cont[idx_test], expected_t_test, E[idx_test])
    print(f"\n  DeepHit — C-index (test): {ci_test:.4f}")

    # Save
    torch.save({"model_state": model.state_dict(),
                "scaler": scaler,
                "bin_edges": bin_edges,
                "feat_cols": feat_cols,
                "num_bins": num_bins,
                "alpha": alpha},
               models_dir / "deephit_model.pt")
    print(f"  Model saved → {models_dir / 'deephit_model.pt'}")

    # Plots
    if train_losses:
        _plot_deephit_training(train_losses, val_c_indices, output_dir)
    _plot_survival_curves_sample(model, X_test, T_cont[idx_test], E[idx_test],
                                 bin_edges, device, output_dir)

    return {
        "model": model,
        "scaler": scaler,
        "c_index": ci_test,
        "bin_edges": bin_edges,
        "X_test": X_test,
        "T_test": T_cont[idx_test],
        "E_test": E[idx_test],
    }


def _plot_deephit_training(train_losses, val_c_indices, output_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(train_losses, color="#378ADD")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title("Training loss", fontsize=12)
    ax2.plot(val_c_indices, color="#1D9E75")
    ax2.axhline(max(val_c_indices), color="#D85A30", linestyle="--",
                label=f"Best: {max(val_c_indices):.4f}")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("C-index")
    ax2.set_title("Validation C-index", fontsize=12)
    ax2.legend()
    plt.tight_layout()
    fig.savefig(output_dir / "10_deephit_training.png", dpi=150)
    plt.close()
    print("  Saved: 10_deephit_training.png")


def _plot_survival_curves_sample(model, X_test, T_test, E_test, bin_edges, device, output_dir):
    """
    Plot predicted survival curves for 6 random test loans.
    """
    model.eval()
    np.random.seed(42)
    n = min(6, len(X_test))
    idx = np.random.choice(len(X_test), n, replace=False)

    with torch.no_grad():
        Xb = torch.tensor(X_test[idx], dtype=torch.float32).to(device)
        sf = model.survival_function(Xb).cpu().numpy()

    t_axis = bin_edges[1:]   # right edge of each bin

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=True)
    axes = axes.flatten()
    for i in range(n):
        axes[i].plot(t_axis, sf[i], color="#378ADD", linewidth=2)
        axes[i].axvline(T_test[idx[i]], color="#D85A30" if E_test[idx[i]] == 1 else "#888780",
                        linestyle="--", label=f"Actual T={'✗' if E_test[idx[i]]==1 else '○'}")
        axes[i].set_ylim(0, 1.05)
        axes[i].set_xlabel("Months")
        axes[i].set_ylabel("S(t)")
        axes[i].set_title(f"Sample {i+1}", fontsize=10)
        axes[i].legend(fontsize=8)
    fig.suptitle("DeepHit — predicted survival curves (red=default, grey=censored)", fontsize=12)
    plt.tight_layout()
    fig.savefig(output_dir / "11_deephit_survival_curves.png", dpi=150)
    plt.close()
    print("  Saved: 11_deephit_survival_curves.png")


# ---------------------------------------------------------------------------
# Phase 6 — Competing risks
# ---------------------------------------------------------------------------

def run_competing_risks(
    df: pd.DataFrame,
    feat_cols: list[str],
    output_dir: Path | None = None,
    models_dir: Path | None = None,
    num_bins: int = 30,
    device: str = "cpu",
) -> dict:
    """
    Phase 6: fit Aalen-Johansen estimator and DeepHit competing risks model.

    Requires a 'event_type' column in df:
        0 = censored
        1 = default
        2 = early repayment
    If 'event_type' doesn't exist, it's estimated from installments data.
    """
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    if output_dir is None:
        output_dir = CFG.output.outputs_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Aalen-Johansen ---
    print("  Fitting Aalen-Johansen estimator...")
    _run_aalen_johansen(df, output_dir)

    # --- DeepHit competing risks ---
    if "event_type" not in df.columns:
        print("  'event_type' column missing — skipping DeepHit competing risks.")
        print("  Hint: create event_type from installments_payments early repayment detection.")
        return {}

    data = df[feat_cols + ["T_months", "event_type"]].dropna()
    X = data[feat_cols].values.astype(np.float32)
    T_cont = data["T_months"].values
    event = np.asarray(data["event_type"], dtype=int)

    # Cap at 99th percentile — same as run_deephit, avoids outlier loans blowing the axis
    bin_edges, T_disc = discretise_time(pd.Series(T_cont), num_bins=num_bins, t_max=None)
    E_any = np.asarray(event > 0, dtype=np.float32)

    idx = np.arange(len(X))
    idx_train, idx_test = train_test_split(idx, test_size=0.2, random_state=42,
                                           stratify=np.clip(event, 0, 1).tolist())

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[idx_train])
    X_test  = scaler.transform(X[idx_test])

    model_cr = DeepHitCompetingRisks(
        input_dim=X.shape[1], hidden_dim=256,
        num_bins=num_bins, num_causes=2, n_layers=3, dropout=0.3
    ).to(device)

    optimizer = optim.Adam(model_cr.parameters(), lr=1e-3)
    # Train with simplified NLL for competing risks
    Xt = torch.tensor(X_train, dtype=torch.float32).to(device)
    Tt = torch.tensor(T_disc[idx_train], dtype=torch.long).to(device)
    Et = torch.tensor(event[idx_train], dtype=torch.long).to(device)

    print("\n  Training DeepHit competing risks (30 epochs)...")
    for epoch in range(1, 31):
        model_cr.train()
        optimizer.zero_grad()
        pmf_all = model_cr(Xt)          # (batch, 2, num_bins)
        # Use cause-1 PMF for default events, cause-2 for early repayment
        loss = torch.tensor(0.0, device=device)
        for cause_idx in [0, 1]:
            cause_mask = (Et == cause_idx + 1)
            if cause_mask.sum() > 0:
                pmf_cause = pmf_all[cause_mask, cause_idx, :]
                t_cause = Tt[cause_mask]
                p_event = pmf_cause[torch.arange(cause_mask.sum().item()), t_cause]
                loss = loss - torch.log(p_event + 1e-8).mean()
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0:
            print(f"  Epoch {epoch} | loss={loss.item():.4f}")

    # Plot CIFs
    model_cr.eval()
    with torch.no_grad():
        Xt_all = torch.tensor(X_test[:200], dtype=torch.float32).to(device)
        cif = model_cr.cumulative_incidence(Xt_all).cpu().numpy()  # (200, 2, num_bins)

    t_axis = bin_edges[1:]
    mean_cif_default   = cif[:, 0, :].mean(axis=0)
    mean_cif_repayment = cif[:, 1, :].mean(axis=0)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t_axis, mean_cif_default,   color="#D85A30", linewidth=2, label="Default (cause 1)")
    ax.plot(t_axis, mean_cif_repayment, color="#1D9E75", linewidth=2, label="Early repayment (cause 2)")
    ax.set_xlabel("Time (months)")
    ax.set_ylabel("Cumulative incidence")
    ax.set_title("DeepHit — mean cumulative incidence by cause", fontsize=13)
    ax.legend()
    ax.set_ylim(0, 1.0)
    plt.tight_layout()
    fig.savefig(output_dir / "13_competing_risks_cif.png", dpi=150)
    plt.close()
    print("  Saved: 13_competing_risks_cif.png")

    return {"model_cr": model_cr, "scaler": scaler, "bin_edges": bin_edges}


def _run_aalen_johansen(df: pd.DataFrame, output_dir: Path) -> None:
    """
    Fit Aalen-Johansen estimator for each competing event and plot CIFs.
    """
    import warnings
    try:
        from lifelines import AalenJohansenFitter
    except ImportError:
        print("  lifelines AalenJohansenFitter not available — skipping.")
        return

    if "event_type" not in df.columns:
        print("  No event_type column — building from TARGET (default only).")
        df = df.copy()
        df["event_type"] = df["TARGET"].astype(int)

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = {1: "#D85A30", 2: "#1D9E75"}
    labels = {1: "Default (cause 1)", 2: "Early repayment (cause 2)"}

    for cause in sorted(df["event_type"].unique()):
        if cause == 0:
            continue
        try:
            ajf = AalenJohansenFitter(calculate_variance=True)
            # lifelines >=0.28: parameter renamed to event_of_interest
            # lifelines <0.28:  parameter was cause_of_interest in fit()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")   # suppress jitter warning
                try:
                    ajf.fit(df["T_months"], df["event_type"],
                            event_of_interest=cause)
                except TypeError:
                    ajf.fit(df["T_months"], df["event_type"],
                            event_col="event_type", cause_of_interest=cause)
            ajf.plot_cumulative_density(ax=ax,
                                        color=colors.get(cause, "#378ADD"),
                                        label=labels.get(cause, f"Cause {cause}"))
        except Exception as e:
            print(f"  AJ error for cause {cause}: {e}")

    ax.set_xlabel("Time (months)")
    ax.set_ylabel("Cumulative incidence")
    ax.set_title("Aalen-Johansen — cumulative incidence functions", fontsize=13)
    ax.legend()
    ax.set_ylim(0, 1.0)
    plt.tight_layout()
    fig.savefig(output_dir / "12_aalen_johansen_cif.png", dpi=150)
    plt.close()
    print("  Saved: 12_aalen_johansen_cif.png")


# ---------------------------------------------------------------------------
# Utility: build event_type from installments
# ---------------------------------------------------------------------------

def build_event_type(
    df: pd.DataFrame,
    installments: pd.DataFrame,
    early_repayment_threshold_months: float = 3.0,
) -> pd.DataFrame:
    """
    Create a 3-class event_type column:
        0 = censored (no event observed)
        1 = default  (TARGET=1)
        2 = early repayment (paid off significantly before expected term)

    Early repayment: last payment date is >= early_repayment_threshold_months
    before the scheduled end date.
    """
    df = df.copy()

    # Latest actual payment per application
    if "DAYS_ENTRY_PAYMENT" in installments.columns:
        last_payment = (installments.groupby("SK_ID_CURR")["DAYS_ENTRY_PAYMENT"]
                        .max().rename("last_payment_day").reset_index())
        last_sched = (installments.groupby("SK_ID_CURR")["DAYS_INSTALMENT"]
                      .max().rename("last_scheduled_day").reset_index())

        df = df.merge(last_payment, on="SK_ID_CURR", how="left")
        df = df.merge(last_sched,   on="SK_ID_CURR", how="left")

        # Early repayment: paid off threshold_months before scheduled end
        # Days are negative (before application date); closer to 0 = later
        df["days_early"] = df["last_scheduled_day"] - df["last_payment_day"]
        early_flag = (df["days_early"] / 30.4375) > early_repayment_threshold_months

        df["event_type"] = 0
        df.loc[df["TARGET"] == 1, "event_type"] = 1
        # Early repayment only applies to non-defaulted loans
        df.loc[(df["TARGET"] == 0) & early_flag, "event_type"] = 2

        event_type_series: Any = df["event_type"]
        print(f"  event_type distribution:\n{event_type_series.value_counts()}")
    else:
        df["event_type"] = df["TARGET"].astype(int)
        print("  DAYS_ENTRY_PAYMENT not found — event_type = TARGET only.")

    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from pathlib import Path
    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    out  = root / "outputs"
    mdl  = root / "models"

    processed = root / "data" / "master_processed.parquet"
    if not processed.exists():
        print("Run preprocessing.py first to generate master_processed.parquet")
        exit(1)

    df = pd.read_parquet(processed)
    exclude = {"SK_ID_CURR", "TARGET", "T_months", "E",
               "T_days_bureau", "T_months_fallback", "T_months_inst",
               "event_type"}
    feat_cols = [c for c in df.columns if c not in exclude and df[c].dtype != object]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")

    print("\n=== Phase 5: DeepHit ===")
    dh_results = run_deephit(df, feat_cols, num_bins=30, alpha=0.5,
                              output_dir=out, models_dir=mdl, device=device)

    print("\n=== Phase 6: Competing Risks ===")
    cr_results = run_competing_risks(df, feat_cols, output_dir=out,
                                     models_dir=mdl, num_bins=30, device=device)