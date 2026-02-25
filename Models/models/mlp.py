"""
PyTorch MLP regression baseline for recall/hardness prediction.
- 13-dim input, StandardScaler, MLP with LayerNorm/GELU/Dropout, output in [0,1].
- Weighted Huber loss; optional tail auxiliary head (relu(tau - recall)).
- AdamW, OneCycleLR, grad clip; optional AMP.
"""

from __future__ import annotations

import os
import pickle
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

class MLPBackbone(nn.Module):
    """MLP: Linear -> ReLU -> Dropout per block, then Linear -> Sigmoid."""

    def __init__(
        self,
        input_dim: int = 13,
        hidden_dims: Tuple[int, ...] = (64, 32, 16), # (256, 128, 64),
        dropout_rates: Tuple[float, ...] = (0.0, 0.0, 0.0), # (0.1, 0.1, 0.05),
        use_tail_head: bool = False,
        tau: float = 0.9,
        act: str = "relu", # "relu" is fastest on CPU
    ):
        super().__init__()
        self.input_dim = input_dim
        self.use_tail_head = use_tail_head
        self.tau = tau

        dims = [input_dim] + list(hidden_dims)
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if act == "relu":
                layers.append(nn.ReLU(inplace=True))
            elif act == "silu":
                layers.append(nn.SiLU(inplace=True))
            else:
                layers.append(nn.GELU(inplace=True))
            dr = dropout_rates[i] if i < len(dropout_rates) else 0.0
            if dr and dr > 0.0:
                layers.append(nn.Dropout(dr))
        
        self.blocks = nn.Sequential(*layers)
        
        self.head = nn.Sequential(nn.Linear(dims[-1], 1)) # last output
        
        if use_tail_head:
            self.tail_head = nn.Linear(dims[-1], 1)  # output clamped to [0, tau]

    def forward(self, x: torch.Tensor) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        h = self.blocks(x)
        out = self.head(h)
        if self.use_tail_head:
            tail_logits = torch.clamp(self.tail_head(h), 0.0, self.tau)
            return out, tail_logits
        return out

# ---------------------------------------------------------------------------
# Dataset & loss
# ---------------------------------------------------------------------------

class RecallDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        weights: Optional[np.ndarray] = None,
    ):
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.float32).reshape(-1, 1))
        self.w = (
            torch.from_numpy(np.asarray(weights, dtype=np.float32).reshape(-1, 1))
            if weights is not None
            else torch.ones_like(self.y)
        )

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.X[i], self.y[i], self.w[i]


def weighted_huber_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    delta: float = 0.05,
) -> torch.Tensor:
    """Huber (Smooth L1). If weight given: sum(weight * loss) / sum(weight), else mean(loss)."""
    loss = nn.functional.smooth_l1_loss(pred, target, reduction="none", beta=delta)
    if weight is not None:
        w = weight.expand_as(loss)
        return (loss * w).sum() / w.sum().clamp(min=1e-8)
    return loss.mean()

def weighted_bce_logits(logits, target01, weight=None, pos_weight=None):
    # target01 in {0,1}
    loss = F.binary_cross_entropy_with_logits(
        logits, target01, reduction="none", pos_weight=pos_weight
    )
    if weight is None:
        return loss.mean()
    w = weight.expand_as(loss)
    return (loss * w).sum() / w.sum().clamp(min=1e-8)

def tail_target(recall: torch.Tensor, tau: float) -> torch.Tensor:
    """relu(tau - recall), in [0, tau]."""
    return torch.relu(tau - recall)


# ---------------------------------------------------------------------------
# Wrapper (sklearn-like fit/predict, holds scaler + net)
# ---------------------------------------------------------------------------

class MLPRegressor:
    """
    Sklearn-like wrapper for MLP recall regression.
    - Fits StandardScaler on X in fit(); saves scaler (and saves to scaler_mlp.pkl when save_dir given).
    - Loss: weighted Huber; optional tail auxiliary (tau=0.9, weight 0.2).
    - AdamW, OneCycleLR, grad_clip=1.0; optional AMP.
    """

    def __init__(
        self,
        input_dim: int = 13,
        hidden_dims: Tuple[int, ...] = (64, 64, 32), # (64, 32, 16) / (256, 128, 64),
        dropout_rates: Tuple[float, ...] = (0.0, 0.0, 0.0), # (0.1, 0.1, 0.05),
        use_tail_head: bool = True,
        tau: float = 0.9,
        tail_loss_weight: float = 0.2,
        huber_delta: float = 0.05,
        epochs: int = 80,
        batch_size: int = 1024,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        grad_clip: float = 1.0,
        pct_warmup: float = 0.1,
        use_amp: bool = True,
        random_state: Optional[int] = None,
        device: Optional[str] = None,
        act: str = "relu", # "relu" is fastest on CPU
        early_stopping_rounds: int = 3,
        **kwargs,
    ):
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout_rates = dropout_rates
        self.use_tail_head = use_tail_head
        self.tau = tau
        self.tail_loss_weight = tail_loss_weight
        self.huber_delta = huber_delta
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.grad_clip = grad_clip
        self.pct_warmup = pct_warmup
        self.use_amp = use_amp
        self.random_state = random_state
        self._device = device
        self.act = act
        self.early_stopping_rounds = early_stopping_rounds

        self.scaler = StandardScaler()
        self.net: Optional[MLPBackbone] = None
        self._fitted = False

    def _get_device(self) -> torch.device:
        if self._device is not None:
            return torch.device(self._device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        **kwargs,
    ) -> "MLPRegressor":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=np.float64).ravel()

        # Reproducibility
        seed = kwargs.get("random_state", self.random_state)
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        # Input standardization
        self.scaler.fit(X)
        X_scaled = self.scaler.transform(X).astype(np.float32)
        n_samples, n_features = X_scaled.shape
        if n_features != self.input_dim:
            self.input_dim = n_features  # allow auto from data

        # validation set
        val_n = max(10000, int(n_samples * 0.1))
        idx = np.random.permutation(n_samples)
        val_idx = idx[:val_n]
        train_idx = idx[val_n:]
        X_train = X_scaled[train_idx]
        y_train = y[train_idx]
        sample_weight_train = sample_weight[train_idx] if sample_weight is not None else None
        X_val = X_scaled[val_idx]
        y_val = y[val_idx]
        sample_weight_val = sample_weight[val_idx] if sample_weight is not None else None


        device = self._get_device()
        self.net = MLPBackbone(
            input_dim=self.input_dim,
            hidden_dims=self.hidden_dims,
            dropout_rates=self.dropout_rates,
            use_tail_head=self.use_tail_head,
            tau=self.tau,
            act=self.act,
        ).to(device)

        dataset = RecallDataset(X_train, y_train, sample_weight_train)
        val_dataset = RecallDataset(X_val, y_val, sample_weight_val)
        batch_size_actual = min(self.batch_size, len(dataset))
        loader = DataLoader(
            dataset,
            batch_size=batch_size_actual,
            shuffle=True,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        val_batch_size = min(self.batch_size, len(val_dataset))
        val_loader = DataLoader(
            val_dataset,
            batch_size=val_batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        n_steps_per_epoch = len(loader)
        n_steps_total = n_steps_per_epoch * self.epochs
        # Progress: print scale so user knows why it may be slow
        if device.type == "cpu":
            import warnings
            warnings.warn("MLP is on CPU; training will be slow. Use GPU (no --no-gpu) if available.")
        print(f"  MLP: {n_samples} samples, {self.epochs} epochs, batch_size={batch_size_actual} -> {n_steps_total} steps on {device}")

        optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        n_steps = len(loader) * self.epochs
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.lr,
            total_steps=n_steps,
            pct_start=self.pct_warmup,
            anneal_strategy="cos",
        )
        scaler_amp = torch.amp.GradScaler("cuda") if (self.use_amp and device.type == "cuda") else None

        best_val_loss = float("inf")
        best_state_dict: Optional[dict] = None
        no_improve_epochs = 0

        self.net.train()
        for epoch in range(self.epochs):
            if (epoch + 1) % 10 == 0 or self.epochs <= 10:
                print(f"  MLP epoch {epoch + 1}/{self.epochs}")
            for xb, yb, wb in loader:
                xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
                optimizer.zero_grad(set_to_none=True)

                if scaler_amp is not None:
                    with torch.amp.autocast("cuda"):
                        out = self.net(xb)
                        if self.use_tail_head:
                            recall_logits, tail_logits = out
                        else:
                            recall_logits = out
                        pred = torch.sigmoid(recall_logits) # recall in [0,1]

                        main_loss = weighted_huber_loss(pred, yb, wb, self.huber_delta)
                        
                        if self.use_tail_head:
                            # hard label: recall < tau
                            hard = (yb < self.tau).float()
                            # pos_weight helps imbalance (optional)
                            # compute per-batch pos_weight quickly (or precompute from full train)
                            pos = hard.sum().clamp(min=1.0)
                            neg = hard.numel() - pos
                            pos_weight = (neg / pos).clamp(min=1.0).detach()
                            aux_loss = weighted_bce_logits(tail_logits, hard, wb, pos_weight=pos_weight)
                            loss = main_loss + self.tail_loss_weight * aux_loss
                        else:
                            loss = main_loss
                    
                    scaler_amp.scale(loss).backward()
                    scaler_amp.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip)
                    scaler_amp.step(optimizer)
                    scaler_amp.update()
                else:
                    out = self.net(xb)
                    if self.use_tail_head:
                        recall_logits, tail_logits = out
                    else:
                        recall_logits = out
                    pred = torch.sigmoid(recall_logits) # recall in [0,1]

                    main_loss = weighted_huber_loss(pred, yb, wb, self.huber_delta)
                    
                    if self.use_tail_head:
                        # hard label: recall < tau
                        hard = (yb < self.tau).float()
                        # pos_weight helps imbalance (optional)
                        # compute per-batch pos_weight quickly (or precompute from full train)
                        pos = hard.sum().clamp(min=1.0)
                        neg = hard.numel() - pos
                        pos_weight = (neg / pos).clamp(min=1.0).detach()
                        aux_loss = weighted_bce_logits(tail_logits, hard, wb, pos_weight=pos_weight)
                        loss = main_loss + self.tail_loss_weight * aux_loss
                    else:
                        loss = main_loss
                    
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip)
                    optimizer.step()
                scheduler.step()

            # Validation and early stopping
            self.net.eval()
            val_loss_sum = 0.0
            val_n = 0
            with torch.no_grad():
                for xb, yb, wb in val_loader:
                    xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
                    out = self.net(xb)
                    if self.use_tail_head:
                        recall_logits, tail_logits = out
                    else:
                        recall_logits = out
                    pred = torch.sigmoid(recall_logits)
                    main_loss = weighted_huber_loss(pred, yb, wb, self.huber_delta)
                    if self.use_tail_head:
                        hard = (yb < self.tau).float()
                        pos = hard.sum().clamp(min=1.0)
                        neg = hard.numel() - pos
                        pos_weight = (neg / pos).clamp(min=1.0).detach()
                        aux_loss = weighted_bce_logits(tail_logits, hard, wb, pos_weight=pos_weight)
                        loss = main_loss + self.tail_loss_weight * aux_loss
                    else:
                        loss = main_loss
                    val_loss_sum += loss.item() * xb.size(0)
                    val_n += xb.size(0)
            val_loss = val_loss_sum / max(val_n, 1)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state_dict = {k: v.cpu().clone() for k, v in self.net.state_dict().items()}
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1
            if no_improve_epochs >= self.early_stopping_rounds:
                if best_state_dict is not None:
                    self.net.load_state_dict(best_state_dict)
                    self.net = self.net.to(device)
                print(f"  MLP early stop at epoch {epoch + 1}, best val loss {best_val_loss:.6f}")
                break
            self.net.train()

        if best_state_dict is not None:
            self.net.load_state_dict(best_state_dict)
            self.net = self.net.to(device)

        self._fitted = True
        return self
    

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted or self.net is None:
            raise RuntimeError("MLPRegressor not fitted")
        X = np.asarray(X, dtype=np.float64)
        X_scaled = self.scaler.transform(X).astype(np.float32)

        # force CPU for inference (recommended)
        device = self._get_device()
        net = self.net.to(device)
        net.eval()

        bs = self.batch_size
        preds = np.empty((X_scaled.shape[0],), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, X_scaled.shape[0], bs):
                xb = torch.from_numpy(X_scaled[i:i+bs]).to(device)
                out = net(xb)
                recall_logit = out[0] if (self.use_tail_head) else out
                pred = torch.sigmoid(recall_logit).squeeze(-1).cpu().numpy().astype(np.float32)
                preds[i:i+bs] = pred

        return np.clip(preds, 0.0, 1.0).astype(np.float64)

    def save_artifacts(self, save_dir: str, name: str = "mlp") -> None:
        """Save state_dict and scaler to save_dir (model_<name>.pt, scaler_<name>.pkl)."""
        if not self._fitted or self.net is None:
            raise RuntimeError("MLPRegressor not fitted")
        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, f"model_{name}.pt")
        scaler_path = os.path.join(save_dir, f"scaler_{name}.pkl")
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "input_dim": self.input_dim,
                "hidden_dims": self.hidden_dims,
                "dropout_rates": self.dropout_rates,
                "use_tail_head": self.use_tail_head,
                "tau": self.tau,
            },
            model_path,
        )
        with open(scaler_path, "wb") as f:
            pickle.dump(self.scaler, f)

    @classmethod
    def load_artifacts(cls, save_dir: str, name: str = "mlp", device: Optional[str] = None) -> "MLPRegressor":
        """Load from model_<name>.pt and scaler_<name>.pkl."""
        model_path = os.path.join(save_dir, f"model_{name}.pt")
        scaler_path = os.path.join(save_dir, f"scaler_{name}.pkl")
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
        input_dim = ckpt["input_dim"]
        obj = cls(
            input_dim=input_dim,
            hidden_dims=tuple(ckpt["hidden_dims"]),
            dropout_rates=tuple(ckpt["dropout_rates"]),
            use_tail_head=ckpt["use_tail_head"],
            tau=ckpt["tau"],
            device=device,
        )
        obj.scaler = scaler
        hd = ckpt["hidden_dims"]
        dr = ckpt["dropout_rates"]
        obj.net = MLPBackbone(
            input_dim=input_dim,
            hidden_dims=tuple(hd) if not isinstance(hd, tuple) else hd,
            dropout_rates=tuple(dr) if not isinstance(dr, tuple) else dr,
            use_tail_head=ckpt["use_tail_head"],
            tau=float(ckpt["tau"]),
        )
        obj.net.load_state_dict(ckpt["state_dict"])
        obj.net = obj.net.to(obj._get_device())
        obj._fitted = True
        return obj


def get_mlp_model(
    input_dim: int = 13,
    hidden_dims: Tuple[int, ...] = (256, 128, 64),
    dropout_rates: Tuple[float, ...] = (0.1, 0.1, 0.05),
    use_tail_head: bool = False,
    tau: float = 0.9,
    tail_loss_weight: float = 0.2,
    epochs: int = 40,
    batch_size: int = 1024,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    pct_warmup: float = 0.1,
    use_amp: bool = True,
    random_state: Optional[int] = None,
    device: Optional[str] = None,
    **kwargs,
) -> MLPRegressor:
    """
    Return an MLP recall regressor (sklearn-like fit/predict).
    Uses StandardScaler + MLP; weighted Huber loss; optional tail auxiliary head.
    """
    return MLPRegressor(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        dropout_rates=dropout_rates,
        use_tail_head=use_tail_head,
        tau=tau,
        tail_loss_weight=tail_loss_weight,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        grad_clip=grad_clip,
        pct_warmup=pct_warmup,
        use_amp=use_amp,
        random_state=random_state,
        device=device,
        **kwargs,
    )
