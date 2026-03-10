"""
Two-tower + fusion MLP for recall/hardness prediction.
- 13-dim input split into: Budget (5) + Distance distribution (7) + Dynamics (1).
- Each group has a small tower, then concat → fusion head → 1.
- Same interface as mlp.py: StandardScaler, weighted Huber, optional tail head, early stopping.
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


# Feature group dims: Budget 5, Distance 7, Dynamics 1 => total 13
BUDGET_DIM = 5
DIST_DIM = 7
DYN_DIM = 1
TOTAL_INPUT_DIM = BUDGET_DIM + DIST_DIM + DYN_DIM


# ---------------------------------------------------------------------------
# Network: three towers + fusion head
# ---------------------------------------------------------------------------

class MLPBackboneSep(nn.Module):
    """
    Two-tower + fusion: same semantic group → small MLP → concat → fusion → 1.
    - Budget tower:  5 → 64 → 16
    - Distance tower: 7 → 64 → 16
    - Dynamics tower: 1 → 16
    - Fusion: (16+16+16)=48 → 16 → 1; optional tail head from 16-dim.
    """

    def __init__(
        self,
        budget_dim: int = BUDGET_DIM,
        dist_dim: int = DIST_DIM,
        dyn_dim: int = DYN_DIM,
        use_tail_head: bool = False,
        tau: float = 0.9,
        act: str = "relu",
        fusion_dropout: float = 0.0,
    ):
        super().__init__()
        self.budget_dim = budget_dim
        self.dist_dim = dist_dim
        self.dyn_dim = dyn_dim
        self.use_tail_head = use_tail_head
        self.tau = tau

        act_fn = nn.ReLU(inplace=True) if act == "relu" else (nn.SiLU(inplace=True) if act == "silu" else nn.GELU())

        # Budget tower: 5 → 128 → 32
        self.budget_tower = nn.Sequential(
            nn.Linear(budget_dim, 128),
            act_fn,
            nn.Linear(128, 32),
        )
        # Distance tower: 7 → 128 → 32
        self.dist_tower = nn.Sequential(
            nn.Linear(dist_dim, 128),
            act_fn,
            nn.Linear(128, 32),
        )
        # Dynamics tower: 1 → 32
        self.dyn_tower = nn.Sequential(
            nn.Linear(dyn_dim, 32),
            act_fn,
        )
        # Fusion: 32 → 16 → 1
        fusion_layers = [
            nn.Linear(32 + 32 + 32, 32),
            act_fn,
        ]
        if fusion_dropout and fusion_dropout > 0:
            fusion_layers.append(nn.Dropout(fusion_dropout))
        self.fusion_blocks = nn.Sequential(*fusion_layers)
        self.head = nn.Linear(32, 1)
        if use_tail_head:
            self.tail_head = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, 13) => split by feature group
        b = self.budget_tower(x[:, : self.budget_dim])
        d = self.dist_tower(x[:, self.budget_dim : self.budget_dim + self.dist_dim])
        y = self.dyn_tower(x[:, self.budget_dim + self.dist_dim :])
        cat = torch.cat([b, d, y], dim=1)
        h = self.fusion_blocks(cat)
        out = self.head(h)
        if self.use_tail_head:
            tail_logits = torch.clamp(self.tail_head(h), 0.0, self.tau)
            return out, tail_logits
        return out


# ---------------------------------------------------------------------------
# Dataset & loss (same as mlp.py)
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
    loss = nn.functional.smooth_l1_loss(pred, target, reduction="none", beta=delta)
    if weight is not None:
        w = weight.expand_as(loss)
        return (loss * w).sum() / w.sum().clamp(min=1e-8)
    return loss.mean()


def weighted_bce_logits(logits, target01, weight=None, pos_weight=None):
    loss = F.binary_cross_entropy_with_logits(
        logits, target01, reduction="none", pos_weight=pos_weight
    )
    if weight is None:
        return loss.mean()
    w = weight.expand_as(loss)
    return (loss * w).sum() / w.sum().clamp(min=1e-8)


# ---------------------------------------------------------------------------
# Wrapper (sklearn-like fit/predict)
# ---------------------------------------------------------------------------

class MLPRegressorSep:
    """
    Sklearn-like wrapper for two-tower + fusion MLP.
    - 13-dim input; feature split 5+7+1 fixed (or from data).
    - Same training as mlp: StandardScaler, weighted Huber, optional tail, early stopping.
    """

    def __init__(
        self,
        budget_dim: int = BUDGET_DIM,
        dist_dim: int = DIST_DIM,
        dyn_dim: int = DYN_DIM,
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
        act: str = "relu",
        early_stopping_rounds: int = 3,
        fusion_dropout: float = 0.0,
        **kwargs,
    ):
        self.budget_dim = budget_dim
        self.dist_dim = dist_dim
        self.dyn_dim = dyn_dim
        self.input_dim = budget_dim + dist_dim + dyn_dim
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
        self.fusion_dropout = fusion_dropout

        self.scaler = StandardScaler()
        self.net: Optional[MLPBackboneSep] = None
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
    ) -> "MLPRegressorSep":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=np.float64).ravel()

        n_samples, n_features = X.shape
        if n_features != self.input_dim:
            # allow auto from data: must be 13 for 5+7+1
            if n_features == TOTAL_INPUT_DIM:
                self.budget_dim, self.dist_dim, self.dyn_dim = BUDGET_DIM, DIST_DIM, DYN_DIM
                self.input_dim = n_features
            else:
                raise ValueError(f"Expected {self.input_dim} features, got {n_features}. Sep MLP expects 13 (5+7+1).")

        seed = kwargs.get("random_state", self.random_state)
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        self.scaler.fit(X)
        X_scaled = self.scaler.transform(X).astype(np.float32)
        n_samples, _ = X_scaled.shape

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
        self.net = MLPBackboneSep(
            budget_dim=self.budget_dim,
            dist_dim=self.dist_dim,
            dyn_dim=self.dyn_dim,
            use_tail_head=self.use_tail_head,
            tau=self.tau,
            act=self.act,
            fusion_dropout=self.fusion_dropout,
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
        n_steps_total = len(loader) * self.epochs
        if device.type == "cpu":
            import warnings
            warnings.warn("MLP is on CPU; training will be slow. Use GPU if available.")
        print(f"  MLP-Sep: {n_samples} samples, {self.epochs} epochs, batch_size={batch_size_actual} -> {n_steps_total} steps on {device}")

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
                print(f"  MLP-Sep epoch {epoch + 1}/{self.epochs}")
            for xb, yb, wb in loader:
                xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
                optimizer.zero_grad(set_to_none=True)

                if scaler_amp is not None:
                    with torch.amp.autocast("cuda"):
                        loss = self._loss_for_batch(xb, yb, wb)
                    scaler_amp.scale(loss).backward()
                    scaler_amp.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip)
                    scaler_amp.step(optimizer)
                    scaler_amp.update()
                else:
                    loss = self._loss_for_batch(xb, yb, wb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip)
                    optimizer.step()
                scheduler.step()

            self.net.eval()
            val_loss_sum = 0.0
            val_n = 0
            with torch.no_grad():
                for xb, yb, wb in val_loader:
                    xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
                    loss = self._loss_for_batch(xb, yb, wb)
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
                print(f"  MLP-Sep early stop at epoch {epoch + 1}, best val loss {best_val_loss:.6f}")
                break
            self.net.train()

        if best_state_dict is not None:
            self.net.load_state_dict(best_state_dict)
            self.net = self.net.to(device)

        self._fitted = True
        return self

    def _loss_for_batch(self, xb: torch.Tensor, yb: torch.Tensor, wb: torch.Tensor) -> torch.Tensor:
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
            return main_loss + self.tail_loss_weight * aux_loss
        return main_loss

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted or self.net is None:
            raise RuntimeError("MLPRegressorSep not fitted")
        X = np.asarray(X, dtype=np.float64)
        X_scaled = self.scaler.transform(X).astype(np.float32)
        device = self._get_device()
        self.net.eval()
        bs = self.batch_size
        preds = np.empty((X_scaled.shape[0],), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, X_scaled.shape[0], bs):
                xb = torch.from_numpy(X_scaled[i : i + bs]).to(device)
                out = self.net(xb)
                recall_logit = out[0] if self.use_tail_head else out
                pred = torch.sigmoid(recall_logit).squeeze(-1).cpu().numpy().astype(np.float32)
                preds[i : i + bs] = pred
        return np.clip(preds, 0.0, 1.0).astype(np.float64)

    def save_artifacts(self, save_dir: str, name: str = "mlp_sep") -> None:
        if not self._fitted or self.net is None:
            raise RuntimeError("MLPRegressorSep not fitted")
        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, f"model_{name}.pt")
        scaler_path = os.path.join(save_dir, f"scaler_{name}.pkl")
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "budget_dim": self.budget_dim,
                "dist_dim": self.dist_dim,
                "dyn_dim": self.dyn_dim,
                "use_tail_head": self.use_tail_head,
                "tau": self.tau,
            },
            model_path,
        )
        with open(scaler_path, "wb") as f:
            pickle.dump(self.scaler, f)

    @classmethod
    def load_artifacts(cls, save_dir: str, name: str = "mlp_sep", device: Optional[str] = None) -> "MLPRegressorSep":
        model_path = os.path.join(save_dir, f"model_{name}.pt")
        scaler_path = os.path.join(save_dir, f"scaler_{name}.pkl")
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
        obj = cls(
            budget_dim=int(ckpt["budget_dim"]),
            dist_dim=int(ckpt["dist_dim"]),
            dyn_dim=int(ckpt["dyn_dim"]),
            use_tail_head=ckpt["use_tail_head"],
            tau=float(ckpt["tau"]),
            device=device,
        )
        obj.scaler = scaler
        obj.net = MLPBackboneSep(
            budget_dim=obj.budget_dim,
            dist_dim=obj.dist_dim,
            dyn_dim=obj.dyn_dim,
            use_tail_head=ckpt["use_tail_head"],
            tau=float(ckpt["tau"]),
        )
        obj.net.load_state_dict(ckpt["state_dict"])
        obj.net = obj.net.to(obj._get_device())
        obj._fitted = True
        return obj


def get_mlp_sep_model(
    budget_dim: int = BUDGET_DIM,
    dist_dim: int = DIST_DIM,
    dyn_dim: int = DYN_DIM,
    use_tail_head: bool = True,
    tau: float = 0.9,
    tail_loss_weight: float = 0.2,
    epochs: int = 80,
    batch_size: int = 1024,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    pct_warmup: float = 0.1,
    use_amp: bool = True,
    random_state: Optional[int] = None,
    device: Optional[str] = None,
    early_stopping_rounds: int = 3,
    fusion_dropout: float = 0.0,
    **kwargs,
) -> MLPRegressorSep:
    """Return a two-tower + fusion MLP regressor (sklearn-like)."""
    return MLPRegressorSep(
        budget_dim=budget_dim,
        dist_dim=dist_dim,
        dyn_dim=dyn_dim,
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
        early_stopping_rounds=early_stopping_rounds,
        fusion_dropout=fusion_dropout,
        **kwargs,
    )
