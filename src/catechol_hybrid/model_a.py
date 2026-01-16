from __future__ import annotations

import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb
import lightgbm as lgb

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class NPDataset(Dataset):
    def __init__(self, X: np.ndarray, Y: np.ndarray | None = None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = None if Y is None else torch.tensor(Y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, i: int):
        if self.Y is None:
            return self.X[i]
        return self.X[i], self.Y[i]


class MLP(nn.Module):
    """Simple 3-output MLP."""

    def __init__(self, in_dim: int, hidden1: int = 256, hidden2: int = 128, drop: float = 0.20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(hidden1, hidden2),
            nn.BatchNorm1d(hidden2),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(hidden2, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_one_mlp(
    X: np.ndarray,
    Yu: np.ndarray,
    seed: int = 42,
    max_epochs: int = 600,
    patience: int = 60,
    lr: float = 2e-3,
) -> nn.Module:
    """Train one MLP with early stopping."""
    seed_everything(seed)

    Xtr, Xva, Ytr, Yva = train_test_split(X, Yu, test_size=0.15, random_state=seed, shuffle=True)

    tr = DataLoader(NPDataset(Xtr, Ytr), batch_size=256, shuffle=True)
    va = DataLoader(NPDataset(Xva, Yva), batch_size=512, shuffle=False)

    model = MLP(X.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss(beta=0.05)

    best = 1e18
    bad = 0
    best_state = None

    for _ in range(max_epochs):
        model.train()
        for xb, yb in tr:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            vloss = 0.0
            n = 0
            for xb, yb in va:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                pred = model(xb)
                vloss += loss_fn(pred, yb).item() * len(xb)
                n += len(xb)
            vloss /= max(n, 1)

        if vloss < best - 1e-6:
            best = vloss
            bad = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model


def predict_mlp_ens(models: List[nn.Module], X: np.ndarray) -> np.ndarray:
    dl = DataLoader(NPDataset(X), batch_size=2048, shuffle=False)
    P = np.zeros((len(X), 3), dtype=np.float32)

    for m in models:
        m.eval()
        out = []
        with torch.no_grad():
            for xb in dl:
                xb = xb.to(DEVICE)
                out.append(m(xb).detach().cpu().numpy())
        P += np.vstack(out)

    return P / len(models)


def sanitize_xgb_train_params(params: Dict) -> Dict:
    """Fix XGBoost `train()` int parameters (avoid max_depth=float crashes)."""
    out = dict(params)
    for k in ["max_depth", "max_leaves", "max_bin", "max_delta_step"]:
        if k in out and out[k] is not None:
            out[k] = int(round(float(out[k])))

    if "reg_lambda" in out:
        out["lambda"] = float(out.pop("reg_lambda"))
    if "reg_alpha" in out:
        out["alpha"] = float(out.pop("reg_alpha"))

    return out


def train_xgb_3(
    X: np.ndarray,
    Yu: np.ndarray,
    seed: int,
    params: Dict,
    early_stopping_rounds: int = 120,
    num_boost_round: int = 5000,
) -> List[xgb.Booster]:
    Xtr, Xva, Ytr, Yva = train_test_split(X, Yu, test_size=0.15, random_state=seed, shuffle=True)

    base = dict(
        objective="reg:squarederror",
        tree_method="hist",
        device="cuda" if torch.cuda.is_available() else "cpu",
        eval_metric="rmse",
        seed=seed,
        verbosity=0,
    )
    base.update(sanitize_xgb_train_params(params))

    boosters = []
    for k in range(3):
        dtr = xgb.DMatrix(Xtr, label=Ytr[:, k])
        dva = xgb.DMatrix(Xva, label=Yva[:, k])
        booster = xgb.train(
            params=base,
            dtrain=dtr,
            num_boost_round=int(num_boost_round),
            evals=[(dva, "val")],
            early_stopping_rounds=int(early_stopping_rounds),
            verbose_eval=False,
        )
        boosters.append(booster)

    return boosters


def predict_xgb_3(boosters: List[xgb.Booster], X: np.ndarray) -> np.ndarray:
    d = xgb.DMatrix(X)
    P = np.stack([b.predict(d, iteration_range=(0, b.best_iteration + 1)) for b in boosters], axis=1)
    return P.astype(np.float32)


def train_lgbm_3(
    X: np.ndarray,
    Yu: np.ndarray,
    seed: int,
    params: Dict,
    early_stopping_rounds: int = 120,
) -> List[lgb.LGBMRegressor]:
    Xtr, Xva, Ytr, Yva = train_test_split(X, Yu, test_size=0.15, random_state=seed, shuffle=True)

    base = dict(
        n_jobs=-1,
        random_state=seed,
        verbosity=-1,
        boosting_type=params.get("boosting_type", "gbdt"),
        n_estimators=int(params.get("n_estimators", 6000)),
    )
    if torch.cuda.is_available():
        base["device_type"] = "gpu"

    for k, v in params.items():
        if k not in ["boosting_type", "n_estimators"]:
            base[k] = v

    models = []
    for k in range(3):
        m = lgb.LGBMRegressor(**base)
        try:
            m.fit(
                Xtr,
                Ytr[:, k],
                eval_set=[(Xva, Yva[:, k])],
                eval_metric="l2",
                callbacks=[lgb.early_stopping(stopping_rounds=int(early_stopping_rounds), verbose=False)],
            )
        except Exception:
            base_cpu = dict(base)
            base_cpu.pop("device_type", None)
            m = lgb.LGBMRegressor(**base_cpu)
            m.fit(
                Xtr,
                Ytr[:, k],
                eval_set=[(Xva, Yva[:, k])],
                eval_metric="l2",
                callbacks=[lgb.early_stopping(stopping_rounds=int(early_stopping_rounds), verbose=False)],
            )
        models.append(m)

    return models


def predict_lgbm_3(models: List[lgb.LGBMRegressor], X: np.ndarray) -> np.ndarray:
    return np.stack([m.predict(X) for m in models], axis=1).astype(np.float32)


def blend3(Pm: np.ndarray, Px: np.ndarray, Pl: np.ndarray, w: Tuple[float, float, float]) -> np.ndarray:
    """Weighted average of (MLP, XGB, LGB)."""
    a, b, c = w
    s = a + b + c
    if s <= 0:
        return Px
    a, b, c = a / s, b / s, c / s
    return a * Pm + b * Px + c * Pl
