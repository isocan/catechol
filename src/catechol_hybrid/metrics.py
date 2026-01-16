from __future__ import annotations

import numpy as np
import pandas as pd


def detect_scale(y_df: pd.DataFrame) -> tuple[float, float]:
    """Infer whether targets are in [0,1] or [0,100]."""
    ymax = float(np.nanmax(y_df.values))
    return (0.0, 100.0) if ymax > 1.5 else (0.0, 1.0)


def y_to_unit(y: np.ndarray, hi: float) -> np.ndarray:
    return (y / hi).astype(np.float32)


def y_from_unit(y_u: np.ndarray, hi: float) -> np.ndarray:
    return (y_u * hi).astype(np.float32)


def postprocess(p: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(p, lo, hi)


def mean_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean RMSE across the 3 targets."""
    rmses = []
    for k in range(3):
        rm = np.sqrt(((y_pred[:, k] - y_true[:, k]) ** 2).mean())
        rmses.append(rm)
    return float(np.mean(rmses))
