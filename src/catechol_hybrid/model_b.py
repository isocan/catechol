from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from xgboost import XGBRegressor

try:
    from catboost import CatBoostRegressor

    CAT_OK = True
except Exception:
    CAT_OK = False


def feature_priority(name: str) -> int:
    if name.startswith("spange_"):
        return 5
    if name.startswith("acs_"):
        return 4
    if name.startswith("drfps_"):
        return 3
    if name.startswith("frag_"):
        return 2
    return 0


def filter_correlated_features(df: pd.DataFrame, threshold: float = 0.90):
    """Drop constant + highly correlated features with a priority rule."""
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] == 0:
        return df, []

    std = numeric_df.std(axis=0)
    constant_cols = std[std == 0].index.tolist()
    if constant_cols:
        numeric_df = numeric_df.drop(columns=constant_cols)

    corr = numeric_df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).fillna(0.0)
    cols = upper.columns.tolist()

    to_drop = set()
    for i, ci in enumerate(cols):
        for j in range(i + 1, len(cols)):
            cj = cols[j]
            if upper.iloc[i, j] > threshold:
                if ci in to_drop or cj in to_drop:
                    continue
                pi, pj = feature_priority(ci), feature_priority(cj)
                if pi > pj:
                    drop = cj
                elif pj > pi:
                    drop = ci
                else:
                    idx_i = df.columns.get_loc(ci)
                    idx_j = df.columns.get_loc(cj)
                    drop = ci if idx_i > idx_j else cj
                to_drop.add(drop)

    all_to_drop = list(set(constant_cols).union(to_drop))
    return df.drop(columns=all_to_drop, errors="ignore"), all_to_drop


def predict_fix(P: np.ndarray) -> np.ndarray:
    """Clip negatives; normalize rows (heuristic)."""
    P = np.asarray(P, dtype=np.float32)
    if P.ndim == 1:
        P = P.reshape(-1, 1)
    P = np.clip(P, 0.0, None)
    if P.shape[1] > 1:
        s = P.sum(axis=1, keepdims=True)
        P = P / np.maximum(s, 1.0)
    return P


def train_catboost_multi(X: np.ndarray, Y: np.ndarray, params: dict):
    m = CatBoostRegressor(**params)
    m.fit(X, Y)
    return m


def train_xgb_sklearn_multi(X: np.ndarray, Y: np.ndarray, params: dict) -> List[XGBRegressor]:
    p = dict(params)
    for k in ["max_depth", "n_estimators", "max_delta_step"]:
        if k in p:
            p[k] = int(round(float(p[k])))

    models = []
    for t in range(Y.shape[1]):
        m = XGBRegressor(**p)
        m.fit(X, Y[:, t])
        models.append(m)
    return models


def predict_xgb_sklearn_multi(models: List[XGBRegressor], X: np.ndarray) -> np.ndarray:
    out = np.column_stack([m.predict(X) for m in models]).astype(np.float32)
    return predict_fix(out)


def blend_cat_xgb_per_target(Pc: np.ndarray, Px: np.ndarray, w_cat_vec: Tuple[float, float, float]) -> np.ndarray:
    w = np.array(w_cat_vec, dtype=np.float32).reshape(1, -1)
    P = w * Pc + (1.0 - w) * Px
    return predict_fix(P)
