from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ModelAConfig:
    """Config for Model A."""

    weights: Tuple[float, float, float]  # (MLP, XGB, LGB)
    xgb_params: Dict
    lgb_params: Dict
    mlp_seeds: List[int] = (42, 43, 44)
    mlp_epochs: int = 600


# Best params (copied from the original notebook / submission)
BEST_SINGLE_A = ModelAConfig(
    weights=(0.70, 0.00, 0.30),
    xgb_params=dict(
        max_depth=5,
        min_child_weight=3.8842127137,
        reg_lambda=1.0773579279,
        reg_alpha=0.00143720225,
        gamma=2.1813771886e-05,
        learning_rate=0.0266657099,
        subsample=0.7603562485,
        colsample_bytree=0.8079196563,
        colsample_bynode=0.9393488148,
    ),
    lgb_params=dict(
        boosting_type="gbdt",
        max_depth=12,
        num_leaves=127,
        min_child_samples=88,
        learning_rate=0.0828209016,
        subsample=0.6218846229,
        subsample_freq=1,
        colsample_bytree=0.8817345716,
        reg_alpha=2.8415723619e-06,
        reg_lambda=0.0075349249,
        min_split_gain=0.1928334698,
        n_estimators=8000,
    ),
)

BEST_MIX_A = ModelAConfig(
    weights=(0.45, 0.55, 0.00),
    xgb_params=dict(
        max_depth=7,
        min_child_weight=15.0,
        reg_lambda=0.0,
        learning_rate=0.0675970457,
        subsample=0.7503992889,
        colsample_bytree=0.8237212405,
    ),
    lgb_params=dict(
        max_depth=3,
        num_leaves=127,
        min_child_samples=10,
        learning_rate=0.0216186252,
        subsample=0.9049904602,
        subsample_freq=1,
        colsample_bytree=0.6134552032,
        reg_alpha=2.0,
        reg_lambda=0.0,
        min_split_gain=0.1,
        boosting_type="gbdt",
        n_estimators=6000,
    ),
)

# Model B defaults
CAT_SINGLE_PARAMS = dict(
    random_seed=42,
    loss_function="MultiRMSE",
    depth=3,
    learning_rate=0.07,
    n_estimators=1050,
    l2_leaf_reg=3.5,
    bootstrap_type="Bayesian",
    bagging_temperature=0.225,
    grow_policy="SymmetricTree",
    rsm=0.75,
    verbose=False,
)

CAT_MIX_PARAMS = dict(
    random_seed=42,
    loss_function="MultiRMSE",
    depth=3,
    learning_rate=0.06,
    n_estimators=1100,
    l2_leaf_reg=2.5,
    bootstrap_type="Bayesian",
    bagging_temperature=0.25,
    grow_policy="SymmetricTree",
    rsm=0.75,
    verbose=False,
)

XGB_SK_SINGLE = dict(
    random_state=42,
    objective="reg:squarederror",
    tree_method="hist",
    subsample=0.5,
    reg_lambda=0.6,
    reg_alpha=0.0,
    n_estimators=1000,
    min_child_weight=1,
    max_depth=4,
    max_delta_step=1,
    learning_rate=0.02,
    grow_policy="depthwise",
    gamma=0.0,
    colsample_bytree=0.3,
    colsample_bylevel=0.6,
)

XGB_SK_MIX = dict(
    random_state=42,
    objective="reg:squarederror",
    tree_method="approx",
    subsample=0.5,
    reg_lambda=0.6,
    reg_alpha=0.0,
    n_estimators=1000,
    min_child_weight=1,
    max_depth=4,
    max_delta_step=1,
    learning_rate=0.02,
    grow_policy="lossguide",
    gamma=0.0,
    colsample_bytree=0.3,
    colsample_bylevel=0.6,
)
