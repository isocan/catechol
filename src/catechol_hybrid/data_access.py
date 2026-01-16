from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class CompetitionHandles:
    """Small wrapper around the competition-provided `utils.py` functions."""

    load_data: Any
    load_features: Any
    generate_leave_one_out_splits: Any
    generate_leave_one_ramp_out_splits: Any
    INPUT_LABELS_NUMERIC: Any


def load_competition_utils(data_dir: str) -> CompetitionHandles:
    """Import the official `utils.py` shipped with the Kaggle dataset."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Missing data directory: {data_dir}")

    sys.path.insert(0, data_dir)

    try:
        from utils import (  # type: ignore
            load_data,
            load_features,
            generate_leave_one_out_splits,
            generate_leave_one_ramp_out_splits,
            INPUT_LABELS_NUMERIC,
        )
    except Exception as exc:
        raise ImportError(
            "Could not import `utils.py` from the dataset folder. "
            "Make sure `data_dir` contains the official Kaggle files."
        ) from exc

    return CompetitionHandles(
        load_data=load_data,
        load_features=load_features,
        generate_leave_one_out_splits=generate_leave_one_out_splits,
        generate_leave_one_ramp_out_splits=generate_leave_one_ramp_out_splits,
        INPUT_LABELS_NUMERIC=INPUT_LABELS_NUMERIC,
    )


def safe_numeric_table(df: pd.DataFrame) -> pd.DataFrame:
    """Force numeric dtype and fill NaNs (lookup tables can be sparse/boolean)."""
    if isinstance(df, pd.Series):
        df = df.to_frame()
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    df.index = df.index.astype(str)
    return df
