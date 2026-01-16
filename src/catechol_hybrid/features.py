from __future__ import annotations

import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler


def load_smiles_lookup(data_dir: str) -> Dict[str, str]:
    """Load solvent name → SMILES mapping from smiles_lookup.csv (if provided)."""
    path = os.path.join(data_dir, "smiles_lookup.csv")
    if not os.path.exists(path):
        return {}

    df = pd.read_csv(path)
    name_col = next((c for c in df.columns if ("solvent" in c.lower() and "name" in c.lower())), df.columns[0])
    smi_col = next((c for c in df.columns if "smiles" in c.lower()), df.columns[-1])

    out: Dict[str, str] = {}
    for _, r in df.iterrows():
        nm = str(r[name_col]).strip()
        sm = str(r[smi_col]).strip()
        if nm and sm and sm.lower() != "nan":
            out[nm] = sm
    return out


def _fit_svd(mat: np.ndarray, n_components: int, seed: int) -> np.ndarray | None:
    """Safe TruncatedSVD: never requests too many components."""
    n_samples, n_feats = mat.shape
    k = min(n_components, n_samples - 1, n_feats - 1)
    if k < 2:
        return None
    svd = TruncatedSVD(n_components=k, random_state=seed)
    return svd.fit_transform(mat.astype(np.float32)).astype(np.float32)


def _p_fraction(p_raw: np.ndarray) -> np.ndarray:
    """Convert solvent B percentage to [0,1] fraction."""
    p = p_raw.astype(np.float32)
    if np.nanmax(p) > 1.5:
        p = p / 100.0
    return np.clip(p, 0.0, 1.0)


def kinetics_features(df: pd.DataFrame) -> np.ndarray:
    """Physics-inspired scalar features."""
    t = pd.to_numeric(df["Residence Time"], errors="coerce").fillna(0.0).values.astype(np.float32)
    tc = pd.to_numeric(df["Temperature"], errors="coerce").fillna(0.0).values.astype(np.float32)
    tk = tc + 273.15
    invt = 1000.0 / np.maximum(tk, 1.0)
    ln_t = np.log(np.maximum(t, 1e-6))
    inter = invt * ln_t
    return np.stack([t, tc, invt, ln_t, inter], axis=1).astype(np.float32)


def build_single_X(df: pd.DataFrame, solv_vec: np.ndarray, name_to_row: Dict[str, int]) -> np.ndarray:
    sol_col = "SOLVENT NAME" if "SOLVENT NAME" in df.columns else "SOLVENT A NAME"
    kin = kinetics_features(df)
    sol = df[sol_col].astype(str).values
    s = np.stack([solv_vec[name_to_row.get(x, 0)] for x in sol], axis=0)
    return np.concatenate([kin, s], axis=1).astype(np.float32)


def build_mix_X(df: pd.DataFrame, solv_vec: np.ndarray, name_to_row: Dict[str, int], flip: bool = False) -> np.ndarray:
    kin = kinetics_features(df)
    a = df["SOLVENT A NAME"].astype(str).values
    b = df["SOLVENT B NAME"].astype(str).values
    p_raw = pd.to_numeric(df["SolventB%"], errors="coerce").fillna(0.0).values
    p = _p_fraction(p_raw).reshape(-1, 1)

    if flip:
        a, b = b, a
        p = 1.0 - p

    va = np.stack([solv_vec[name_to_row.get(x, 0)] for x in a], axis=0)
    vb = np.stack([solv_vec[name_to_row.get(x, 0)] for x in b], axis=0)
    mix = (1.0 - p) * va + p * vb
    return np.concatenate([kin, p, mix], axis=1).astype(np.float32)


def augment_swap(X: pd.DataFrame, Y: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Augment mixtures by swapping solvents (A,B,p) → (B,A,1-p)."""
    Xs = X.copy()
    Xs["SOLVENT A NAME"], Xs["SOLVENT B NAME"] = X["SOLVENT B NAME"], X["SOLVENT A NAME"]

    p_raw = pd.to_numeric(X["SolventB%"], errors="coerce").fillna(0.0).values
    p = _p_fraction(p_raw)
    Xs["SolventB%"] = (1.0 - p)

    return (
        pd.concat([X, Xs], axis=0).reset_index(drop=True),
        pd.concat([Y, Y], axis=0).reset_index(drop=True),
    )


def make_solv_vec_svd_morgan(
    solvent_index: list[str],
    spange: pd.DataFrame,
    acs: pd.DataFrame,
    frag: pd.DataFrame,
    drfp: pd.DataFrame,
    smiles_map: Dict[str, str],
    seed: int = 42,
    nbits: int = 1024,
    radius: int = 2,
    svd_dim: int = 64,
) -> np.ndarray:
    """Construct SOLV_VEC by concatenating descriptor blocks and SVD-compressed Morgan fingerprints."""
    parts = [spange.values.astype(np.float32), acs.values.astype(np.float32)]

    zf = _fit_svd(frag.values.astype(np.float32), n_components=svd_dim, seed=seed)
    zd = _fit_svd(drfp.values.astype(np.float32), n_components=svd_dim, seed=seed)
    if zf is not None:
        parts.append(zf)
    if zd is not None:
        parts.append(zd)

    # Morgan block (optional)
    try:
        from rdkit import Chem
        from rdkit.Chem import DataStructs, rdFingerprintGenerator

        X = np.zeros((len(solvent_index), nbits), dtype=np.float32)
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits)

        ok = False
        for i, name in enumerate(solvent_index):
            smi = smiles_map.get(name)
            if not smi:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            fp = gen.GetFingerprint(mol)
            arr = np.zeros((nbits,), dtype=np.float32)
            DataStructs.ConvertToNumpyArray(fp, arr)
            X[i] = arr
            ok = True

        if ok:
            zm = _fit_svd(X, n_components=svd_dim, seed=seed)
            if zm is not None:
                parts.append(zm)

    except Exception:
        pass

    V = np.concatenate(parts, axis=1).astype(np.float32)
    V = StandardScaler().fit_transform(V).astype(np.float32)
    return V
