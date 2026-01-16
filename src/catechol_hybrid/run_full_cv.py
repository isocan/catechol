from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from catechol_hybrid.config import (
    BEST_MIX_A,
    BEST_SINGLE_A,
    CAT_MIX_PARAMS,
    CAT_SINGLE_PARAMS,
    XGB_SK_MIX,
    XGB_SK_SINGLE,
)
from catechol_hybrid.data_access import load_competition_utils, safe_numeric_table
from catechol_hybrid.features import (
    augment_swap,
    build_mix_X,
    build_single_X,
    load_smiles_lookup,
    make_solv_vec_svd_morgan,
)
from catechol_hybrid.metrics import detect_scale, mean_rmse, postprocess, y_from_unit, y_to_unit
from catechol_hybrid.model_a import (
    blend3,
    predict_lgbm_3,
    predict_mlp_ens,
    predict_xgb_3,
    train_lgbm_3,
    train_one_mlp,
    train_xgb_3,
)
from catechol_hybrid.model_b import (
    CAT_OK,
    blend_cat_xgb_per_target,
    filter_correlated_features,
    predict_fix,
    predict_xgb_sklearn_multi,
    train_catboost_multi,
    train_xgb_sklearn_multi,
)


def blend_hybrid(PA: np.ndarray, PB: np.ndarray, wA: float) -> np.ndarray:
    return wA * PA + (1.0 - wA) * PB


def build_corr_table(load_features_fn, threshold: float = 0.90) -> pd.DataFrame:
    sources = [
        ("spange_descriptors", "spange"),
        ("acs_pca_descriptors", "acs"),
        ("drfps_catechol", "drfps"),
        ("fragprints", "frag"),
    ]

    dfs = []
    for src, prefix in sources:
        df_src = load_features_fn(src).copy()
        if "SOLVENT NAME" not in df_src.columns:
            df_src = df_src.reset_index().rename(columns={"index": "SOLVENT NAME"})

        cols = [c for c in df_src.columns if c != "SOLVENT NAME"]
        df_src = df_src.rename(columns={c: f"{prefix}_{c}" for c in cols})
        df_src = df_src.set_index("SOLVENT NAME")
        dfs.append(df_src)

    tab = dfs[0]
    for d in dfs[1:]:
        tab = tab.join(d, how="inner")

    tab = tab.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    tab_f, dropped = filter_correlated_features(tab, threshold=threshold)
    print(f"[corr-table] shape={tab_f.shape} dropped={len(dropped)}")
    return tab_f


def add_numeric_features_corr(X_numeric: pd.DataFrame) -> pd.DataFrame:
    X_num = X_numeric.copy()
    if {"Temperature", "Residence Time"} <= set(X_num.columns):
        X_num["TemperatureK"] = X_num["Temperature"] + 273.15
        T = X_num["TemperatureK"]
        rt = X_num["Residence Time"]
        X_num["T_x_RT"] = T * rt
        X_num["RT_log"] = np.log(rt + 1e-6)
        X_num["T_inv"] = 1.0 / np.maximum(T, 1.0)
    return X_num


def corr_single_X(df: pd.DataFrame, solv_table: pd.DataFrame, input_numeric_cols: list[str]) -> np.ndarray:
    Xnum = add_numeric_features_corr(df[input_numeric_cols].copy())
    Xsol = solv_table.loc[df["SOLVENT NAME"].astype(str).values].values
    return np.concatenate([Xnum.values, Xsol], axis=1).astype(np.float32)


def corr_mix_X(df: pd.DataFrame, solv_table: pd.DataFrame, input_numeric_cols: list[str], flip: bool = False) -> np.ndarray:
    Xnum = add_numeric_features_corr(df[input_numeric_cols].copy())

    A = df["SOLVENT A NAME"].astype(str).values
    B = df["SOLVENT B NAME"].astype(str).values

    p_raw = pd.to_numeric(df["SolventB%"], errors="coerce").fillna(0.0).values
    p = (p_raw / 100.0) if np.nanmax(p_raw) > 1.5 else p_raw
    p = np.clip(p, 0.0, 1.0).reshape(-1, 1)

    if flip:
        A, B = B, A
        p = 1.0 - p

    VA = solv_table.loc[A].values
    VB = solv_table.loc[B].values
    mix = (1.0 - p) * VA + p * VB

    return np.concatenate([Xnum.values, p, mix], axis=1).astype(np.float32)


def fit_predict_modelA(task: str, trX, trY, teX, teY, solv_vec, name_to_row, cfg):
    lo, hi = detect_scale(trY)

    if task == "mix":
        trX2, trY2 = augment_swap(trX, trY)
        Xtr = build_mix_X(trX2, solv_vec, name_to_row, flip=False)
        Xte = build_mix_X(teX, solv_vec, name_to_row, flip=False)
        Xte_f = build_mix_X(teX, solv_vec, name_to_row, flip=True)
        Ytr = trY2.values.astype(np.float32)
        Yte = teY.values.astype(np.float32)
    else:
        Xtr = build_single_X(trX, solv_vec, name_to_row)
        Xte = build_single_X(teX, solv_vec, name_to_row)
        Xte_f = None
        Ytr = trY.values.astype(np.float32)
        Yte = teY.values.astype(np.float32)

    Yu_tr = y_to_unit(Ytr, hi)

    mlp_models = [train_one_mlp(Xtr, Yu_tr, seed=s, max_epochs=cfg.mlp_epochs) for s in cfg.mlp_seeds]
    Pm_u = predict_mlp_ens(mlp_models, Xte)

    boosters = train_xgb_3(Xtr, Yu_tr, seed=42, params=cfg.xgb_params)
    Px_u = predict_xgb_3(boosters, Xte)

    lgb_models = train_lgbm_3(Xtr, Yu_tr, seed=42, params=cfg.lgb_params)
    Pl_u = predict_lgbm_3(lgb_models, Xte)

    if task == "mix":
        Pm_u_f = predict_mlp_ens(mlp_models, Xte_f)
        Px_u_f = predict_xgb_3(boosters, Xte_f)
        Pl_u_f = predict_lgbm_3(lgb_models, Xte_f)
        Pm_u = 0.5 * (Pm_u + Pm_u_f)
        Px_u = 0.5 * (Px_u + Px_u_f)
        Pl_u = 0.5 * (Pl_u + Pl_u_f)

    Pu = blend3(Pm_u, Px_u, Pl_u, cfg.weights)
    P = postprocess(y_from_unit(Pu, hi), lo, hi)
    rmse = mean_rmse(Yte, P)
    return rmse, P


def fit_predict_modelB(task: str, trX, trY, teX, teY, solv_table, input_numeric_cols, w_cat_vec=(0.5, 0.5, 0.5), tta_swap=True):
    lo, hi = detect_scale(trY)
    Ytr = trY.values.astype(np.float32)
    Yte = teY.values.astype(np.float32)

    if task == "single":
        Xtr = corr_single_X(trX, solv_table, input_numeric_cols)
        Xte = corr_single_X(teX, solv_table, input_numeric_cols)

        if CAT_OK:
            cat = train_catboost_multi(Xtr, Ytr, CAT_SINGLE_PARAMS)
            Pc = predict_fix(cat.predict(Xte))
        else:
            Pc = np.zeros_like(Yte, dtype=np.float32)

        xgbm = train_xgb_sklearn_multi(Xtr, Ytr, XGB_SK_SINGLE)
        Px = predict_xgb_sklearn_multi(xgbm, Xte)
        P = blend_cat_xgb_per_target(Pc, Px, w_cat_vec)

    else:
        Xtr = corr_mix_X(trX, solv_table, input_numeric_cols, flip=False)
        Xte = corr_mix_X(teX, solv_table, input_numeric_cols, flip=False)
        Xte_f = corr_mix_X(teX, solv_table, input_numeric_cols, flip=True) if tta_swap else None

        if CAT_OK:
            cat = train_catboost_multi(Xtr, Ytr, CAT_MIX_PARAMS)
            Pc = predict_fix(cat.predict(Xte))
        else:
            Pc = np.zeros_like(Yte, dtype=np.float32)

        xgbm = train_xgb_sklearn_multi(Xtr, Ytr, XGB_SK_MIX)
        Px = predict_xgb_sklearn_multi(xgbm, Xte)

        if Xte_f is not None:
            Pc_f = predict_fix(cat.predict(Xte_f)) if CAT_OK else Pc
            Px_f = predict_xgb_sklearn_multi(xgbm, Xte_f)
            Pc = 0.5 * (Pc + Pc_f)
            Px = 0.5 * (Px + Px_f)

        P = blend_cat_xgb_per_target(Pc, Px, w_cat_vec)

    P = postprocess(P, lo, hi)
    rmse = mean_rmse(Yte, P)
    return rmse, P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True, help="Path to official Kaggle dataset folder")
    ap.add_argument("--out", type=str, default="submission.csv", help="Output CSV filename")
    ap.add_argument("--corr-threshold", type=float, default=0.90)
    ap.add_argument("--wA-single", type=float, default=0.10)
    ap.add_argument("--wA-mix", type=float, default=0.10)
    ap.add_argument("--wcat-single", type=str, default="0.5,0.5,0.5")
    ap.add_argument("--wcat-mix", type=str, default="0.5,0.5,0.5")
    args = ap.parse_args()

    handles = load_competition_utils(args.data_dir)

    Xs, Ys = handles.load_data("single_solvent")
    Xm, Ym = handles.load_data("full")

    single_splits = list(handles.generate_leave_one_out_splits(Xs, Ys))
    mix_splits = list(handles.generate_leave_one_ramp_out_splits(Xm, Ym))

    print("single folds:", len(single_splits), "| mix folds:", len(mix_splits))

    SPANGE = safe_numeric_table(handles.load_features("spange_descriptors"))
    FRAG = safe_numeric_table(handles.load_features("fragprints"))
    DRFP = safe_numeric_table(handles.load_features("drfps_catechol"))
    ACS = safe_numeric_table(handles.load_features("acs_pca_descriptors"))

    solvent_index = SPANGE.index.astype(str).tolist()
    name_to_row = {n: i for i, n in enumerate(solvent_index)}

    def align(tbl: pd.DataFrame) -> pd.DataFrame:
        return tbl.reindex(solvent_index).fillna(0.0)

    SPANGE_A = align(SPANGE)
    FRAG_A = align(FRAG)
    DRFP_A = align(DRFP)
    ACS_A = align(ACS)

    smiles_map = load_smiles_lookup(args.data_dir)

    print(">>> Building SOLV_VEC (Morgan-SVD) ...")
    solv_vec = make_solv_vec_svd_morgan(
        solvent_index=solvent_index,
        spange=SPANGE_A,
        acs=ACS_A,
        frag=FRAG_A,
        drfp=DRFP_A,
        smiles_map=smiles_map,
        seed=42,
    )

    print(">>> Building corr-table (Model B) ...")
    solv_table = build_corr_table(handles.load_features, threshold=args.corr_threshold)

    wcat_single = tuple(float(x) for x in args.wcat_single.split(","))
    wcat_mix = tuple(float(x) for x in args.wcat_mix.split(","))
    input_numeric_cols = list(handles.INPUT_LABELS_NUMERIC)

    rows = []

    print("\n===== FULL CV: SINGLE =====")
    for fold_idx, ((trX, trY), (teX, teY)) in enumerate(single_splits):
        _, PA = fit_predict_modelA("single", trX, trY, teX, teY, solv_vec, name_to_row, BEST_SINGLE_A)
        _, PB = fit_predict_modelB(
            "single",
            trX,
            trY,
            teX,
            teY,
            solv_table,
            input_numeric_cols,
            w_cat_vec=wcat_single,
            tta_swap=False,
        )
        P = blend_hybrid(PA, PB, args.wA_single)

        for row_idx, p in enumerate(P):
            rows.append(
                dict(
                    task=0,
                    fold=int(fold_idx),
                    row=int(row_idx),
                    target_1=float(p[0]),
                    target_2=float(p[1]),
                    target_3=float(p[2]),
                )
            )

        if (fold_idx + 1) % 4 == 0:
            rmse = mean_rmse(teY.values.astype(np.float32), P)
            print(f"[single fold {fold_idx}] RMSE={rmse:.5f}")

    print("\n===== FULL CV: MIX =====")
    for fold_idx, ((trX, trY), (teX, teY)) in enumerate(mix_splits):
        _, PA = fit_predict_modelA("mix", trX, trY, teX, teY, solv_vec, name_to_row, BEST_MIX_A)
        _, PB = fit_predict_modelB(
            "mix",
            trX,
            trY,
            teX,
            teY,
            solv_table,
            input_numeric_cols,
            w_cat_vec=wcat_mix,
            tta_swap=True,
        )
        P = blend_hybrid(PA, PB, args.wA_mix)

        for row_idx, p in enumerate(P):
            rows.append(
                dict(
                    task=1,
                    fold=int(fold_idx),
                    row=int(row_idx),
                    target_1=float(p[0]),
                    target_2=float(p[1]),
                    target_3=float(p[2]),
                )
            )

        rmse = mean_rmse(teY.values.astype(np.float32), P)
        print(f"[mix fold {fold_idx}] RMSE={rmse:.5f}")

    submission = pd.DataFrame(rows, columns=["task", "fold", "row", "target_1", "target_2", "target_3"])
    for c in ["target_1", "target_2", "target_3"]:
        submission[c] = pd.to_numeric(submission[c], errors="coerce")

    assert not submission[["target_1", "target_2", "target_3"]].isna().any().any(), "NaNs found!"

    submission.index = np.arange(len(submission), dtype=np.int64)
    submission.index.name = "id"
    submission.to_csv(args.out, index=True)

    print("\n✅ wrote:", os.path.abspath(args.out), "shape:", submission.shape)
    print(submission.head())


if __name__ == "__main__":
    main()
