# Catechol Benchmark Hackathon — Hybrid Ensemble (26th / 227)

This repository contains the code for my **Kaggle submission** to the **Catechol Benchmark Hackathon (NeurIPS 2025 DnB)**.

**Final leaderboard:** **26th / 227**  
**Goal:** predict **3 reaction yields** from reaction conditions and solvent identity (single solvent or binary mixture).

---

## Problem summary (competition setup)

The benchmark models **solvent effects** under **transient flow conditions**.
You are given:

- **Temperature (°C)**
- **Residence time**
- **Solvent**: either a **single solvent** or a **binary mixture** (*Solvent A*, *Solvent B*, % of Solvent B)

and you predict **three yield targets**:

- `target_1`: yield of starting material
- `target_2`: yield of product 1
- `target_3`: yield of product 2

The evaluation uses two generalization regimes:

- **Single-solvent**: *leave-one-solvent-out* CV splits
- **Mixtures**: *leave-one-ramp-out* CV splits

---

## Method overview

This solution is a **hybrid ensemble** combining two complementary models.

### Model A — Morgan-SVD solvent embedding + (MLP / XGBoost / LightGBM)

**Features**
- Kinetics features: `t`, `T`, `1000/T(K)`, `log(t)`, and interaction `(1000/T)*log(t)`
- Solvent vector `SOLV_VEC` built from lookup tables:
  - SPANGE descriptors
  - ACS PCA descriptors
  - DRFP and Fragprints compressed with **TruncatedSVD**
  - **Morgan fingerprints (RDKit)** compressed with **TruncatedSVD**

**Models**
- MLP (PyTorch)
- XGBoost (native `xgb.train`, 3 independent targets)
- LightGBM (3 independent targets)
- weighted blend: `(MLP, XGB, LGB)`

### Model B — Correlation-filtered solvent descriptor table + (CatBoost / XGBRegressor)

- Builds a solvent descriptor table from (SPANGE + ACS + DRFP + Fragprints)
- Removes constant columns and correlated columns (|corr| > 0.90)
- Trains:
  - CatBoost `MultiRMSE`
  - XGBRegressor (sklearn API)
- Blends CatBoost vs XGB *per target*

### Final hybrid

`P_final = wA * P_modelA + (1 - wA) * P_modelB`

For mixture data, we additionally use **swap symmetry TTA**:
(A,B,p) and (B,A,1-p) averaged at inference.

---

## Running the code

### 1) Install

```bash
pip install -r requirements.txt
```

### 2) Put Kaggle data in `data/`

This repo **does not ship Kaggle data files**.
Download the official dataset and place it like:

```
data/catechol-benchmark-hackathon/
  utils.py
  catechol_full_data_yields.csv
  catechol_single_solvent_yields.csv
  smiles_lookup.csv
  spange_descriptors_lookup.csv
  fragprints_lookup.csv
  drfps_catechol_lookup.csv
  acs_pca_descriptors_lookup.csv
```

### 3) Generate `submission.csv`

```bash
python -m catechol_hybrid.run_full_cv \
  --data-dir data/catechol-benchmark-hackathon \
  --out submission.csv
```

The produced file contains:
`id, task, fold, row, target_1, target_2, target_3`

---

## Repro notes

- The code imports competition utilities (`utils.py`) from the dataset folder.
- RDKit is optional. If it is not available, the Morgan block will be skipped.

---

## Citation

If you use this repository, please cite it via `CITATION.cff`.

## License

MIT License.
