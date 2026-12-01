# PD1–PDL1 solubility inference (logS)

Standalone package to predict **aqueous solubility (log S)** for small molecules using the PD1–PDL1 **final_acc** XGBoost model (scaffold-stratified test **R² ≈ 0.78**).

No REINVENT or GNINA required — only RDKit + XGBoost.

## What you get

| Output | Meaning |
|--------|---------|
| `Solubility_logS` | Predicted log₁₀ solubility (mol/L); training labels roughly **−13.2 to +2.1** |

Higher logS → more soluble.

## Folder layout

```
pd1_pdl1_sol_inference/
  README.md
  requirements.txt
  infer_sol.py          # ONE script: 2427-dim features + XGBoost logS
  features.py           # thin re-export (optional; use infer_sol.py only)
  copy_models.sh        # optional: copy weights from parent repo
  models/               # put .ubj + .pkl here when shipping standalone
  examples/example_smiles.smi
```

## Install

```bash
cd pd1_pdl1_sol_inference
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Full dependency list (`requirements.txt`):

```
numpy>=1.23,<3
pandas>=1.5,<3
scikit-learn>=1.2,<2
xgboost>=2.0,<4
rdkit>=2023.3.1
openpyxl>=3.1.0
```

Conda alternative:

```bash
conda create -n pd1_sol python=3.10 rdkit xgboost pandas scikit-learn openpyxl -c conda-forge
conda activate pd1_sol
pip install -r requirements.txt
```

## Model files (required for standalone zip)

Copy into `models/`:

- `pd1_pdl1_sol_final_acc_model.ubj` (~8 MB)
- `pd1_pdl1_sol_final_acc_scaler.pkl`

From the full **reinvent-local** tree:

```bash
bash copy_models.sh
```

If you only share this folder, include those two files in `models/` before zipping.

## Usage

**Single SMILES**

```bash
python infer_sol.py --smiles "CC(=O)Oc1ccccc1C(=O)O"
```

**Several SMILES**

```bash
python infer_sol.py --smiles "CCO" --smiles "c1ccccc1"
```

**`.smi` file**

```bash
python infer_sol.py --smiles-file examples/example_smiles.smi
```

**CSV / Excel table** (must have `SMILES`, `smiles`, or `canonical_smiles`)

```bash
python infer_sol.py --input molecules.csv --output molecules_with_sol.csv
```

**Save feature matrix (n × 2427) optional**

```bash
python infer_sol.py --smiles "CCO" --save-features my_features.npy
```

**GPU XGBoost (optional)**

```bash
python infer_sol.py --smiles-file examples/example_smiles.smi --device cuda:0
```

**Interactive** (type SMILES, empty line to predict)

```bash
python infer_sol.py
```

## Invalid SMILES

Invalid strings get `Solubility_logS = NaN` in batch/CSV mode; they are still listed in the output.

## Model details

- **Features (2427):** 200 RDKit 2D + 2048 ECFP4 + 167 MACCS + 12 physchem (same as training).
- **Artifacts:** XGBoost `.ubj` + `StandardScaler` `.pkl` on continuous columns.
- **See also:** `../final_acc/pd1_pdl1_sol_final_acc_summary.json` for metrics.

## Shipping this folder to someone else

1. Run `copy_models.sh` (or manually copy the two files into `models/`).
2. Zip `pd1_pdl1_sol_inference/` (include `models/*.ubj` and `*.pkl`).
3. Recipient: install per **Install**, then **Usage** — no access to the rest of the repo needed.

## Related (full repo only)

- REINVENT component: `REINVENT4/reinvent_plugins/components/comp_pd1_pdl1_sol.py`
- pIC50 + sol + docking: `Preprocess/scripts/infer_dock.py`