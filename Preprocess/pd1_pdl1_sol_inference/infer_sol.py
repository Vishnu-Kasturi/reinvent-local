#!/usr/bin/env python3
"""
PD1–PDL1 solubility: feature calculation (2427-dim) + XGBoost logS in ONE file.

Usage:
  python infer_sol.py --smiles "CCO"
  python infer_sol.py --input mols.csv --output mols_sol.csv
  python infer_sol.py --smiles "CCO" --save-features features.npy
"""

from __future__ import annotations

import argparse
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, MACCSkeys, QED, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# ═══════════════════════════════════════════════════════════════════════════════
# Feature pipeline (2427 dims — must match training)
# ═══════════════════════════════════════════════════════════════════════════════

_RDKIT_EXCLUDE = {
    "Ipc",
    "BCUT2D_MWHI", "BCUT2D_MWLOW",
    "BCUT2D_CHGHI", "BCUT2D_CHGLO",
    "BCUT2D_LOGPHI", "BCUT2D_LOGPLOW",
    "BCUT2D_MRHI", "BCUT2D_MRLOW",
}
_RDKIT_DESC_LIST = [
    (name, fn)
    for name, fn in Descriptors.descList
    if name not in _RDKIT_EXCLUDE
][:200]

ECFP4_NBITS = 2048
ECFP4_RADIUS = 2
MACCS_NBITS = 167
PHYSCHEM_DIM = 12
EXPECTED_FEATURE_DIM = 200 + ECFP4_NBITS + MACCS_NBITS + PHYSCHEM_DIM


def _rdkit_descriptors(mol) -> np.ndarray:
    vals = []
    for _, fn in _RDKIT_DESC_LIST:
        try:
            v = fn(mol)
            vals.append(0.0 if (v is None or math.isnan(v) or math.isinf(v)) else float(v))
        except Exception:
            vals.append(0.0)
    return np.array(vals, dtype=np.float32)


def _ecfp4(mol) -> np.ndarray:
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, ECFP4_RADIUS, nBits=ECFP4_NBITS)
    return np.array(fp, dtype=np.float32)


def _maccs(mol) -> np.ndarray:
    return np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)


def _physchem(mol) -> np.ndarray:
    try:
        qed_val = QED.qed(mol)
    except Exception:
        qed_val = 0.0
    vals = [
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        rdMolDescriptors.CalcNumHBD(mol),
        rdMolDescriptors.CalcNumHBA(mol),
        rdMolDescriptors.CalcTPSA(mol),
        rdMolDescriptors.CalcNumRotatableBonds(mol),
        rdMolDescriptors.CalcNumRings(mol),
        rdMolDescriptors.CalcNumAromaticRings(mol),
        mol.GetNumHeavyAtoms(),
        rdMolDescriptors.CalcFractionCSP3(mol),
        len(Chem.FindMolChiralCenters(mol, includeUnassigned=True)),
        qed_val,
    ]
    return np.array(vals, dtype=np.float32)


def compute_features(
    smiles_list: list[str], scaler_path: str
) -> tuple[np.ndarray, list[bool]]:
    """Build (n, 2427) matrix; apply scaler; return valid_mask per SMILES."""
    if not smiles_list:
        return np.zeros((0, EXPECTED_FEATURE_DIM), dtype=np.float32), []

    valid_mask: list[bool] = []
    rdkit_list, ecfp4_list, maccs_list, phys_list = [], [], [], []

    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi)) if pd.notna(smi) else None
        if mol is None:
            valid_mask.append(False)
            rdkit_list.append(np.zeros(200, dtype=np.float32))
            ecfp4_list.append(np.zeros(ECFP4_NBITS, dtype=np.float32))
            maccs_list.append(np.zeros(MACCS_NBITS, dtype=np.float32))
            phys_list.append(np.zeros(PHYSCHEM_DIM, dtype=np.float32))
            continue
        valid_mask.append(True)
        rdkit_list.append(_rdkit_descriptors(mol))
        ecfp4_list.append(_ecfp4(mol))
        maccs_list.append(_maccs(mol))
        phys_list.append(_physchem(mol))

    X = np.concatenate(
        [np.stack(rdkit_list), np.stack(ecfp4_list), np.stack(maccs_list), np.stack(phys_list)],
        axis=1,
    )

    if scaler_path and Path(scaler_path).is_file():
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        n_feat = scaler.mean_.shape[0] if hasattr(scaler, "mean_") else 200
        if n_feat == 200:
            X[:, :200] = scaler.transform(X[:, :200]).astype(np.float32)
        else:
            cont_idx = list(range(200)) + list(
                range(200 + ECFP4_NBITS + MACCS_NBITS, EXPECTED_FEATURE_DIM)
            )
            X[:, cont_idx] = scaler.transform(X[:, cont_idx]).astype(np.float32)

    for i, ok in enumerate(valid_mask):
        if not ok:
            X[i] = 0.0
    return X, valid_mask


# ═══════════════════════════════════════════════════════════════════════════════
# Inference
# ═══════════════════════════════════════════════════════════════════════════════

_PKG = Path(__file__).resolve().parent
_DEFAULT_MODEL = _PKG / "models" / "pd1_pdl1_sol_final_acc_model.ubj"
_DEFAULT_SCALER = _PKG / "models" / "pd1_pdl1_sol_final_acc_scaler.pkl"
_REPO_MODEL = _PKG.parent / "final_acc" / "pd1_pdl1_sol_final_acc_model.ubj"
_REPO_SCALER = _PKG.parent / "final_acc" / "pd1_pdl1_sol_final_acc_scaler.pkl"

SMILES_ALIASES = ("SMILES", "smiles", "canonical_smiles", "Structure")


def _resolve_model_paths(model: Path | None, scaler: Path | None) -> tuple[Path, Path]:
    m = model or _DEFAULT_MODEL
    s = scaler or _DEFAULT_SCALER
    if not m.is_file() and _REPO_MODEL.is_file():
        m = _REPO_MODEL
    if not s.is_file() and _REPO_SCALER.is_file():
        s = _REPO_SCALER
    if not m.is_file():
        raise SystemExit(f"Model not found: {m}\nSee README — copy into models/")
    if not s.is_file():
        raise SystemExit(f"Scaler not found: {s}")
    return m, s


def _load_booster(path: Path, device: str) -> xgb.Booster:
    booster = xgb.Booster({"device": device})
    booster.load_model(str(path))
    return booster


def predict_logS(
    smiles: list[str],
    model_path: Path,
    scaler_path: Path,
    device: str = "cpu",
) -> tuple[list[float], np.ndarray, list[bool]]:
    X, mask = compute_features(smiles, str(scaler_path))
    if X.shape[0] == 0:
        return [], X, mask
    preds = _load_booster(model_path, device).predict(xgb.DMatrix(X))
    logS: list[float] = []
    for i in range(len(smiles)):
        if mask[i] and np.isfinite(preds[i]):
            logS.append(round(float(preds[i]), 4))
        else:
            logS.append(float("nan"))
    return logS, X, mask


def _read_smiles_file(path: Path) -> list[str]:
    return [
        ln.strip().split()[0]
        for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]


def _find_smiles_col(df: pd.DataFrame) -> str:
    for name in SMILES_ALIASES:
        if name in df.columns:
            return name
    lower = {str(c).lower(): c for c in df.columns}
    for name in SMILES_ALIASES:
        if name.lower() in lower:
            return lower[name.lower()]
    raise SystemExit(f"No SMILES column. Columns: {list(df.columns)}")


def main() -> None:
    p = argparse.ArgumentParser(description="PD1-PDL1 sol: features + logS (single script)")
    p.add_argument("--smiles", action="append", default=[])
    p.add_argument("--smiles-file", type=Path, default=None)
    p.add_argument("--input", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--save-features", type=Path, default=None, help="Save (n,2427) .npy")
    p.add_argument("--model", type=Path, default=None)
    p.add_argument("--scaler", type=Path, default=None)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    model_path, scaler_path = _resolve_model_paths(args.model, args.scaler)

    def _finish(smiles: list[str], df: pd.DataFrame | None) -> None:
        logS, X, mask = predict_logS(smiles, model_path, scaler_path, args.device)
        if args.save_features and X.size:
            np.save(args.save_features, X)
            print(f"Features {X.shape} -> {args.save_features}")

        if df is not None:
            df["Solubility_logS"] = logS
            df["features_valid"] = mask
            out = args.output or args.input.with_name(args.input.stem + "_sol_predicted.csv")
            df.to_csv(out, index=False)
            print(f"Wrote {out}")
            return

        rows = []
        for smi, val, ok in zip(smiles, logS, mask):
            mol = Chem.MolFromSmiles(smi) if ok else None
            mw = Descriptors.MolWt(mol) if mol else float("nan")
            rows.append({"SMILES": smi, "MW": mw, "features_valid": ok, "Solubility_logS": val})
        out_df = pd.DataFrame(rows)
        print(out_df.to_string(index=False))
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            out_df.to_csv(args.output, index=False)
            print(f"\nWrote {args.output}")

    if args.input:
        inp = args.input.expanduser().resolve()
        if inp.suffix.lower() in (".xlsx", ".xls"):
            table = pd.read_excel(inp)
        else:
            table = pd.read_csv(inp)
        col = _find_smiles_col(table)
        _finish(table[col].astype(str).tolist(), table)
        return

    smiles: list[str] = list(args.smiles)
    if args.smiles_file:
        smiles.extend(_read_smiles_file(args.smiles_file.expanduser().resolve()))
    if not smiles:
        print("Enter SMILES (blank line to run):")
        while True:
            line = sys.stdin.readline()
            if not line or not line.strip():
                break
            smiles.append(line.strip())
    if not smiles:
        raise SystemExit("No SMILES. Use --smiles, --smiles-file, or --input")
    _finish(smiles, None)


if __name__ == "__main__":
    main()