#!/usr/bin/env python3
"""
PD1-PDL1 aqueous solubility inference (logS).

Predicted column: Solubility  (log mol/L, roughly -13 to +2 on training chemicals)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from features import compute_features

RDLogger.DisableLog("rdApp.*")

_PKG = Path(__file__).resolve().parent
_DEFAULT_MODEL = _PKG / "models" / "pd1_pdl1_sol_final_acc_model.ubj"
_DEFAULT_SCALER = _PKG / "models" / "pd1_pdl1_sol_final_acc_scaler.pkl"
# Fallback when run inside full repo without copying models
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
        raise SystemExit(f"Model not found: {m}\nSee README.md — copy files into models/")
    if not s.is_file():
        raise SystemExit(f"Scaler not found: {s}\nSee README.md")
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
) -> list[float]:
    X, mask = compute_features(smiles, str(scaler_path))
    if X.shape[0] == 0:
        return []
    booster = _load_booster(model_path, device)
    preds = booster.predict(xgb.DMatrix(X))
    out: list[float] = []
    for i in range(len(smiles)):
        if mask[i] and np.isfinite(preds[i]):
            out.append(round(float(preds[i]), 4))
        else:
            out.append(float("nan"))
    return out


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
    p = argparse.ArgumentParser(description="PD1-PDL1 solubility (logS) inference")
    p.add_argument("--smiles", action="append", default=[], help="One SMILES; repeat")
    p.add_argument("--smiles-file", type=Path, default=None)
    p.add_argument("--input", type=Path, default=None, help="CSV/TSV with SMILES column")
    p.add_argument("--output", type=Path, default=None, help="Write CSV with Solubility column")
    p.add_argument("--model", type=Path, default=None)
    p.add_argument("--scaler", type=Path, default=None)
    p.add_argument("--device", default="cpu", help="cpu or cuda:0 for XGBoost")
    args = p.parse_args()

    model_path, scaler_path = _resolve_model_paths(args.model, args.scaler)

    if args.input:
        inp = args.input.expanduser().resolve()
        if inp.suffix.lower() in (".xlsx", ".xls"):
            df = pd.read_excel(inp)
        else:
            df = pd.read_csv(inp)
        col = _find_smiles_col(df)
        smiles = df[col].astype(str).tolist()
        logS = predict_logS(smiles, model_path, scaler_path, args.device)
        df["Solubility_logS"] = logS
        out = args.output or inp.with_name(inp.stem + "_sol_predicted.csv")
        df.to_csv(out, index=False)
        print(f"Wrote {out}")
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

    logS = predict_logS(smiles, model_path, scaler_path, args.device)
    rows = []
    for smi, val in zip(smiles, logS):
        mol = Chem.MolFromSmiles(smi)
        mw = Descriptors.MolWt(mol) if mol else float("nan")
        rows.append({"SMILES": smi, "MW": mw, "Solubility_logS": val})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    if args.output:
        args.output.expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False)
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()