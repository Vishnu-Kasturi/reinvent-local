#!/usr/bin/env python3
"""
Score one or more SMILES: pIC50, Solubility (logS), GNINA docking affinity.

Input (pick one):
  1. Edit SMILES_LIST in CONFIG below
  2. CLI:  --smiles "CCO" --smiles "c1ccccc1"
  3. File: --smiles-file molecules.smi  (one SMILES per line)
  4. Interactive: --interactive  (enter SMILES; blank line to run)

Usage:
  python Preprocess/scripts/score_entered_smiles.py --smiles "CCO"
  python Preprocess/scripts/score_entered_smiles.py --interactive
  python Preprocess/scripts/score_entered_smiles.py --smiles-file data/query.smi --out results.csv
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

RDLogger.DisableLog("rdApp.*")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS = _REPO_ROOT / "Preprocess" / "scripts"
sys.path.insert(0, str(_REPO_ROOT / "REINVENT4"))
sys.path.insert(0, str(_SCRIPTS))

from reinvent_gnina_backend import BatchCache, GninaProlifConfig  # noqa: E402

# ── CONFIG — paste SMILES here when not using CLI ─────────────────────────────
SMILES_LIST: list[str] = [
    # "CC(=O)Oc1ccccc1C(=O)O",
]
RECEPTOR = "/home/genai/navneet/iict/pdl1/docking_TL_dataset/receptor.pdb"
AUTOBOX = "/home/genai/navneet/iict/pdl1/docking_TL_dataset/ref_ligand.pdb"
GNINA = "/home/genai/Documents/gnina/gnina"
DOCKING_ROOT = _REPO_ROOT / "docking_runs"
XGB_DEVICE = "cuda:0"
RUN_DOCKING = True
# ─────────────────────────────────────────────────────────────────────────────

PIC50_MODEL = _REPO_ROOT / "Preprocess/final_acc/pd1_pdl1_pic50_final_acc_model.ubj"
PIC50_SCALER = _REPO_ROOT / "Preprocess/final_acc/pd1_pdl1_pic50_final_acc_scaler.pkl"
SOL_MODEL = _REPO_ROOT / "Preprocess/final_acc/pd1_pdl1_sol_final_acc_model.ubj"
SOL_SCALER = _REPO_ROOT / "Preprocess/final_acc/pd1_pdl1_sol_final_acc_scaler.pkl"


def _mol_from_smiles(smi: str):
    smi = str(smi).strip()
    mol = Chem.MolFromSmiles(smi)
    if mol is not None:
        return mol
    try:
        mol = Chem.MolFromSmiles(smi, sanitize=False)
        if mol is None:
            return None
        Chem.SanitizeMol(mol)
        return mol
    except Exception:
        return None


def _load_booster(path: Path, device: str) -> xgb.Booster:
    booster = xgb.Booster({"device": device})
    booster.load_model(str(path))
    return booster


def _predict_qsar(smiles: list[str], model: xgb.Booster, scaler: Path, feature_fn) -> list[float]:
    if not smiles:
        return []
    features, mask = feature_fn(smiles, str(scaler))
    if features.shape[0] == 0:
        return [np.nan] * len(smiles)
    preds = model.predict(xgb.DMatrix(features, nthread=-1))
    return [
        round(float(preds[i]), 4) if mask[i] and np.isfinite(preds[i]) else np.nan
        for i in range(len(smiles))
    ]


def _parse_smiles_file(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[str] = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "\t" in line:
            line = line.split("\t")[0].strip()
        if " " in line and not line.startswith("["):
            line = line.split()[0].strip()
        out.append(line)
    return out


def _interactive_smiles() -> list[str]:
    print("Enter SMILES (one per line). Empty line to finish:")
    rows: list[str] = []
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if not line:
            break
        rows.append(line)
    return rows


def _validate_smiles(smiles: list[str]) -> tuple[list[str], list[str]]:
    good: list[str] = []
    bad: list[str] = []
    for smi in smiles:
        if _mol_from_smiles(smi) is None:
            bad.append(smi)
        else:
            good.append(smi)
    return good, bad


def score_smiles(
    smiles_list: list[str],
    *,
    run_docking: bool,
    device: str,
) -> pd.DataFrame:
    from reinvent_plugins.components.nophyschem_features import (
        compute_features as compute_pic50_features,
    )
    from reinvent_plugins.components.pd1_pdl1_features import (
        compute_features as compute_sol_features,
    )

    good, bad = _validate_smiles(smiles_list)
    if bad:
        print(f"Skipping {len(bad)} invalid SMILES:", bad[:5])
    if not good:
        raise SystemExit("No valid SMILES to score.")

    print(f"Scoring {len(good)} molecule(s)...")
    mols = [_mol_from_smiles(s) for s in good]
    mw = [Descriptors.MolWt(m) for m in mols if m]

    print("Predicting pIC50...")
    pic50_m = _load_booster(PIC50_MODEL, device)
    pic50 = _predict_qsar(good, pic50_m, PIC50_SCALER, compute_pic50_features)

    print("Predicting Solubility (logS)...")
    sol_m = _load_booster(SOL_MODEL, device)
    sol = _predict_qsar(good, sol_m, SOL_SCALER, compute_sol_features)

    dock_aff: list[float] = [np.nan] * len(good)
    dock_reward: list[float] = [np.nan] * len(good)
    docking_ok: list[bool] = [False] * len(good)

    if run_docking:
        print("Docking (GNINA)...")
        cfg = GninaProlifConfig(
            receptor_path=RECEPTOR,
            autobox_ligand=AUTOBOX,
            gnina_executable=GNINA,
            output_root=str(DOCKING_ROOT),
            cnn_scoring="none",
            keep_outputs=True,
            tyr_residue=56,
        )
        cfg.validate()
        results = BatchCache.get_or_run(good, cfg)
        for i, r in enumerate(results):
            docking_ok[i] = bool(r.docking_ok)
            if r.docking_ok and np.isfinite(r.affinity):
                dock_aff[i] = round(float(r.affinity), 3)
                dock_reward[i] = float(r.docking_reward)

    df = pd.DataFrame(
        {
            "SMILES": good,
            "MW": mw,
            "pIC50": pic50,
            "Solubility": sol,
            "Docking_Score": dock_aff,
            "Docking_reward_tier": dock_reward,
            "docking_ok": docking_ok,
        }
    )
    return df


def _print_table(df: pd.DataFrame) -> None:
    with pd.option_context("display.max_colwidth", 80, "display.width", 200):
        print(df.to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser(description="pIC50 + Sol + GNINA for entered SMILES")
    p.add_argument("--smiles", action="append", default=[], help="One SMILES; repeat flag")
    p.add_argument("--smiles-file", type=Path, default=None)
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--out", type=Path, default=None, help="Save CSV")
    p.add_argument("--no-docking", action="store_true")
    p.add_argument("--device", default=XGB_DEVICE)
    args = p.parse_args()

    run_dock = RUN_DOCKING and not args.no_docking
    smiles: list[str] = []

    if args.smiles:
        smiles.extend(args.smiles)
    if args.smiles_file:
        path = args.smiles_file.expanduser().resolve()
        if not path.is_file():
            path = (_REPO_ROOT / path).resolve()
        smiles.extend(_parse_smiles_file(path))
    if args.interactive:
        smiles.extend(_interactive_smiles())
    if not smiles:
        smiles = list(SMILES_LIST)

    if not smiles:
        raise SystemExit(
            "No SMILES. Use --smiles, --smiles-file, --interactive, or set SMILES_LIST in CONFIG."
        )

    df = score_smiles(smiles, run_docking=run_dock, device=args.device)
    _print_table(df)

    if args.out:
        out = args.out.expanduser().resolve()
        if not out.is_absolute():
            out = (_REPO_ROOT / out).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()