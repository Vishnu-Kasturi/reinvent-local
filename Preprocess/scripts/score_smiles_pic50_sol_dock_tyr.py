#!/usr/bin/env python3
"""
Add or fill pIC50, Solubility, GNINA dock, Tyr pi-stacking on a SMILES table.

For each property:
  - If an input column exists (aliases below) → copy values, do NOT recalculate
  - If missing and CALC_* is True → compute
  - If missing and CALC_* is False → leave NaN

GNINA + ProLIF runs once when docking and/or Tyr still need values.

Usage:
  python Preprocess/scripts/score_smiles_pic50_sol_dock_tyr.py --input mols.csv --output mols_scored.csv
  python Preprocess/scripts/score_smiles_pic50_sol_dock_tyr.py --no-calc-dock   # QSAR only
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

SMILES_ALIASES = (
    "SMILES",
    "smiles",
    "canonical_smiles",
    "input_smiles",
    "Smiles",
    "SMILE",
    "Structure",
    "structure",
    "mol",
    "Mol",
)
PIC50_ALIASES = (
    "pIC50",
    "PIC50",
    "PD1PDL1pIC50",
    "PD1PDL1pIC50_raw",
    "PD1PDL1pIC50 (raw)",
)
SOL_ALIASES = (
    "Solubility",
    "solubility",
    "logS",
    "PD1PDL1Sol",
    "PD1PDL1Sol_raw",
    "PD1PDL1Sol (raw)",
)
DOCKING_ALIASES = (
    "Docking_Score",
    "docking_score",
    "DockingAffinity_raw",
    "DockingAffinity_raw (raw)",
    "dock_gnina",
    "gnina_affinity",
    "affinity",
)
TYR_ALIASES = (
    "Tyrosine_PiStacking",
    "tyrosine_pistacking",
    "tyr_pi_stacking",
    "Tyrosine_PiStacking_count",
    "TyrInteractionCount_raw",
    "TyrInteractionCount_raw (raw)",
    "TyrInteractionReward",
)

OUT_PIC50 = "pIC50"
OUT_SOL = "Solubility"
OUT_DOCK = "Docking_Score"
OUT_TYR = "Tyrosine_PiStacking"

# ── CONFIG (defaults when CLI flags omitted) ─────────────────────────────────
INPUT_PATH = _REPO_ROOT / "data/sowmya/Selected_mols_filtered.xlsx"
OUTPUT_PATH = None  # default: <input_stem>_scored.csv

CALC_PIC50 = True
CALC_SOL = True
CALC_DOCK = True
CALC_TYR = True

RECEPTOR = "/home/genai/navneet/iict/pdl1/docking_TL_dataset/receptor.pdb"
AUTOBOX = "/home/genai/navneet/iict/pdl1/docking_TL_dataset/ref_ligand.pdb"
GNINA = "/home/genai/Documents/gnina/gnina"
DOCKING_ROOT = _REPO_ROOT / "docking_runs"
XGB_DEVICE = "cuda:0"
# ─────────────────────────────────────────────────────────────────────────────

PIC50_MODEL = _REPO_ROOT / "Preprocess/final_acc/pd1_pdl1_pic50_final_acc_model.ubj"
PIC50_SCALER = _REPO_ROOT / "Preprocess/final_acc/pd1_pdl1_pic50_final_acc_scaler.pkl"
SOL_MODEL = _REPO_ROOT / "Preprocess/final_acc/pd1_pdl1_sol_final_acc_model.ubj"
SOL_SCALER = _REPO_ROOT / "Preprocess/final_acc/pd1_pdl1_sol_final_acc_scaler.pkl"

_EXCEL_SUFFIXES = frozenset({".xlsx", ".xlsm", ".xls"})
_CSV_SUFFIXES = frozenset({".csv", ".tsv", ".txt"})


def _load_input_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in _EXCEL_SUFFIXES:
        engine = "openpyxl" if suffix in (".xlsx", ".xlsm") else None
        try:
            return pd.read_excel(path, engine=engine)
        except ImportError as exc:
            raise SystemExit("pip install openpyxl") from exc
    for encoding in ("utf-8", "utf-8-sig", "latin1", "cp1252"):
        try:
            return pd.read_csv(
                path,
                on_bad_lines="skip",
                engine="python",
                encoding=encoding,
            )
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, on_bad_lines="skip", engine="python", encoding="latin1")


def _find_col(df: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    lower = {str(c).lower(): c for c in df.columns}
    for name in names:
        if name in df.columns:
            return name
        if name.lower() in lower:
            return lower[name.lower()]
    for col in df.columns:
        cl = str(col).lower()
        for name in names:
            if name.lower() in cl:
                return col
    return None


def _find_smiles_col(df: pd.DataFrame) -> str:
    col = _find_col(df, SMILES_ALIASES)
    if col:
        return col
    raise ValueError(f"No SMILES column. Columns: {list(df.columns)}")


def _load_booster(path: Path, device: str) -> xgb.Booster:
    booster = xgb.Booster({"device": device})
    booster.load_model(str(path))
    return booster


def _mol_from_smiles(smi: str):
    mol = Chem.MolFromSmiles(str(smi).strip())
    if mol is not None:
        return mol
    try:
        mol = Chem.MolFromSmiles(str(smi).strip(), sanitize=False)
        if mol is None:
            return None
        Chem.SanitizeMol(mol)
        return mol
    except Exception:
        return None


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


def _ensure_metric_column(
    df: pd.DataFrame,
    out_name: str,
    aliases: tuple[str, ...],
    calc_enabled: bool,
) -> tuple[pd.DataFrame, bool, str]:
    """
    Returns (df, need_calculate, source_message).
    Copies existing column to out_name if found.
    """
    existing = _find_col(df, aliases)
    if existing and existing != out_name:
        if out_name not in df.columns or df[out_name].isna().all():
            df[out_name] = pd.to_numeric(df[existing], errors="coerce")
        msg = f"[SKIP] {out_name}: using column {existing!r}"
        return df, False, msg
    if existing == out_name:
        if df[out_name].notna().any():
            return df, False, f"[SKIP] {out_name}: column already present"
    if not calc_enabled:
        df[out_name] = np.nan
        return df, False, f"[OFF] {out_name}: CALC=False and no input column"

    return df, True, f"[CALC] {out_name}: will compute"


def score_table(
    df_in: pd.DataFrame,
    *,
    calc_pic50: bool,
    calc_sol: bool,
    calc_dock: bool,
    calc_tyr: bool,
    device: str,
    smiles_col: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    from reinvent_plugins.components.nophyschem_features import (
        compute_features as compute_pic50_features,
    )
    from reinvent_plugins.components.pd1_pdl1_features import (
        compute_features as compute_sol_features,
    )

    if smiles_col:
        if smiles_col not in df_in.columns:
            lower = {str(c).lower(): c for c in df_in.columns}
            smi_col = lower.get(smiles_col.lower(), smiles_col)
            if smi_col not in df_in.columns:
                raise SystemExit(f"Column {smiles_col!r} not in: {list(df_in.columns)}")
        else:
            smi_col = smiles_col
    else:
        smi_col = _find_smiles_col(df_in)
    n_in = len(df_in)
    work = df_in.copy()
    work["SMILES"] = work[smi_col].astype(str).str.strip()
    work = work[work["SMILES"].str.len() > 0]
    work = work[work["SMILES"].str.lower() != "nan"]
    raw_smiles = work["SMILES"].tolist()
    work["mol"] = work["SMILES"].apply(_mol_from_smiles)
    n_before_mol = len(work)
    invalid = work[work["mol"].isna()]
    work = work[work["mol"].notna()].copy()
    smiles_list = work["SMILES"].tolist()

    print(f"Rows: {n_in} loaded, {n_before_mol} non-empty SMILES, {len(work)} RDKit-valid")
    if invalid.shape[0]:
        sample = invalid["SMILES"].head(5).tolist()
        print(f"  First invalid SMILES ({invalid.shape[0]} total): {sample}")

    if work.empty:
        raise SystemExit(
            f"No valid RDKit SMILES (column {smi_col!r}, {n_in} input rows). "
            "Pick --smiles-col or fix structures."
        )
    work["MW"] = work["mol"].apply(Descriptors.MolWt)

    log: dict[str, str] = {}

    work, need_p, msg = _ensure_metric_column(work, OUT_PIC50, PIC50_ALIASES, calc_pic50)
    log["pic50"] = msg
    print(msg)
    work, need_s, msg = _ensure_metric_column(work, OUT_SOL, SOL_ALIASES, calc_sol)
    log["solubility"] = msg
    print(msg)
    work, need_d, msg = _ensure_metric_column(work, OUT_DOCK, DOCKING_ALIASES, calc_dock)
    log["docking"] = msg
    print(msg)
    work, need_t, msg = _ensure_metric_column(work, OUT_TYR, TYR_ALIASES, calc_tyr)
    log["tyrosine"] = msg
    print(msg)

    if need_p:
        print("Predicting pIC50...")
        model = _load_booster(PIC50_MODEL, device)
        work[OUT_PIC50] = _predict_qsar(smiles_list, model, PIC50_SCALER, compute_pic50_features)

    if need_s:
        print("Predicting Solubility...")
        model = _load_booster(SOL_MODEL, device)
        work[OUT_SOL] = _predict_qsar(smiles_list, model, SOL_SCALER, compute_sol_features)

    if need_d or need_t:
        print("Docking + Tyr (GNINA + ProLIF)...")
        dock_cfg = GninaProlifConfig(
            receptor_path=RECEPTOR,
            autobox_ligand=AUTOBOX,
            gnina_executable=GNINA,
            output_root=str(DOCKING_ROOT),
            cnn_scoring="none",
            keep_outputs=True,
            tyr_residue=56,
        )
        dock_cfg.validate()
        results = BatchCache.get_or_run(smiles_list, dock_cfg)
        if need_d:
            work[OUT_DOCK] = [
                float(r.affinity) if r.docking_ok and np.isfinite(r.affinity) else np.nan
                for r in results
            ]
        if need_t:
            work[OUT_TYR] = [
                float(r.tyr_pi_stacking_count) if r.docking_ok else np.nan for r in results
            ]

    work = work.drop(columns=["mol"], errors="ignore")
    log["calculated"] = {
        "pic50": need_p,
        "solubility": need_s,
        "docking": need_d,
        "tyrosine": need_t,
    }
    return work, log


def _parse_bool_flag(value: bool | None, default: bool) -> bool:
    return default if value is None else value


def main() -> None:
    p = argparse.ArgumentParser(
        description="Fill pIC50 / Sol / Dock / Tyr; skip if column exists"
    )
    p.add_argument("--input", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--smiles-col", type=str, default=None, help="Force SMILES column name")
    p.add_argument("--device", default=XGB_DEVICE)

    g = p.add_mutually_exclusive_group()
    g.add_argument("--calc-pic50", action="store_true", default=None)
    g.add_argument("--no-calc-pic50", action="store_true")

    g2 = p.add_mutually_exclusive_group()
    g2.add_argument("--calc-sol", action="store_true", default=None)
    g2.add_argument("--no-calc-sol", action="store_true")

    g3 = p.add_mutually_exclusive_group()
    g3.add_argument("--calc-dock", action="store_true", default=None)
    g3.add_argument("--no-calc-dock", action="store_true")

    g4 = p.add_mutually_exclusive_group()
    g4.add_argument("--calc-tyr", action="store_true", default=None)
    g4.add_argument("--no-calc-tyr", action="store_true")

    args = p.parse_args()

    def flag(calc_arg: bool | None, no_arg: bool, default: bool) -> bool:
        if no_arg:
            return False
        if calc_arg:
            return True
        return default

    calc_pic50 = flag(args.calc_pic50, args.no_calc_pic50, CALC_PIC50)
    calc_sol = flag(args.calc_sol, args.no_calc_sol, CALC_SOL)
    calc_dock = flag(args.calc_dock, args.no_calc_dock, CALC_DOCK)
    calc_tyr = flag(args.calc_tyr, args.no_calc_tyr, CALC_TYR)

    inp = (args.input or INPUT_PATH).expanduser().resolve()
    if not inp.is_absolute():
        inp = (_REPO_ROOT / inp).resolve()
    if not inp.is_file():
        raise SystemExit(f"Input not found: {inp}")

    if args.output:
        out = args.output.expanduser().resolve()
        if not out.is_absolute():
            out = (_REPO_ROOT / out).resolve()
    else:
        out = (
            Path(OUTPUT_PATH).resolve()
            if OUTPUT_PATH
            else inp.with_name(f"{inp.stem}_scored.csv")
        )

    print(f"Flags: CALC_PIC50={calc_pic50} CALC_SOL={calc_sol} CALC_DOCK={calc_dock} CALC_TYR={calc_tyr}")
    df_in = _load_input_table(inp)
    scored, _log = score_table(
        df_in,
        calc_pic50=calc_pic50,
        calc_sol=calc_sol,
        calc_dock=calc_dock,
        calc_tyr=calc_tyr,
        device=args.device,
        smiles_col=args.smiles_col,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out, index=False)
    print(f"saved -> {out} ({len(scored)} rows)")


if __name__ == "__main__":
    main()