#!/usr/bin/env python3
"""
Batch GNINA docking from a CSV (SMILES column).

Per row: RDKit 3D embed → .mol → obabel → .sdf → gnina → mol{N}_out.sdf + mol{N}_log.txt

Usage (positional, same as legacy script):
  python Preprocess/scripts/dock_csv_gnina.py dock_dataset.csv /path/to/output_dir/

With flags:
  python Preprocess/scripts/dock_csv_gnina.py --input scores.csv --out-dir run5/docking/
  python Preprocess/scripts/dock_csv_gnina.py --input scores.csv --out-dir run5/docking/ --start 0 --end 50
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, RDLogger

RDLogger.DisableLog("rdApp.*")

_REPO_ROOT = Path(__file__).resolve().parents[2]

# ── CONFIG ───────────────────────────────────────────────────────────────────
INPUT_CSV = _REPO_ROOT / "results/scored_all.csv"
OUTPUT_DIR = _REPO_ROOT / "run5/docking"
SMILES_COL = "SMILES"
GNINA = os.path.expanduser("~/Documents/gnina/gnina")
RECEPTOR = "/home/genai/navneet/iict/pdl1/docking_TL_dataset/receptor.pdb"
AUTOBOX = "/home/genai/navneet/iict/pdl1/docking_TL_dataset/ref_ligand.pdb"
START_INDEX = None  # None = 0
END_INDEX = None  # None = all rows
# ─────────────────────────────────────────────────────────────────────────────


def _ensure_slash(path: str) -> str:
    return path if path.endswith(os.sep) else path + os.sep


def _find_smiles_col(df: pd.DataFrame, preferred: str) -> str:
    if preferred in df.columns:
        return preferred
    lower = {str(c).lower(): c for c in df.columns}
    for name in ("SMILES", "smiles", "canonical_smiles"):
        if name.lower() in lower:
            return lower[name.lower()]
    raise SystemExit(f"No SMILES column. Columns: {list(df.columns)}")


def generate_complex_structure(
    smiles: str,
    molcount: int,
    output_path: str,
    *,
    gnina: str,
    receptor: str,
    autobox: str,
) -> bool:
    fname = f"mol{molcount}"
    print(f"[{molcount}] SMILES: {smiles}")

    rdkitmol = Chem.MolFromSmiles(str(smiles))
    if rdkitmol is None:
        print("  invalid SMILES — skip")
        return False

    mol2 = Chem.AddHs(rdkitmol)
    if AllChem.EmbedMolecule(mol2, randomSeed=0xF00D) != 0:
        print("  embed failed — skip")
        return False
    try:
        AllChem.MMFFOptimizeMolecule(mol2)
    except Exception:
        pass

    mol_path = output_path + fname + ".mol"
    with open(mol_path, "w", encoding="utf-8") as fh:
        fh.write(Chem.MolToMolBlock(mol2))

    sdf_path = output_path + fname + ".sdf"
    obabel = subprocess.run(
        ["obabel", "-imol", mol_path, "-osdf", "-O", sdf_path],
        capture_output=True,
        text=True,
    )
    if obabel.returncode != 0:
        print("  obabel failed:", obabel.stderr or obabel.stdout)
        return False

    out_sdf = output_path + fname + "_out.sdf"
    log_path = output_path + fname + "_log.txt"
    cmd = [
        gnina,
        "-r",
        receptor,
        "--ligand",
        sdf_path,
        "--autobox_ligand",
        autobox,
        "--cnn_scoring",
        "none",
        "--out",
        out_sdf,
        "--log",
        log_path,
    ]
    print(" ", " ".join(cmd))
    ret = subprocess.call(cmd)
    if ret != 0:
        print(f"  gnina exit {ret}")
        return False
    print(f"  log -> {log_path}")
    return True


def run_batch(
    input_csv: Path,
    output_dir: Path,
    *,
    smiles_col: str,
    gnina: str,
    receptor: str,
    autobox: str,
    start: int | None,
    end: int | None,
) -> None:
    if not input_csv.is_file():
        raise SystemExit(f"Input not found: {input_csv}")
    if not Path(gnina).is_file():
        raise SystemExit(f"gnina not found: {gnina}")
    if not Path(receptor).is_file():
        raise SystemExit(f"receptor not found: {receptor}")
    if not Path(autobox).is_file():
        raise SystemExit(f"autobox ligand not found: {autobox}")

    output_dir.mkdir(parents=True, exist_ok=True)
    out_prefix = _ensure_slash(str(output_dir))

    df = pd.read_csv(input_csv)
    col = _find_smiles_col(df, smiles_col)
    print(f"Loaded {len(df)} rows from {input_csv} (column {col!r})")

    i0 = start if start is not None else 0
    i1 = end if end is not None else len(df)

    ok = fail = 0
    for index in range(i0, min(i1, len(df))):
        smiles = df[col].iloc[index]
        if pd.isna(smiles) or not str(smiles).strip():
            fail += 1
            continue
        if generate_complex_structure(
            str(smiles).strip(),
            index,
            out_prefix,
            gnina=gnina,
            receptor=receptor,
            autobox=autobox,
        ):
            ok += 1
        else:
            fail += 1

    print(f"\nDone. success={ok} failed/skipped={fail} output={output_dir}")


def main() -> None:
    p = argparse.ArgumentParser(
        description="CSV SMILES → obabel SDF → GNINA (legacy batch)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python Preprocess/scripts/dock_csv_gnina.py data.csv ./run5/docking/
  python Preprocess/scripts/dock_csv_gnina.py --input data.csv --out-dir ./run5/docking/
  python Preprocess/scripts/dock_csv_gnina.py data.csv ./out/ --start 0 --end 100
        """,
    )
    p.add_argument("dock_dataset", nargs="?", type=Path, default=None, help="Input CSV")
    p.add_argument("output_path", nargs="?", type=Path, default=None, help="Output directory")
    p.add_argument("--input", type=Path, default=None, help="CSV (alias for positional)")
    p.add_argument("--out-dir", type=Path, default=None, help="Output dir (alias)")
    p.add_argument("--smiles-col", default=SMILES_COL)
    p.add_argument("--gnina", default=GNINA)
    p.add_argument("--receptor", default=RECEPTOR)
    p.add_argument("--autobox", default=AUTOBOX)
    p.add_argument("--start", type=int, default=None)
    p.add_argument("--end", type=int, default=None)
    args = p.parse_args()

    inp = args.input or args.dock_dataset or INPUT_CSV
    out = args.out_dir or args.output_path or OUTPUT_DIR
    if not inp.is_absolute():
        inp = (_REPO_ROOT / inp).resolve()
    if not out.is_absolute():
        out = (_REPO_ROOT / out).resolve()

    start = args.start if args.start is not None else START_INDEX
    end = args.end if args.end is not None else END_INDEX

    run_batch(
        inp,
        out,
        smiles_col=args.smiles_col,
        gnina=os.path.expanduser(args.gnina),
        receptor=args.receptor,
        autobox=args.autobox,
        start=start,
        end=end,
    )


if __name__ == "__main__":
    main()