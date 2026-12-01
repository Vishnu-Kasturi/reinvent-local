#!/usr/bin/env python3
"""
Alias entry point for property scoring (pIC50, Sol, Dock, Tyr).

Edit CONFIG below, then run:
  python Preprocess/scripts/prop_calculator.py
"""

from __future__ import annotations

from pathlib import Path

import score_smiles_pic50_sol_dock_tyr as core

_REPO_ROOT = Path(__file__).resolve().parents[2]

# ── Override CONFIG (optional) ────────────────────────────────────────────────
core.INPUT_PATH = _REPO_ROOT / "data/sowmya/Selected_mols_filtered.xlsx"
core.OUTPUT_PATH = None
core.CALC_PIC50 = True
core.CALC_SOL = True
core.CALC_DOCK = True
core.CALC_TYR = False
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    core.main()