#!/usr/bin/env python3
"""Deprecated: use infer_dock.py"""
from infer_dock import infer_smiles, main

__all__ = ["infer_smiles", "main", "score_smiles"]

# backwards compat
score_smiles = infer_smiles

if __name__ == "__main__":
    main()