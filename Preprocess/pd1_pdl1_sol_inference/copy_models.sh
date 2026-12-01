#!/bin/bash
# Run from pd1_pdl1_sol_inference/ after cloning the full repo
set -e
SRC="$(dirname "$0")/../final_acc"
DST="$(dirname "$0")/models"
mkdir -p "$DST"
cp -v "$SRC/pd1_pdl1_sol_final_acc_model.ubj" "$SRC/pd1_pdl1_sol_final_acc_scaler.pkl" "$DST/"
echo "Models ready in $DST"