#!/bin/bash
# =============================================================================
# SLE-DxNet Paper Pipeline — Master Driver
# =============================================================================
# Runs ALL numbered scripts in sequence to produce complete paper results.
#
# Usage:
#   chmod +x run_all.sh
#   caffeinate -s ./run_all.sh              # full run (~48-72 hrs)
#   caffeinate -s ./run_all.sh --quick      # smoke test (~30 min)
#
# Prerequisites:
#   conda activate <your-env>  (with tensorflow, optuna, sklearn, etc.)
# =============================================================================
set -euo pipefail

cd "$(dirname "$0")"

# Data source: default to the repo's data/ dir (put the two figshare CSVs there);
# override by exporting DXNET_DATA to a directory or the internal merged CSV.
export DXNET_DATA="${DXNET_DATA:-$(cd "$(dirname "$0")/../data" && pwd)}"

OUTDIR="Results_Paper_$(date +%Y%m%d_%H%M%S)"
SEEDS="42 123 456 789 2024"

# Quick mode for smoke testing
TRIALS_FLAG=""
CT_FLAG="--celltype both"
if [[ "${1:-}" == "--quick" ]]; then
    TRIALS_FLAG="--trials 2"
    CT_FLAG="--celltype without"
    echo "=== QUICK MODE (smoke test) ==="
fi

echo "============================================================"
echo "  SLE-DxNet Paper Pipeline"
echo "  Output: $OUTDIR"
echo "  Started: $(date)"
echo "============================================================"

# ---- Step 1: Binary Diagnosis ----
echo ""
echo "[1/7] Training binary diagnosis model (Group1)..."
python 01_train_diagnosis.py --outdir "$OUTDIR" $CT_FLAG $TRIALS_FLAG

# ---- Step 2: 5-Class Stratification ----
echo ""
echo "[2/7] Training 5-class stratification model (SLE5)..."
python 02_train_stratification.py --outdir "$OUTDIR" $CT_FLAG $TRIALS_FLAG

# ---- Step 3: 6-Class Unified (Supplementary) ----
echo ""
echo "[3/7] Training 6-class unified model (Group2, supplementary)..."
python 03_train_unified.py --outdir "$OUTDIR" $CT_FLAG $TRIALS_FLAG

# ---- Step 4: Ensembles ----
echo ""
echo "[4/7] Running v3 ensembles for all configs..."
python 04_ensemble.py --all-from "$OUTDIR" --outdir "$OUTDIR" --seeds $SEEDS

# ---- Step 5: ROC Analysis ----
echo ""
echo "[5/7] Computing ROC/AUC metrics..."
python 05_roc_analysis.py --results-dir "$OUTDIR"

# ---- Step 6: Biological Interpretation ----
echo ""
echo "[6/7] Generating biological interpretation figures..."
python 06_bio_interpretation.py --results-dir "$OUTDIR"

# ---- Step 7: Paper Figures ----
echo ""
echo "[7/7] Assembling publication figures..."
python 07_paper_figures.py --results-dir "$OUTDIR"

echo ""
echo "============================================================"
echo "  PIPELINE COMPLETE"
echo "  Finished: $(date)"
echo "  All results: $OUTDIR"
echo "============================================================"
