#!/usr/bin/env bash
# TAPFM-MSVQ inference on its own, for the CV folds that have checkpoints: predict each fold's val and test slides
# with every periodic checkpoint and select the best on val AUC (inference_blca.py; outputs in <fold>/inference/),
# then aggregate_cv.py over the folds. run_cv_blca.sh already does this after training; this script redoes it,
# e.g. with per-tile scores for heatmaps.
# Usage: bash run_inference_blca.sh [extra inference args]     e.g.  FOLDS=0 bash run_inference_blca.sh --save_scores
# Env: FOLDS (default "0 1 2 3 4"), TARGETS (default FGFR3_Binary, for aggregate_cv.py), CV_OUT (as in run_cv_blca.sh)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT/tapfm"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/home/iit-du/miniconda3/envs/pathology/bin/python
SLIDES=/run/media/iit-du/DISK_SSD_1T/pathology_image_processing/image
FOLDS=${FOLDS:-"0 1 2 3 4"}
TARGETS=${TARGETS:-"FGFR3_Binary"}
CV_OUT=${CV_OUT:-/home/iit-du/tapfm_results/blca_hopt_msvq_cv}

for f in $FOLDS; do
    OUT="$CV_OUT/fold$f"
    if ! ls "$OUT"/checkpoint_vq_*.pth > /dev/null 2>&1; then echo "fold $f: no checkpoints in $OUT, skipping"; continue; fi
    echo "=== fold $f: inference ==="
    "$PY" inference_blca.py --splits_csv_path "$ROOT/BLCA/cv/manifest_fold$f.csv" \
        --tile_coords_csv_path ../BLCA/tile_coords_20x.csv --slides_dir_path "$SLIDES" --model_dir "$OUT" "$@" \
        2>&1 | tee -a "$OUT.inference.log"
done

"$PY" ../aggregate_cv.py --cv_dir "$CV_OUT" --targets $TARGETS
