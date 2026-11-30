#!/usr/bin/env bash
# TAPFM-MSVQ Stage 0 on TCGA-BLCA: pretrain the tokenizer (encoder, multi-scale codebook, decoder) and psi on frozen
# ViT patch tokens, once per cross-validation fold. Run this first, then run_cv_blca.sh.
# Each fold uses only its own train slides (60 % of the slides); its val and test slides are never touched, so no
# fold's tokenizer has seen its own val or test set. The codebook starts from spherical k-means (pretrain_msvq.py).
# Output per fold: <CV_OUT>/fold<f>/msvq/msvq_stage0.pth (+ stage0_log.csv, stage0_epochs.csv); log: fold<f>.stage0.log
# Usage: bash run_pretrain_blca.sh [extra Stage-0 args]       e.g.  FOLDS="0 1" bash run_pretrain_blca.sh --epochs 20
# Env: FOLDS (default "0 1 2 3 4"), CV_OUT (output root, same as run_cv_blca.sh)
# Re-running resumes: a finished fold (msvq_stage0.pth present) is skipped, an interrupted one continues.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT/tapfm"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/home/iit-du/miniconda3/envs/pathology/bin/python
SLIDES=/run/media/iit-du/DISK_SSD_1T/pathology_image_processing/image
RESULTS=/home/iit-du/tapfm_results
FOLDS=${FOLDS:-"0 1 2 3 4"}
CV_OUT=${CV_OUT:-$RESULTS/blca_hopt_msvq_cv}

"$PY" ../make_cv_folds.py

for f in $FOLDS; do
    OUT="$CV_OUT/fold$f"
    if [ -f "$OUT/msvq/msvq_stage0.pth" ]; then echo "fold $f: stage 0 done, skipping"; continue; fi
    mkdir -p "$OUT"
    echo "=== fold $f: stage 0 (tokenizer, train slides) ==="
    "$PY" pretrain_msvq.py --splits_csv_path "$ROOT/BLCA/cv/manifest_fold$f.csv" \
        --tile_coords_csv_path ../BLCA/tile_coords_20x.csv --slides_dir_path "$SLIDES" \
        --outdir "$OUT/msvq" "$@" 2>&1 | tee -a "$OUT.stage0.log"
done
