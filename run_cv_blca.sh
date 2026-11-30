#!/usr/bin/env bash
# TAPFM-MSVQ on TCGA-BLCA (FGFR3): 5-fold patient-grouped cross-validation, Stage 1 + inference.
# Run run_pretrain_blca.sh first: it makes <fold>/msvq/msvq_stage0.pth (Stage 0, the pretrained tokenizer).
# Per fold: Stage 1 (training_tapfm.py, trained on the fold's train slides) then inference_blca.py (checkpoint picked
# on the val slides' AUC, its test AUC reported); at the end aggregate_cv.py. (run_inference_blca.sh redoes only inference.)
# Usage: bash run_cv_blca.sh [extra Stage-1 args]       e.g.  FOLDS="0 1" bash run_cv_blca.sh --k_per_gpu 40
# Env: FOLDS (default "0 1 2 3 4"), TARGETS (default FGFR3_Binary), CV_OUT (output root, same as run_pretrain_blca.sh)
# Re-running resumes: finished folds (inference/summary.json present) are skipped, an interrupted Stage 1 resumes.
# Outputs go to the internal ext4 disk: the data disk is FAT32 (4 GB file limit) and a ViT checkpoint is ~7 GB.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT/tapfm"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/home/iit-du/miniconda3/envs/pathology/bin/python
SLIDES=/run/media/iit-du/DISK_SSD_1T/pathology_image_processing/image
RESULTS=/home/iit-du/tapfm_results
TARGETS=${TARGETS:-"FGFR3_Binary"}
FOLDS=${FOLDS:-"0 1 2 3 4"}
CV_OUT=${CV_OUT:-$RESULTS/blca_hopt_msvq_cv}
DATA=(--tile_coords_csv_path ../BLCA/tile_coords_20x.csv --slides_dir_path "$SLIDES")

"$PY" ../make_cv_folds.py

for f in $FOLDS; do
    OUT="$CV_OUT/fold$f"
    MAN="$ROOT/BLCA/cv/manifest_fold$f.csv"
    if [ -f "$OUT/inference/summary.json" ]; then echo "fold $f done, skipping"; continue; fi
    if [ ! -f "$OUT/msvq/msvq_stage0.pth" ]; then
        echo "fold $f: $OUT/msvq/msvq_stage0.pth is missing; run 'bash run_pretrain_blca.sh' first" >&2; exit 1
    fi
    mkdir -p "$OUT"
    echo "=== fold $f: stage 1 (training) ==="
    "$PY" training_tapfm.py --target_list $TARGETS --splits_csv_path "$MAN" "${DATA[@]}" --outdir "$OUT" \
        --msvq_ckpt "$OUT/msvq/msvq_stage0.pth" "$@" 2>&1 | tee -a "$OUT.train.log"
    echo "=== fold $f: inference ==="
    "$PY" inference_blca.py --splits_csv_path "$MAN" "${DATA[@]}" --model_dir "$OUT" \
        2>&1 | tee -a "$OUT.inference.log"
done

"$PY" ../aggregate_cv.py --cv_dir "$CV_OUT" --targets $TARGETS
