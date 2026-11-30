#!/usr/bin/env bash
# TAPFM-MSVQ on TCGA-BLCA (FGFR3): 5-fold patient-grouped cross-validation, the experiment's run script
# (run_inference_blca.sh redoes only the inference step).
# Per fold: Stage 0 (pretrain_msvq.py; skipped if <fold>/msvq/msvq_stage0.pth exists), Stage 1 (training_tapfm.py),
# then inference_blca.py (checkpoint picked on val AUC, its test AUC reported); at the end aggregate_cv.py.
# Usage: bash run_cv_blca.sh [extra Stage-1 args]       e.g.  FOLDS="0 1" bash run_cv_blca.sh --k_per_gpu 40
# Env: FOLDS (default "0 1 2 3 4"), TARGETS (default FGFR3_Binary), CV_OUT (output root),
#      STAGE0_ARGS (extra Stage-0 args, e.g. "--patch_score row"),
#      SMOKE=1: a short check of the three stages on fold 0 (4 / 10 / 3 slides) in .../msvq_smoke, which is cleared
#      first so the check can be rerun (README.md, Checks)
# Re-running resumes: finished folds (inference/summary.json present) are skipped, interrupted stages resume.
# Outputs go to the internal ext4 disk: the data disk is FAT32 (4 GB file limit) and a ViT checkpoint is ~7 GB.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT/tapfm"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/home/iit-du/miniconda3/envs/pathology/bin/python
SLIDES=/run/media/iit-du/DISK_SSD_1T/pathology_image_processing/image
RESULTS=/home/iit-du/tapfm_results
TARGETS=${TARGETS:-"FGFR3_Binary"}
PRE_ARGS=${STAGE0_ARGS:-}
TRAIN_ARGS=""
INF_ARGS=""
if [ "${SMOKE:-0}" = 1 ]; then
    FOLDS=0
    CV_OUT=$RESULTS/msvq_smoke
    rm -rf "$CV_OUT"
    PRE_ARGS="$PRE_ARGS --max_slides 4 --epochs 3"
    TRAIN_ARGS="--max_slides 10 --nepochs 1 --save_freq 1"
    INF_ARGS="--max_slides 3 --save_scores"
fi
FOLDS=${FOLDS:-"0 1 2 3 4"}
CV_OUT=${CV_OUT:-$RESULTS/blca_hopt_msvq_cv}
DATA=(--tile_coords_csv_path ../BLCA/tile_coords_20x.csv --slides_dir_path "$SLIDES")

"$PY" ../make_cv_folds.py

for f in $FOLDS; do
    OUT="$CV_OUT/fold$f"
    MAN="$ROOT/BLCA/cv/manifest_fold$f.csv"
    if [ -f "$OUT/inference/summary.json" ]; then echo "fold $f done, skipping"; continue; fi
    mkdir -p "$OUT"
    if [ ! -f "$OUT/msvq/msvq_stage0.pth" ]; then
        echo "=== fold $f: stage 0 (tokenizer) ==="
        "$PY" pretrain_msvq.py --splits_csv_path "$MAN" "${DATA[@]}" --outdir "$OUT/msvq" $PRE_ARGS \
            2>&1 | tee -a "$OUT.stage0.log"
    fi
    echo "=== fold $f: stage 1 (training) ==="
    "$PY" training_tapfm.py --target_list $TARGETS --splits_csv_path "$MAN" "${DATA[@]}" --outdir "$OUT" \
        --msvq_ckpt "$OUT/msvq/msvq_stage0.pth" $TRAIN_ARGS "$@" 2>&1 | tee -a "$OUT.train.log"
    echo "=== fold $f: inference ==="
    "$PY" inference_blca.py --splits_csv_path "$MAN" "${DATA[@]}" --model_dir "$OUT" $INF_ARGS \
        2>&1 | tee -a "$OUT.inference.log"
done

if [ "${SMOKE:-0}" != 1 ]; then
    "$PY" ../aggregate_cv.py --cv_dir "$CV_OUT" --targets $TARGETS
fi
