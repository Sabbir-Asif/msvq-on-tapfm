# Quickstart

Commands for the TAPFM-MSVQ experiment. Run them on the GPU machine, one job at a time, after copying the code
there (`README.md`, Environment). What to check after each step, and the baseline numbers: `README.md`.

```bash
cd /run/media/iit-du/DISK_SSD_1T/TAFPM
PY=/home/iit-du/miniconda3/envs/pathology/bin/python
```

## 1. Tests

```bash
$PY -m pip install pytest            # if it is missing
$PY -m pytest tapfm/tests -q         # 41 passed
```

## 2. Smoke run (fold 0, a few slides)

```bash
SMOKE=1 bash run_cv_blca.sh
```

If `max mem` in the training lines goes above 15.5 GB, run it again with `--k_per_gpu 40` after `run_cv_blca.sh`,
and use that flag in the steps below too. After checking the output, delete it:

```bash
rm -rf /home/iit-du/tapfm_results/msvq_smoke
```

## 3. Fold 0

```bash
FOLDS=0 nohup bash run_cv_blca.sh > cv_msvq_fold0.log 2>&1 &
```

## 4. All five folds (after fold 0 has finished; it is skipped)

```bash
nohup bash run_cv_blca.sh > cv_msvq.log 2>&1 &
```

## 5. Compare with the TAPFM baseline

```bash
$PY aggregate_cv.py                                                     # TAPFM-MSVQ
$PY aggregate_cv.py --cv_dir /home/iit-du/tapfm_results/blca_hopt_cv    # TAPFM baseline
```

## 6. Inference on its own (optional)

Redoes only the inference step of the trained folds, e.g. with per-tile scores for heatmaps:

```bash
bash run_inference_blca.sh --save_scores         # FOLDS=0 for one fold
```
