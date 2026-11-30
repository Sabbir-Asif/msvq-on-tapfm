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

Needs the trained folds' checkpoints (`<CV_OUT>/fold<f>/checkpoint_*.pth`, `CV_OUT` defaults to
`/home/iit-du/tapfm_results/blca_hopt_msvq_cv`). For each fold it predicts val and test with every checkpoint, picks
the best on val AUC, and then runs `aggregate_cv.py`. `run_cv_blca.sh` already does this after training; use this to redo it.

```bash
bash run_inference_blca.sh                                    # all five folds
FOLDS=0 bash run_inference_blca.sh                            # one fold
FOLDS=0 bash run_inference_blca.sh --save_scores              # also per-tile scores, for heatmaps
FOLDS=0 nohup bash run_inference_blca.sh > inf_fold0.log 2>&1 &    # in the background
CV_OUT=/home/iit-du/tapfm_results/msvq_smoke bash run_inference_blca.sh   # another results folder
```

Arguments after the script name go to `tapfm/inference_blca.py`, e.g. `--k 1024` (tiles per slide, default 512),
`--sets test` (default `val test`).

Outputs, in `<CV_OUT>/fold<f>/inference/`: `summary.json` (val and test metrics of every checkpoint, and the
val-selected one), `predictions_{val,test}_epoch<NNN>.csv`, `predictions_test_best.csv`, and with `--save_scores`
`scores_{val,test}_epoch<NNN>.npz`. The log is `<CV_OUT>/fold<f>.inference.log`.
