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

## 2. Stage 0: pretrain the codebook (tokenizer), all five folds

Run this first. Each fold pretrains its own tokenizer (encoder, multi-scale codebook, decoder) and ψ on the fold's
train slides (60 % of the slides); its val and test slides are never used. The codebook starts from k-means.

```bash
nohup bash run_pretrain_blca.sh > pretrain_msvq.log 2>&1 &
FOLDS=0 bash run_pretrain_blca.sh        # one fold only
```

Output per fold: `<CV_OUT>/fold<f>/msvq/msvq_stage0.pth`. A finished fold is skipped when you run it again, and an
interrupted one resumes. Check `stage0_epochs.csv`: `usage_pct` of at least 20 % and no `nan`.

## 3. Stage 1 and test inference, all five folds (after step 2 has finished)

Per fold: train on the train slides with the Stage-0 tokenizer, pick the checkpoint with the best val AUC, and
predict the test slides with it. The script stops with an error if a fold's `msvq_stage0.pth` is missing.

```bash
nohup bash run_cv_blca.sh > cv_msvq.log 2>&1 &
FOLDS=0 nohup bash run_cv_blca.sh > cv_msvq_fold0.log 2>&1 &     # one fold only
```

If `max mem` in the training lines goes above 15.5 GB, add `--k_per_gpu 40` after `run_cv_blca.sh`
(`bash run_cv_blca.sh --k_per_gpu 40`).

## 4. Compare with the TAPFM baseline

```bash
$PY aggregate_cv.py                                                     # TAPFM-MSVQ
$PY aggregate_cv.py --cv_dir /home/iit-du/tapfm_results/blca_hopt_cv    # TAPFM baseline
```

## 5. Inference on its own (optional)

Needs the trained folds' checkpoints (`<CV_OUT>/fold<f>/checkpoint_*.pth`, `CV_OUT` defaults to
`/home/iit-du/tapfm_results/blca_hopt_msvq_cv`). For each fold it predicts val and test with every checkpoint, picks
the best on val AUC, and then runs `aggregate_cv.py`. `run_cv_blca.sh` already does this after training; use this to redo it.

```bash
bash run_inference_blca.sh                                    # all five folds
FOLDS=0 bash run_inference_blca.sh                            # one fold
FOLDS=0 bash run_inference_blca.sh --save_scores              # also per-tile scores, for heatmaps
FOLDS=0 nohup bash run_inference_blca.sh > inf_fold0.log 2>&1 &    # in the background
CV_OUT=/home/iit-du/tapfm_results/other_run bash run_inference_blca.sh    # another results folder
```

Arguments after the script name go to `tapfm/inference_blca.py`, e.g. `--k 1024` (tiles per slide, default 512),
`--sets test` (default `val test`).

Outputs, in `<CV_OUT>/fold<f>/inference/`: `summary.json` (val and test metrics of every checkpoint, and the
val-selected one), `predictions_{val,test}_epoch<NNN>.csv`, `predictions_test_best.csv`, and with `--save_scores`
`scores_{val,test}_epoch<NNN>.npz`. The log is `<CV_OUT>/fold<f>.inference.log`.
