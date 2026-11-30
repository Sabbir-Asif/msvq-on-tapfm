# TAPFM-MSVQ on TCGA-BLCA

Fine-tunes the H-Optimus-0 pathology foundation model to predict FGFR3 mutation status from H&E whole-slide images
of TCGA-BLCA. It combines TAPFM's single-GPU task adaptation (the ViT and the MIL head trained in two graphs) with
PathVQ's multi-scale vector quantization: the classifier reads quantized patch features pooled from 1×1 to 16×16
cells with patch attention scores.

- Commands: `quickstart.md`
- Method: `TAPFM_MSVQ_SPEC.md` (spec), `resources/tapfm_msvq_math.html` (math walkthrough),
  `resources/patch_attention_score.html` (patch-score choice)
- What was built, tested and decided: `MSVQ_IMPL_PROGRESS.md`

## Pipeline

The experiment is two commands, run in this order, each over the 5 cross-validation folds:

| Command | Step (per fold) | Code | Output (in the fold's folder) |
|---|---|---|---|
| `run_pretrain_blca.sh` | Stage 0: pretrain the tokenizer (encoder, multi-scale quantizer with its codebook, decoder) and ψ on frozen ViT patch tokens of the fold's **train** slides; the codebook starts from k-means | `tapfm/pretrain_msvq.py` | `msvq/msvq_stage0.pth` |
| `run_cv_blca.sh` | Stage 1: fine-tune the ViT, tokenizer and head on the fold's train slides | `tapfm/training_tapfm.py` | `checkpoint_{tile,slide,vq}_NNN.pth` |
| `run_cv_blca.sh` | Inference: predict val and test with every saved checkpoint, pick the best on val AUC, report its test result | `tapfm/inference_blca.py` | `inference/summary.json` |

`run_cv_blca.sh` stops if a fold's `msvq_stage0.pth` is missing, then runs `aggregate_cv.py` over the folds.
Stage 0 sees only a fold's train slides, so the val set that picks the checkpoint and the test set stay held out of the tokenizer too.
`run_inference_blca.sh` redoes only the inference step, for the folds that have checkpoints (for example with
`--save_scores` for per-tile scores), and then `aggregate_cv.py`.

## Files

| Path | Contents |
|---|---|
| `tapfm/msvq.py` | ViT forward with patch scores, pooling, tokenizer, decoder, head, losses |
| `tapfm/pretrain_msvq.py` | Stage 0 |
| `tapfm/training_tapfm.py` | Stage 1 |
| `tapfm/inference_blca.py` | inference and checkpoint selection |
| `tapfm/utils_tapfm.py` | H-Optimus-0 loading, one-slide-at-a-time tile dataset, MIL loss, checkpoints, metrics |
| `tapfm/extra_transforms.py` | tile augmentations |
| `tapfm/tests/test_msvq.py` | CPU tests (spec §10) |
| `prepare_blca_data.py` | builds `BLCA/manifest_withsplits.csv` and `BLCA/tile_coords_20x.csv` |
| `make_cv_folds.py` | builds `BLCA/cv/manifest_fold{0..4}.csv` |
| `aggregate_cv.py` | per-fold test AUC, mean ± SD, pooled AUC, bootstrap CI |
| `run_pretrain_blca.sh`, `run_cv_blca.sh`, `run_inference_blca.sh` | the run scripts (Pipeline above) |

`tapfm/` started as a clone of https://github.com/pfmadaptation/tapfm (terms of use: `tapfm/license.md`). Only what
this pipeline uses is kept: the tile dataset, the class-weighted MIL loss with label smoothing, checkpointing and
the metrics. The loss's class weights and α come from the training manifest (the paper used fixed BLCA values).
The original TAPFM method (CLS features + attention aggregator) and its scripts were removed on 2026-11-30; they are
in `~/dev/TAFPM_backup_2026-11-30.tar.gz` on the Mac.

## Environment (GPU machine)

- Folder: `/run/media/iit-du/DISK_SSD_1T/TAFPM`, on a FAT32 disk. Start the scripts with `bash` (FAT32 doesn't keep
  the exec bit). Outputs go to the internal ext4 disk, `/home/iit-du/tapfm_results/`, because FAT32 caps files at
  4 GB and a ViT checkpoint is ~7 GB.
- Python: `/home/iit-du/miniconda3/envs/pathology` (torch + CUDA, timm, openslide, bitsandbytes, pandas,
  scikit-learn; pytest for the tests).
- H-Optimus-0 is downloaded from the HuggingFace hub (`bioptimus/H-optimus-0`); the machine's HF account has access.
- GPU: one RTX A4000 16 GB (the TAPFM paper used one H100 80 GB). To fit, the ViT uses 8-bit AdamW states
  (bitsandbytes; 8.8 GB → 2.2 GB) and gradient checkpointing, the allocator uses
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and each slide gives 48 tiles per step (64 ran out of memory in
  the baseline CV). These are `training_tapfm.py`'s defaults.

Copy the code from the Mac, e.g. with scp:

```bash
cd ~/dev/TAFPM
GPU=iit-du@GPU_HOST                              # the GPU machine's user@host
DEST=/run/media/iit-du/DISK_SSD_1T/TAFPM
scp README.md quickstart.md aggregate_cv.py run_pretrain_blca.sh run_cv_blca.sh run_inference_blca.sh "$GPU:$DEST/"
scp tapfm/{msvq,pretrain_msvq,training_tapfm,utils_tapfm,inference_blca}.py "$GPU:$DEST/tapfm/"
ssh "$GPU" mkdir -p "$DEST/tapfm/tests"
scp tapfm/tests/test_msvq.py "$GPU:$DEST/tapfm/tests/"
```

The baseline-era files still on the GPU machine are unused, and its old `run_training_blca.sh` no longer works
with the new code (`run_inference_blca.sh` is replaced by the copy above). To clean that copy the same way, on the
GPU machine:

```bash
cd /run/media/iit-du/DISK_SSD_1T/TAFPM
rm -rf run_training_blca.sh SETUP_NOTES.md CV_NOTES.md smoke_test \
    tapfm/inference_tapfm.py tapfm/SlideTileExtractor tapfm/README.md
```

## Data

Built by `prepare_blca_data.py` from `/run/media/iit-du/DISK_SSD_1T/pathology_image_processing`:

| Input | File | Built from |
|---|---|---|
| Splits manifest | `BLCA/manifest_withsplits.csv` | `results/labels.csv` (FGFR3), `data/*/cbioportal_*_mutations.json` (PIK3CA: any non-silent mutation) |
| Tile coordinates | `BLCA/tile_coords_20x.csv` | `results/tiles_out/*/coords.npy` + `metadata.json`, re-centered to 0.5 µm/px (20×) |
| Slides | `image/*.svs` | used as they are |

- Manifest columns: `slide_id, slide, patient_id, set, PIK3CA_Binary, FGFR3_Binary`. `slide` is the file name
  without `.svs`; `set` is train, val or test.
- 309 slides from 278 patients, split by patient and stratified 70/15/15 (seed 1634): 209 train, 51 val and 49 test
  slides. Training positives: FGFR3 28/209 (13.4 %), PIK3CA 49/209 (23.4 %).
- Coordinate columns: `slide_id, x, y, mult`. (x, y) is the level-0 top-left corner; the loader reads `224·mult`
  px at level 0 and resizes to 224 (`mult = 0.5 / native µm per px`). 1.25 M tissue tiles, at most 5000 per slide.
- Rebuild both files: `/home/iit-du/miniconda3/envs/pathology/bin/python prepare_blca_data.py`

## Cross-validation

1. `make_cv_folds.py` makes one row per patient, stratifies on the FGFR3 × PIK3CA label combination (rare
   combinations merged) and splits the patients with `StratifiedKFold(n_splits=5, shuffle=True, random_state=1634)`
   into blocks 0–4. All slides of a patient stay in one block.
2. Fold i: test = block i, val = block (i + 1) mod 5, train = the other three. That is 60/20/20, not 80 % training.
3. Each fold: Stage 0 on the fold's train slides, then 20 epochs of Stage 1 on the same slides (60 % of the data) with checkpoints at epochs 5, 10, 15 and 20. Inference predicts the val and test slides with each checkpoint (512 tiles per slide, no augmentation);
   the checkpoint with the best val AUC gives the fold's test result.
4. `aggregate_cv.py`: per-fold test AUC, mean ± SD over folds, pooled AUC and a patient-level bootstrap 95 % CI.

## Checks while the first runs go (spec §11)

- **Tests:** `41 passed` (quickstart step 1). If `test_backbone_forward_matches_timm_and_attention_reference` fails,
  the environment's timm runs the ViT forward differently from timm 1.0.31, which `msvq.py` follows: stop and report it.
- **Stage 0** (`fold<f>.stage0.log`, `fold<f>/msvq/stage0_epochs.csv`): `L_rec` and `L_align` fall over the epochs and
  nothing is `nan` (`L_vq` can go either way early on: encoder and codebook are both still moving). Code usage
  (`usage_pct`) must be at least 20 %; if it is lower, stop.
- **Stage 1** (`fold<f>.train.log`): in each `Slide i/N` line, `max mem` stays at or below 15.5 GB (if not, add
  `--k_per_gpu 40` after `run_cv_blca.sh`); no loss is `nan` or `inf`; `L_feat` and `L_att` are not 0 (they carry the
  gradient to the ViT); `scale` stays at least 1 (it starts at 1024 and halves at each fp16 overflow).
- **Inference** (`fold<f>.inference.log`): prints `Evaluating checkpoints at epochs: [5, 10, 15, 20]` and writes
  `predictions_{val,test}_epoch<NNN>.csv` and `summary.json` to `fold<f>/inference/`.
- **Fold 0:** compare with the baseline's fold 0 (test AUC 0.831). Its test set has only 8 FGFR3-positive slides of
  56, so one AUC has a standard error of about 0.09: fold 0 shows that the method trains; the five folds are the
  comparison.

## Outputs

Per fold, in `/home/iit-du/tapfm_results/blca_hopt_msvq_cv/fold<f>/`:

| File | Contents |
|---|---|
| `msvq/stage0_log.csv` | Stage 0, every 50 steps: lr, mean losses (`rec_cos` = 1 − `L_rec`), dead-code restarts |
| `msvq/stage0_epochs.csv` | Stage 0, per epoch: mean losses, `usage_pct`, code perplexity per scale |
| `msvq/msvq_stage0.pth` | the Stage-0 tokenizer (`run_pretrain_blca.sh`) Stage 1 starts from |
| `convergence.csv` | Stage 1, per epoch: losses and training-set AUC, plus `L_rec`, `L_vq`, `usage_pct` |
| `metrics_epoch_<N>.json` | Stage 1, per epoch: training-set metrics |
| `checkpoint_{tile,slide,vq}.pth` | latest checkpoints, for resuming |
| `checkpoint_{tile,slide,vq}_<NNN>.pth` | checkpoints at epochs 5, 10, 15 and 20, for inference |
| `inference/summary.json` | val and test metrics of every checkpoint, and the val-selected one |
| `inference/predictions_test_best.csv` | test predictions of the val-selected checkpoint |

Logs: `fold<f>.stage0.log`, `fold<f>.train.log` and `fold<f>.inference.log` next to the fold folders. Each fold
keeps five ~7 GB ViT checkpoints: about 35 GB per fold and 175 GB for five.

## Resuming

- Run the same command again. `run_pretrain_blca.sh` resumes Stage 0 from `msvq/msvq_stage0_last.pth` and skips folds
  whose `msvq/msvq_stage0.pth` exists; it stops with an error if resumed with different tokenizer settings.
  `run_cv_blca.sh` resumes Stage 1 from `checkpoint_{tile,slide,vq}.pth` and skips folds whose
  `inference/summary.json` exists. Both resume at the end of the last finished epoch.
- To redo a fold's Stage 1 from scratch, delete the fold's folder except `msvq/`; to redo Stage 0 too, delete all of it.

## Ablations

The spec's two ablations (§1), each in its own `CV_OUT` so its folds don't mix with the main run's. Run one job at
a time: they share the GPU.

```bash
# tile weights from TAPFM's CLS attention instead of the mean patch score (a Stage-1 setting)
CV_OUT=/home/iit-du/tapfm_results/blca_hopt_msvq_cls_cv nohup bash run_cv_blca.sh --tile_score cls > cv_msvq_cls.log 2>&1 &

# row patch score instead of the column score (Stage 0 uses it too; Stage 1 reads it from the checkpoint)
export CV_OUT=/home/iit-du/tapfm_results/blca_hopt_msvq_row_cv
bash run_pretrain_blca.sh --patch_score row && nohup bash run_cv_blca.sh > cv_msvq_row.log 2>&1 &
```

The CLS run needs a Stage 0 in its `CV_OUT`, and it is the same as the main run's: copy the main run's
`fold<f>/msvq/` folders into it first, or run `run_pretrain_blca.sh` with that `CV_OUT`.

## Baseline results (TAPFM, for comparison)

TAPFM with H-Optimus-0 on the same data and the same A4000 settings, before this work. Its outputs stay in
`/home/iit-du/tapfm_results/blca_hopt` (single split) and `/home/iit-du/tapfm_results/blca_hopt_cv` (CV).

**Single 70/15/15 split**, PIK3CA + FGFR3, 64 tiles per slide, 20 epochs (7 h 37 min), checkpoint selected on val
macro-AUC (epoch 20). Test set: 49 slides, 12 PIK3CA+, 6 FGFR3+.

| Gene | Test AUC | FPR | FNR |
|---|---|---|---|
| PIK3CA | 0.559 | 0.216 | 0.583 |
| FGFR3 | 0.942 | 0.140 | 0.000 |
| macro | 0.750 | | |

Val / test macro-AUC by checkpoint: epoch 5 0.675 / 0.634, 10 0.701 / 0.715, 15 0.700 / 0.748, 20 0.716 / 0.750.
FGFR3 matches the paper's TCGA-BLCA result (0.902 with H-Optimus-0 + TAPFM). PIK3CA stays at chance (val AUC
0.54–0.58 at every checkpoint) in this joint multi-label setup; options are a single-label PIK3CA model, hotspot
mutations only, or more tiles or patients.

**5-fold CV**, FGFR3 only, 48 tiles per slide; test AUC at the val-selected epoch:

| Fold | Selected epoch | Val AUC | Test AUC | Test pos/slides |
|---|---|---|---|---|
| 0 | 15 | 0.882 | 0.831 | 8/56 |
| 1 | 5 | 0.590 | 0.938 | 8/62 |
| 2 | 10 | 0.830 | 0.654 | 7/69 |
| 3 | 20 | 0.887 | 0.536 | 10/60 |
| 4 | 10 | 0.831 | 0.775 | 8/62 |

Mean 0.747 ± 0.156 (SD over folds); pooled AUC 0.704, bootstrap 95 % CI 0.596–0.811. For reference, the single
split's FGFR3 test AUC is 0.942 (95 % CI 0.86–1.00, 6 positives).

Caveats, which apply to TAPFM-MSVQ too:

- Stage 0 and Stage 1 train on 60 % of the patients per fold, not 80 %.
- Val sets have 7–8 positives, so checkpoint selection is noisy; val AUC did not predict test AUC.
- Train AUC reached ~0.999 in every fold (overfitting).
- The paper trains on MSKCC data and tests on TCGA-BLCA externally. This is in-cohort CV, so it is not directly
  comparable to the paper's 0.902.
- Fold 3's 10 positive slides come from 7 patients; the baseline missed all 3 patients with 2 slides each.
- Not yet checked: the FGFR3 label definition (hotspot vs any non-silent mutation).
