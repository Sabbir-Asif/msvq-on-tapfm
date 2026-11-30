# TAPFM-MSVQ implementation record (spec: TAPFM_MSVQ_SPEC.md)

Implemented 2026-11-30. The same day, at the user's request, the code was cut down to this pipeline only: the
TAPFM baseline method, its scripts and the old docs are gone. What is left is the GPU acceptance of spec §11, with
the commands in `quickstart.md` and the checks in `README.md`. Nothing is committed (`tapfm/` is still on `main`,
with the earlier uncommitted BLCA edits). The tree from before the cleanup is in
`~/dev/TAFPM_backup_2026-11-30.tar.gz`.

## Files
| File | What |
|---|---|
| `tapfm/msvq.py` | backbone forward with patch scores, pooling, `Phi`, `MSVQ`, `MSVQDecoder`, `MSVQHead`, losses, param groups, LR schedule |
| `tapfm/pretrain_msvq.py` | Stage 0 |
| `tapfm/training_tapfm.py` | Stage 1: `setup_encoder`, `setup_head`, `setup_tokenizer`, `msvq_bag_forward`, `msvq_slide_step`, `main` |
| `tapfm/inference_blca.py` | inference and checkpoint selection |
| `tapfm/utils_tapfm.py` | `get_pfm` (H-Optimus-0), `SlideSequentialDataset`, `WeightedCrossEntropyMILLoss`, `restart_from_checkpoint`, `save_checkpoints`, metrics |
| `tapfm/tests/test_msvq.py` | T1–T12 plus checks against the worked examples in `resources/tapfm_msvq_math.html` §2, §3, §5, §10 (41 tests) |
| `run_pretrain_blca.sh` | Stage 0 for the 5 folds, on each fold's train slides; run first |
| `run_cv_blca.sh` | the experiment: 5-fold CV (Stage 1, inference, then `aggregate_cv.py`); needs each fold's Stage-0 checkpoint |
| `run_inference_blca.sh` | inference on its own for the CV folds that have checkpoints, then `aggregate_cv.py` |

## Verified here (CPU, torch 2.15, timm 1.0.31)
- `python -m pytest tapfm/tests -q`: 41 passed. T10 (TAL identity) holds for `--tile_score pyramid` and `cls`; it
  fails if the surrogate's sign is flipped to TAPFM Eq. 5's minus. The rewritten T3 check of the CLS score fails if
  the score includes the register columns.
- CPU smoke run with a tiny ViT (224 px, 16×16 grid, 4 registers) on fake slides: Stage 0 (2 epochs + resume),
  Stage 1 (2 epochs + resume, and 1 epoch with `--tile_score cls`), inference with `--save_scores`. Run before and
  after the cleanup: every log line, CSV, metrics file and per-tile score is identical. The only difference is in
  `summary.json`, which lost `pfm` and `method` and gained `targets`.
- Every command in `quickstart.md` and `README.md` was dry-run through the two run scripts with a stub interpreter:
  the arguments are parsed by the real parsers and the relative paths checked. `run_cv_blca.sh` skips finished folds
  and Stage 0 where it exists; `STAGE0_ARGS` reaches Stage 0, extra arguments reach Stage 1, and `SMOKE=1` gives each
  stage its smoke settings and skips `aggregate_cv.py`. `run_inference_blca.sh` skips folds without checkpoints and
  passes extra arguments to inference.

## Still to do on the GPU machine
`quickstart.md` steps 1–5; pass criteria in `README.md` ("Checks for the first runs").

## Rulings (decision — why — cost if wrong)
Implementation:
- No git branch or commits — commit only when asked; `main` has the user's own uncommitted edits — user commits by hand.
- The spec's `.float()` means "at least fp32" (`promote_types(dtype, float32)` or the module's dtype) — float64 tests need it; production values unchanged — none expected.
- The attention-score matmul runs with autocast disabled — under fp16 autocast a cast alone would not make it fp32 — none expected.
- k-means start with fewer vectors than C: every vector once, the rest with replacement — guarantees T9 — none expected.
- The ViT's GradScaler is `torch.amp.GradScaler('cuda', ...)` when available — `torch.cuda.amp` is deprecated — none expected.
- Stage 1 saves the patch score it actually used (after a `--patch_score` override) in `config`, so inference matches training — if wrong, inference would use the Stage-0 score.
- The per-slide Stage-1 line includes `torch.cuda.max_memory_allocated` (§11 step 3) — none.
- `stage0_log.csv` rows are means over the 50 steps since the previous row (restarts summed) — none; same columns.
- Epoch `usage_pct` and per-scale perplexity go to `stage0_epochs.csv` with the epoch loss means — one more file.
- Resuming Stage 0 with a different architecture config raises instead of mixing — none.
- Inference does not build the decoder (the spec builds it but never uses it) — none.
- The scores `.npz` also stores `slide_id`, `x`, `y` per tile (needed for heatmaps) — none.

Cleanup (user request "keep only the code our new pipeline needs"):
- MSVQ is the only method: `main()`, `encoder_forward`, `aggregator_step`, `encoder_backward`, `get_cls_attention_weights_features`, `tapfm_aggregator`, `SharedStorage`, the baseline inference path, `inference_tapfm.py`, `SlideTileExtractor/` and 13 unused helpers in `utils_tapfm.py` are removed (`get_head_info` is replaced by `model.embed_dim`) — re-running the baseline means restoring it from the backup.
- H-Optimus-0 only: no `--pfm`; `get_pfm()` loads H-Optimus-0, and `HOPT_MEAN`/`HOPT_STD` are shared by the dataset and inference — another ViT means adding back its loader and normalization.
- `--optimizer`, `--momentum`, `--drop` and `--outname` are removed (the runs used AdamW, all slides and `convergence.csv`) — none.
- Stage-1 defaults are the run settings (K 48, 8-bit AdamW, gradient checkpointing, checkpoints every 5 epochs, FGFR3), so the scripts and commands are short — a call without flags now runs the A4000 setting.
- The ViT's GradScaler is built in `setup_encoder` and saved in `checkpoint_tile.pth`; `checkpoint_vq.pth` no longer has one (spec §7.5 put it there) — Stage-1 checkpoints from before the cleanup don't resume their scaler (none exist on the GPU yet).
- `save_checkpoints` takes the tokenizer arguments as required keywords and always writes `checkpoint_vq*.pth` — none.
- Inference reads the targets from the checkpoint config; `--target_list` and `--method` are gone, and `--outdir` defaults to `<model_dir>/inference` — none.
- T3's `a_cls` reference is now the formula on timm's own attention, because TAPFM's function is gone; T13 (baseline loss and CLI defaults) is replaced by a test that pins the Stage-1 defaults — none.
- Two run scripts (user requests: "keep only those we needed", then "we need a run inference also"): `run_cv_blca.sh`, and `run_inference_blca.sh`, which redoes only inference for the CV folds that have checkpoints and then runs `aggregate_cv.py`. The single-split scripts are gone, since the CV run is the experiment. `SMOKE=1` runs the §11 smoke checks into `msvq_smoke/`: fold 0, Stage 0 on 4 slides for 3 epochs, Stage 1 on 10 slides for 1 epoch with a checkpoint, inference on 3 val + 3 test slides, no `aggregate_cv.py` — a single-split run now means calling the three Python scripts by hand.
- Result folders keep `msvq` in their names, so they never collide with the baseline results (`blca_hopt`, `blca_hopt_cv`) — none.
- `run_cv_blca.sh` takes `STAGE0_ARGS` for Stage-0 options (the row ablation) — none.
- `aggregate_cv.py` defaults to the MSVQ CV folder; the baseline needs `--cv_dir .../blca_hopt_cv` — none.
- `SETUP_NOTES.md`, `CV_NOTES.md` and `tapfm/README.md` are merged into `README.md`; `cv_run.log` and `smoke_test/` are deleted (both in the backup) — none.

## Deferred minors
- `msvq_slide_step` could free the head/tokenizer graph before the ViT backward (~50–100 MB at the peak).
- Stage 0's training dataset uses seed 1634 (dataset default) whatever `--seed` is.
- The last ViT block is not checkpointed (spec §5.2); if K=48 runs out of memory, checkpointing it is an option besides K=40.
- The CLS-score ablation repeats Stage 0, which equals the main run's; `README.md` says how to reuse the main run's.
- Stage 0 split out (user request): `run_pretrain_blca.sh` runs it for the five folds on each fold's **train** slides only (val and test never used; train + val was tried first and dropped: val picks the Stage-1 checkpoint, so the tokenizer should not have seen it); `run_cv_blca.sh` now runs only Stage 1 and inference and stops if a fold's `msvq_stage0.pth` is missing. `STAGE0_ARGS` is gone (extra arguments go to the script's Python call) — none.
- Smoke and debug code removed (user request): `SMOKE=1`, `--max_slides` in `pretrain_msvq.py`, `training_tapfm.py` and `inference_blca.py`, and the README "Checks" smoke settings. The two dry-run and CPU smoke results above (before this change) are history — none.
