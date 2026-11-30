# TAPFM-MSVQ — implementation spec

> **2026-11-30, after the implementation.** At the user's request the code now keeps only this pipeline. The TAPFM
> baseline method (`--method tapfm`) was removed, so the parts of this spec about keeping it no longer apply: §0's
> "numerically identical" and "do not edit" rules, §7.6, T13, and the `--method` / `METHOD` switches in §7.1, §8 and
> §9. Other changes:
> - H-Optimus-0 is the only ViT (no `--pfm`).
> - The ViT's GradScaler is saved in `checkpoint_tile.pth`, not `checkpoint_vq.pth` (§7.5).
> - Inference reads the targets from the checkpoint.
> - The run scripts are `run_cv_blca.sh` (§9; `SMOKE=1` runs the §11 smoke checks) and `run_inference_blca.sh`
>   (inference on its own for the trained folds).
>
> Commands are in `quickstart.md`, details in `README.md`, and the record of every change in `MSVQ_IMPL_PROGRESS.md`.

Implement exactly what this file says. The math, with worked examples, is in
`resources/tapfm_msvq_math.html`. Read sections 2, 3, 5, 7, 10, 11 and 12 of it before coding. The analysis
of the patch attention score is in `resources/patch_attention_score.html`. Where this spec and the HTML disagree,
this spec wins; report the disagreement.

## 0. Scope

- Add a second training method, `--method tapfm_msvq`, to the TAPFM code in `tapfm/`. Keep `--method tapfm` (the default)
  **numerically identical** to today's behaviour.
- The method has three parts:
  1. **Stage 0**, a new script, `tapfm/pretrain_msvq.py`. It pretrains the tokenizer (encoder, multi-scale quantizer,
     decoder) and the cell embedding ψ on frozen H-Optimus-0 patch tokens, using the fold's training slides only.
  2. **Stage 1**, in `tapfm/training_tapfm.py`. This is TAPFM fine-tuning: the classifier reads multi-scale quantized
     patch features pooled with patch attention scores, the ViT is updated by the generalized TAL, and the tokenizer
     keeps training on reconstruction + VQ losses.
  3. **Inference**, in `tapfm/inference_blca.py`.
- **No new dependencies.** Use torch, timm, numpy, pandas, scikit-learn, openslide and (optionally) bitsandbytes, as
  today. pytest is needed only for the tests.
- **Where it runs.** Code is edited in this repo. Training runs on the GPU machine: Linux, 1× RTX A4000 16 GB, Python
  `/home/iit-du/miniconda3/envs/pathology/bin/python`. Slide and output paths are as in the existing `run_*.sh` scripts.
- **Do not edit:**
  - `get_cls_attention_weights_features`, `aggregator_step` and `encoder_backward` in `training_tapfm.py`, apart from
    the two flag substitutions in §7.6;
  - `tapfm_aggregator`, `WeightedCrossEntropyMILLoss` and `SlideSequentialDataset` in `utils_tapfm.py`.

## 1. Fixed decisions

| # | Topic | Decision |
|---|---|---|
| 1 | ViT | H-Optimus-0 only (`--pfm hopt`): ViT-g/14, D=1536, 40 blocks, 24 heads, 4 registers, T=261 tokens, N=256 patches on a G×G=16×16 grid. |
| 2 | Patch score | `α_{i,p} = (1/H)Σ_h (1/(N−1)) Σ_{q∈patches, q≠p} A^h[q,p]`. This is the **column** of patch p in the last block's attention, over the other patches' rows: the attention p receives from the other 255 patches. The CLS, register and self rows are skipped. `--patch_score row` (the row of patch p over the other patches' columns, `(1/(N−1)) Σ_{j∈patches, j≠p} A^h[p,j]`) must also be implemented, as an ablation. Default `col`, set in one constant `DEFAULT_PATCH_SCORE`. |
| 3 | Multi-scale scores | Average-pool α with the same pooling as the features. Within a tile, cell weight = cell's share of the tile's total score. 1×1 cell = tile score `ã_i = mean_p α_{i,p}` → TAPFM `a = softmax(minmax(ã)/τ)` across tiles. `--tile_score cls` uses TAPFM's original CLS score instead. |
| 4 | Where scores multiply | After quantization, as pooling weights. |
| 5 | Classifier input | MSVQ branch only. The CLS feature is not used by the classifier. |
| 6 | Tokenizer pretraining | Stage 0 per fold, `set == 'train'` slides only, ViT frozen. |
| 7 | Tokenizer in Stage 1 | Keeps training on `L_rec + L_vq` (lr 1e-5). It is never updated by `L_agg`, but `L_agg`'s gradient flows through it to the ViT. |

## 2. Notation and shapes

| Symbol | Meaning | Value |
|---|---|---|
| K | tiles per slide per step (`--k_per_gpu`) | 48 (fallback 40, §11) |
| T, P0, N, G | tokens per tile, prefix tokens (CLS + registers), patches, grid side | 261, 5, 256, 16 |
| D, H | ViT width, heads (head dim 64) | 1536, 24 |
| d, C | code width, codebook size | 16, 8192 |
| S, g_s, m_s | scales, grid side, cells | 5; (1,2,4,8,16); (1,4,16,64,256) |
| E | ψ width; tile descriptor width S·E | 256; 1280 |
| J | number of targets | `len(--target_list)` |

Patch p ↔ grid position (row-major): `r = p // G`, `c = p % G`, the same order as timm's `flatten(2).transpose(1,2)`.
"grid(x)" means `(B,N,C) → x.transpose(1,2).reshape(B,C,G,G)`.

## 3. dtype and device policy

- **ViT forward:** inside `torch.autocast('cuda', dtype=torch.float16, cache_enabled=False)`, as today.
- **Attention scores:** computed in fp32 (cast q and k to float before the matmul).
- **Tokenizer, decoder, head and every loss:** fp32 with autocast **disabled**
  (`with torch.autocast('cuda', enabled=False):`).
- **Detached copies:** `H_d = H.detach().float().requires_grad_(True)`; `alpha_d = alpha.detach().float().requires_grad_(True)`.
- **TAL backward:** goes through `torch.cuda.amp.GradScaler(init_scale=2.0**10, enabled=args.use_amp)`. This scaler is
  new and only used by `tapfm_msvq`. The baseline path keeps its unused scaler.

## 4. File plan

| File | Action |
|---|---|
| `tapfm/msvq.py` | **new**: backbone forward + patch scores, pooling helpers, `Phi`, `MSVQ`, `MSVQDecoder`, `MSVQHead`, losses, param groups, LR schedule |
| `tapfm/pretrain_msvq.py` | **new**: Stage 0 |
| `tapfm/tests/test_msvq.py` | **new**: tests of §10 |
| `tapfm/training_tapfm.py` | add `--method tapfm_msvq` path and flags (§7) |
| `tapfm/inference_blca.py` | add `--method tapfm_msvq` path (§8) |
| `tapfm/utils_tapfm.py` | `save_checkpoints` gains optional VQ arguments (§7.5); nothing else |
| `run_msvq_pretrain_blca.sh`, `run_training_blca_msvq.sh` | **new** run scripts (§9) |
| `run_cv_blca.sh` | `METHOD` env variable; `tapfm_msvq` runs Stage 0 per fold (§9) |

Reuse rather than rewrite:
- `utils_tapfm.get_pfm`, `get_head_info`, `SlideSequentialDataset` and its `get_dataloader()` (training transforms
  included);
- `WeightedCrossEntropyMILLoss` and the criterion setup in `setup_aggregator`;
- `get_params_groups`, `calculate_multilabel_metrics`, `convert_to_serializable`, `save_checkpoints`,
  `restart_from_checkpoint`;
- `timm.models.vision_transformer.Block` for the decoder.

## 5. `tapfm/msvq.py`

### 5.1 Constants
```python
DEFAULT_PATCH_SCORE = "col"            # decision 2; "row" also supported (ablation)
SCALES = (1, 2, 4, 8, 16)
CODE_DIM, CODEBOOK_SIZE, PSI_DIM = 16, 8192, 256
DEC_WIDTH, DEC_HEADS, DEC_DEPTH, DEC_MLP_RATIO = 768, 12, 3, 4.0
VQ_BETA, PHI_RATIO = 0.25, 0.5
```
`G` is taken from the model: `G = model.patch_embed.grid_size[0]`. Assert `G * G == N` and that every scale divides `G`.
Never hard-code 16. The tests use a tiny ViT with G=4 and scales (1, 2, 4).

### 5.2 Backbone forward with patch scores
```python
def pfm_forward_tokens_attn(model, x, ckpt: bool, score: str = DEFAULT_PATCH_SCORE,
                            want_cls_score: bool = False):
    """Returns cls (B,D), patches (B,N,D), alpha (B,N) fp32, a_cls (B,) fp32 or None."""
```
Steps. Mirror timm's `VisionTransformer.forward_features` for the **installed** timm version; test T3 enforces this.
1. `x = model.patch_embed(x); x = model._pos_embed(x); x = model.patch_drop(x); x = model.norm_pre(x)`.
2. Run `model.blocks[:-1]`: if `ckpt`, call `torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)` per block;
   otherwise call `blk(x)`. **Do not** call `model.set_grad_checkpointing` for this method.
3. `x_in = x`; `tokens = model.norm(model.blocks[-1](x_in))`; `cls = model.forward_head(tokens)`. For H-Optimus-0 this is
   `tokens[:,0]`, equal to `model(x)`. `patches = tokens[:, P0:]` with `P0 = model.num_prefix_tokens`.
4. Scores, through `_scores(block, x_in, P0, score, want_cls_score)`. Wrap it in
   `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` when `ckpt and torch.is_grad_enabled()`.
   - `y = block.norm1(x_in)`; `qkv = block.attn.qkv(y).reshape(B, T, 3, Hh, hd).permute(2, 0, 3, 1, 4)`; `q, k = qkv[0], qkv[1]`.
   - Apply `block.attn.q_norm(q)` and `block.attn.k_norm(k)` if those attributes exist (Identity for H-Optimus-0).
     `Hh = block.attn.num_heads`, `hd = D // Hh`, `scale = block.attn.scale`.
   - `logits = (q[:, :, P0:].float() @ k.float().transpose(-2, -1)) * scale` → `(B,Hh,N,T)`;
     `A = logits.softmax(-1)`; `App = A[..., P0:]` → `(B,Hh,N,N)`; `diag = App.diagonal(dim1=-2, dim2=-1)` → `(B,Hh,N)`.
   - `col` (default): `alpha = (App.sum(-2) - diag) / (N - 1)`. `row`: `alpha = (App.sum(-1) - diag) / (N - 1)`. Then `alpha = alpha.mean(1)` → `(B,N)`.
   - If `want_cls_score`: `Ac = ((q[:, :, :1].float() @ k.float().transpose(-2,-1)) * scale).softmax(-1)` → `(B,Hh,1,T)`;
     `a_cls = Ac[..., 0, P0:].mean(-1).mean(1)` → `(B,)`. This is TAPFM Eq. 1, the same number as today's
     `get_cls_attention_weights_features`.
5. When called without grad (Stage 0, inference) on more than 32 tiles, the caller splits the input into sub-batches of
   `pfm_batch` (default 32), so the `(B,24,256,261)` score tensor stays below about 0.2 GB.

### 5.3 Pooling helpers (all fp32)
```python
def grid(x, G):   # (B,N,C) -> (B,C,G,G)
def ungrid(x):    # (B,C,g,g) -> (B,g*g,C)
def pool_mean(xg, g):   # (B,C,G,G) -> (B,C,g,g); identity if g == G; else F.adaptive_avg_pool2d(xg, g)
def pool_mass(alpha, g, G):  # (B,N) -> (B,g*g) weights summing to 1:
    a = alpha.view(B,1,G,G); s = F.avg_pool2d(a, G//g) * (G//g)**2 if g < G else a
    s = s.flatten(1); return s / s.sum(-1, keepdim=True).clamp_min(1e-12)
def up(xg, G, mode="bicubic"):  # (B,C,g,g) -> (B,C,G,G); identity if g == G;
    # else F.interpolate(xg, size=(G,G), mode=mode, align_corners=False)
```

### 5.4 `Phi`
```python
class Phi(nn.Module):  # VAR's φ: (1-ρ)·h + ρ·Conv3x3(h)
    def __init__(self, d, rho=PHI_RATIO):
        conv = nn.Conv2d(d, d, 3, padding=1, bias=True)
        # identity init: weight zero except centre tap = I, bias zero  => φ(h) = h at start
```
`--phi none` replaces every `Phi` with `nn.Identity()`.

### 5.5 `MSVQ` (the tokenizer, minus the decoder)
Constructor: `MSVQ(D, d=16, C=8192, scales=SCALES, G=16, beta=0.25, phi="conv", rho=0.5, up_mode="bicubic")`.
- `enc = nn.Sequential(nn.Linear(D, D), nn.Tanh(), nn.Linear(D, d))`, with `trunc_normal_(std=.02)` weights and zero biases.
- `codebook = nn.Parameter(torch.zeros(C, d))`; buffer `initted = torch.tensor(False)`.
- `phis = nn.ModuleList([Phi(d, rho) or Identity for each scale])`.
- Buffers `usage_ema = zeros(C)` and `steps = zeros((), long)`.

`encode(H)`: `(B,N,D) → (B,N,d)`, computed as `self.enc(H.float())` with autocast off.

`quantize(F, train: bool) → dict`. This is VAR's loop (`VectorQuantizer2.forward`) with PathVQ's cosine lookup:
```python
f = grid(F, G); f_ng = f.detach(); rest = f_ng.clone(); fhat = torch.zeros_like(f); loss = 0.
parts, idx_list, pooled = [], [], []
for s, g in enumerate(self.scales):
    X = pool_mean(rest, g)                                  # (B,d,g,g)
    Xf = ungrid(X).reshape(-1, d)                           # (B*g*g, d)
    idx = self.lookup(Xf)                                   # no_grad, chunks of 4096 rows:
                                                            # argmax(normalize(Xf) @ normalize(codebook).T)
    Cs = self.codebook[idx].view(B, g, g, d).permute(0, 3, 1, 2)   # raw words, grad -> codebook
    h = self.phis[s](up(Cs, G, self.up_mode))               # (B,d,G,G)
    fhat = fhat + h
    rest = rest - h.detach()
    loss = loss + self.beta * F.mse_loss(fhat.detach(), f) + F.mse_loss(fhat, f_ng)
    parts.append(fhat); idx_list.append(idx.view(B, g * g)); pooled.append(Xf.detach())
loss = loss / len(self.scales)
if train:   # usage statistics (all scales together)
    hits = torch.bincount(torch.cat([i.flatten() for i in idx_list]), minlength=C).float()
    self.usage_ema.mul_(0.99).add_(hits, alpha=0.01); self.steps += 1
return dict(parts=parts, idx=idx_list, loss_vq=loss, pooled=pooled, rest=rest)
```
- **Straight-through.** `st_parts = [f + (p - f).detach() for p in parts]`, with `f = grid(F, G)` **not** detached.
  The classifier gets all five `st_parts`; the decoder gets `st_parts[-1]`.
- **`init_codebook_(F)`.** `F` is `(M,N,d)` encoder outputs, under `torch.no_grad()`.
  1. Build Laplacian-pyramid residuals with φ = identity and no quantization:
     `rest = grid(F)`; for each g: `X = pool_mean(rest, g)`; collect `ungrid(X).reshape(-1, d)`;
     `rest = rest - up(X, G, up_mode)`.
  2. Concatenate the vectors and subsample at most 200 000 (`torch.Generator` seeded 1634).
  3. Spherical k-means, 10 iterations:
     - start: `centers = vectors[randperm[:C]]`, sampling with replacement if there are fewer than C vectors;
     - assign: `argmax(normalize(vectors) @ normalize(centers).T)` in chunks;
     - update: each centre becomes the **plain mean of its raw members** (`index_add_` / counts). Empty clusters keep
       their previous centre.
  4. Copy the centres into `codebook` and set `initted = True`.
- **`maybe_restart_(optimizer, pooled, every=100, warmup=200, thresh=0.01)`.** Training only.
  - Act when `steps > warmup and steps % every == 0`. Then `dead = (usage_ema < thresh).nonzero()`.
  - For dead codes:
    - pick random rows of `torch.cat(pooled)`, with replacement if needed;
    - add Gaussian noise with std `1e-3 * rows.std()`;
    - write them into `codebook.data[dead]` and set `usage_ema[dead] = 1.0`;
    - if the optimizer holds state for `codebook`, zero `exp_avg[dead]` and `exp_avg_sq[dead]`.
  - Return the number of restarted codes.

### 5.6 `MSVQDecoder`
```python
class MSVQDecoder(nn.Module):   # PathVQ App. A.3 + BEiT v2 VQ-KD decoder blocks
    def __init__(self, d=16, D=1536, N=256, width=768, heads=12, depth=3, mlp_ratio=4.0):
        self.in_proj = nn.Linear(d, width)
        self.pos_embed = nn.Parameter(torch.zeros(1, N, width)); trunc_normal_(self.pos_embed, std=.02)
        self.blocks = nn.ModuleList([timm.models.vision_transformer.Block(
            dim=width, num_heads=heads, mlp_ratio=mlp_ratio, qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6)) for _ in range(depth)])
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.out_proj = nn.Linear(width, D)
    def forward(self, fhat_st):        # (B,d,G,G) -> (B,N,D)
        x = self.in_proj(ungrid(fhat_st)) + self.pos_embed
        for b in self.blocks: x = b(x)
        return self.out_proj(self.norm(x))
```
- Initialisation: `nn.Linear` weights `trunc_normal_(std=.02)`, zero biases; LayerNorm weight 1, bias 0.
- Pass only the keyword arguments shown to `Block`, so it works across timm versions.
- `rec_loss(O, H) = (1 - F.cosine_similarity(O, H.detach().float(), dim=-1)).mean()`.

### 5.7 `MSVQHead` (θ_head)
```python
class MSVQHead(nn.Module):
    def __init__(self, d=16, E=256, scales=SCALES, G=16, n_classes=1):
        self.psi = nn.Sequential(nn.Linear(d, E), nn.GELU(), nn.Linear(E, E))
        self.norm = nn.LayerNorm(len(scales) * E); self.fc = nn.Linear(len(scales) * E, n_classes)
    def tile_descriptors(self, parts, alpha):    # parts: S x (B,d,G,G); alpha: (B,N) -> t (B, S*E)
        us = []
        for s, g in enumerate(self.scales):
            Y = ungrid(pool_mean(parts[s], g))        # (B,g*g,d)
            pi = pool_mass(alpha, g, self.G)          # (B,g*g)
            us.append((pi.unsqueeze(-1) * self.psi(Y)).sum(1))   # (B,E)
        return torch.cat(us, -1)
    @staticmethod
    def tile_weights(at, tau):                    # (K,) -> (K,)  (TAPFM normalisation)
        m = (at - at.min()) / (at.max() - at.min() + 1e-8); return torch.softmax(m / tau, 0)
    def bag_logits(self, t, a):                   # t (K,S*E), a (K,) -> (1,J)
        Z = (a.unsqueeze(-1) * t).sum(0, keepdim=True); return self.fc(self.norm(Z))
```
- Linear initialisation is `trunc_normal_(std=.02)`.
- The tile score is `at = alpha.mean(-1)` for `--tile_score pyramid`, and `a_cls` for `cls`.

### 5.8 Optimizer parameter groups and LR schedule
- `vq_param_groups(modules, weight_decay)`:
  - no decay for parameters that are 1-D, are named `*.bias`, `pos_embed` or `codebook`, or belong to a LayerNorm;
  - decay (`weight_decay`) for everything else.
- `cosine_with_warmup(step, total, warmup, lr, min_lr)`: linear from 0 to `lr` over `warmup` steps, then cosine down to
  `min_lr` at `total`.

## 6. Stage 0 — `tapfm/pretrain_msvq.py`

CLI (defaults in parentheses):
- **Data:** `--splits_csv_path`, `--tile_coords_csv_path`, `--slides_dir_path`, `--outdir`, `--pfm` (hopt),
  `--target_list` (FGFR3_Binary; only needed by the dataset constructor).
- **Sampling:** `--tiles_per_slide` (256), `--buffer_slides` (4), `--vq_batch` (64), `--pfm_batch` (32).
- **Schedule:** `--epochs` (10), `--lr` (2e-4), `--min_lr` (1e-5), `--warmup_epochs` (1), `--weight_decay` (1e-4),
  `--betas` (0.9 0.99).
- **Architecture:** `--codebook_size` (8192), `--code_dim` (16), `--scales` (1 2 4 8 16), `--phi` (conv|none),
  `--phi_ratio` (0.5), `--up_mode` (bicubic), `--vq_beta` (0.25), `--psi_dim` (256), `--patch_score`
  (DEFAULT_PATCH_SCORE).
- **Loss weights:** `--rec_weight` (1), `--vq_weight` (1), `--align_weight` (1).
- **Codebook init and restarts:** `--init_slides` (16), `--init_tiles_per_slide` (64), `--kmeans_iters` (10),
  `--kmeans_max_vectors` (200000), `--restart_every` (100), `--restart_warmup` (200), `--restart_thresh` (0.01).
- **Misc:** `--seed` (1634), `--use_amp` (1), `--max_slides` (None, debug), `--gpu`.

Procedure:
1. **Seeds and ViT.** Seed torch, numpy and random. `model = get_pfm(pfm).to(dev).eval().requires_grad_(False)`.
2. **Dataset.** `SlideSequentialDataset(k=tiles_per_slide, set_type='train', drop=0.0, pfm=pfm, ...)`; call
   `dataset.makeData(epoch)` every epoch. Truncate `dataset.dfs` to `max_slides` when that flag is given.
3. **Modules.** `MSVQ`, `MSVQDecoder` and `MSVQHead(n_classes=1)` (only `psi` is used here), plus
   `align = nn.Linear(S*E, D)`.
4. **Codebook init.**
   - Build a second dataset with `k=init_tiles_per_slide` and seed 1634 + 7, and take its first `init_slides` slides.
   - ViT forward: no grad, autocast, sub-batches of `pfm_batch`.
   - `F = msvq.encode(H)` with the randomly initialised encoder, then `msvq.init_codebook_(F)`.
5. **Optimizer.** `AdamW(vq_param_groups([msvq, decoder, head.psi, align], wd), lr=lr, betas=betas)`. Set the LR by
   hand every step with `cosine_with_warmup`. `steps_per_epoch = ceil(n_slides * tiles_per_slide / vq_batch)`.
6. **Loop.** For each group of `buffer_slides` slides from the loader:
   - ViT forward on all their tiles (no grad, autocast, `pfm_batch` sub-batches, `ckpt=False`) gives
     `cls (fp16), H (fp16), alpha (fp32)`. Keep them on the CPU.
   - Concatenate, take a `randperm`, and split into minibatches of `vq_batch`.
   - For each minibatch, on the GPU with autocast off:
     ```
     F = msvq.encode(H); out = msvq.quantize(F, train=True); f = grid(F); st = [f + (p - f).detach() for p in out['parts']]
     L_rec = rec_loss(decoder(st[-1]), H)
     t = head.tile_descriptors([p.detach() for p in out['parts']], alpha)
     L_align = (1 - F.cosine_similarity(align(t), cls.float(), dim=-1)).mean()
     L = rec_weight*L_rec + vq_weight*out['loss_vq'] + align_weight*L_align
     opt.zero_grad(set_to_none=True); L.backward(); opt.step(); msvq.maybe_restart_(opt, out['pooled'], ...)
     ```
7. **Log.**
   - Every 50 steps, print to stdout and append to `<outdir>/stage0_log.csv`:
     `epoch, step, lr, L_rec, rec_cos(=1-L_rec), L_vq, L_align, restarts`.
   - At the end of each epoch also log `usage_pct` (share of codes chosen at least once in the epoch) and the code
     perplexity of each scale (`exp(entropy)` of that scale's code histogram over the epoch).
8. **Checkpoints.**
   - Every epoch: `<outdir>/msvq_stage0_last.pth` = `dict(msvq, decoder, psi, align, optimizer, epoch, step, config)`.
   - At the end: `<outdir>/msvq_stage0.pth`.
   - `config = dict(D, d, C, scales, G, phi, phi_ratio, up_mode, beta, psi_dim, patch_score)`.
   - On start, if `msvq_stage0_last.pth` exists, resume from it.

## 7. Stage 1 — `tapfm/training_tapfm.py`

### 7.1 New CLI flags
- `--method` {tapfm, tapfm_msvq}, default `tapfm`.
- `--msvq_ckpt`: required for `tapfm_msvq`; this is Stage 0's `msvq_stage0.pth`.
- `--patch_score` {row, col}: default None, which means use the checkpoint config. A value that differs from the
  checkpoint prints a warning and is used.
- `--tile_score` {pyramid, cls}: default `pyramid`.
- `--tau`: default 0.1. It replaces the hard-coded `/ 0.1` on both paths.
- `--lam`: default 1.0. Baseline: `total_loss = tile_loss + args.lam * aloss_innerproduct`.
- `--vq_lr` (1e-5), `--rec_tiles` (8), `--rec_weight` (1.0), `--vq_weight` (1.0).
- `--restart_every` (100), `--restart_thresh` (0.01).
- `--grad_scaler_init` (1024), `--max_slides` (None, debug).

### 7.2 Setup when `method == 'tapfm_msvq'`
- **Tile model.** `setup_encoder` as today, except: skip `tile_model.set_grad_checkpointing(True)`, and store
  `args.grad_checkpointing` for `pfm_forward_tokens_attn(ckpt=...)`. The 8-bit AdamW and the cosine scheduler are
  unchanged.
- **Tokenizer.** Read `config` from `--msvq_ckpt`. Build `MSVQ` and `MSVQDecoder` from it and load their states.
- **Head.** `head = MSVQHead(d, E, scales, G, n_classes=len(target_list))`. Load `psi` from the checkpoint; `norm` and
  `fc` start fresh.
- **Optimizers and schedulers.**
  - `slide_model = head`. `slide_optimizer` and `slide_scheduler` are built exactly as `setup_aggregator` builds them
    (AdamW, `lr=args.lr*10`, same scheduler), on `get_params_groups(head)`. The criterion is built as today.
  - `vq_optimizer = AdamW(vq_param_groups([msvq, decoder], 1e-4), lr=args.vq_lr, betas=(0.9, 0.99))`, with no scheduler.
- **Scaler.** `msvq_scaler = torch.cuda.amp.GradScaler(init_scale=args.grad_scaler_init, enabled=args.use_amp)`.
- **Resume.** As today, plus `restart_from_checkpoint(outdir/'checkpoint_vq.pth', msvq=..., decoder=...,
  vq_optimizer=..., scaler=msvq_scaler)`. All three start epochs must match, otherwise raise the same error as now.

### 7.3 Per-slide step — exact order (`msvq_slide_step`)
```
1  for each tile_batch (k//2 tiles):  with autocast(fp16, cache_enabled=False):
       cls_b, H_b, alpha_b, acls_b = pfm_forward_tokens_attn(tile_model, x, ckpt=bool(args.grad_checkpointing),
                                                            score=patch_score, want_cls_score=(tile_score=='cls'))
2  H = cat(H_b) (K,N,D), alpha = cat(alpha_b) (K,N) [+ acls (K,)]          # graph kept
3  H_d = H.detach().float().requires_grad_(); alpha_d = alpha.detach().float().requires_grad_() [+ acls_d]
4  with autocast(enabled=False):
       F = msvq.encode(H_d); out = msvq.quantize(F, train=True); f = grid(F)
       st = [f + (p - f).detach() for p in out['parts']]
       t = head.tile_descriptors(st, alpha_d)
       at = alpha_d.mean(-1) if tile_score == 'pyramid' else acls_d
       a = MSVQHead.tile_weights(at, args.tau); logits = head.bag_logits(t, a)
       label = dataset.get_target(slide_idx).to(dev); L_agg, _ = criterion(logits, label)
       sel = torch.randperm(K, device=dev)[:args.rec_tiles]
       L_rec = rec_loss(decoder(st[-1][sel]), H_d[sel])
5  leaves = [H_d, alpha_d] (+ [acls_d]); hp = list(head.parameters())
   g = torch.autograd.grad(L_agg, leaves + hp, retain_graph=True, allow_unused=True)
   G_H, g_alpha (, g_acls) = g[:len(leaves)]
   for p, gp in zip(hp, g[len(leaves):]): p.grad = gp if gp is not None else torch.zeros_like(p)
   slide_optimizer.step(); slide_optimizer.zero_grad(set_to_none=True)                     # ① head
6  tp = list(msvq.parameters()) + list(decoder.parameters())
   gt = torch.autograd.grad(args.rec_weight*L_rec + args.vq_weight*out['loss_vq'], tp, allow_unused=True)
   assign like 5; vq_optimizer.step(); vq_optimizer.zero_grad(set_to_none=True)
   n_restart = msvq.maybe_restart_(vq_optimizer, out['pooled'], args.restart_every, 200, args.restart_thresh)  # ② tokenizer
7  L_feat = (H.float() * G_H).sum(); L_att = (alpha * g_alpha).sum() (+ (acls * g_acls).sum())
   L_PFM = L_feat + args.lam * L_att
   tile_optimizer.zero_grad(set_to_none=True); msvq_scaler.scale(L_PFM).backward()
   msvq_scaler.step(tile_optimizer); msvq_scaler.update(); tile_optimizer.zero_grad(set_to_none=True)        # ③ ViT
8  return dict(L_agg, L_rec, L_vq, L_feat, L_att, n_restart, scale=msvq_scaler.get_scale(),
               prediction=torch.sigmoid(logits).detach())
```
Notes:
- Steps 5–6 use the same aggregator-side graph. Step 6 releases it.
- `G_H` and `g_alpha` are computed before any update, so they use θ^{t−1}, which is TAPFM's order.
- Never call `.backward()` on `L_agg`. It would put gradients on the tokenizer, which decision 7 forbids.

### 7.4 Epoch loop
Same as today:
- `dataset.makeData(epoch)`;
- running losses; stack the predictions; `calculate_multilabel_metrics`; `metrics_epoch_{epoch}.json`;
- `save_checkpoints`; `tile_scheduler.step()` and `slide_scheduler.step()`.

Also print per slide: `L_agg L_rec L_vq L_feat L_att restarts scale`. Add the epoch means of `L_rec`, `L_vq` and
`usage_pct` as extra columns at the end of `convergence.csv`, for the msvq method only.

### 7.5 Checkpoints (`utils_tapfm.save_checkpoints`)
- Add the keyword arguments `vq_modules=None, vq_optimizer=None, vq_scaler=None, vq_config=None`.
- When `vq_modules` is given, also save
  `checkpoint_vq.pth = {'epoch': epoch+1, 'msvq', 'decoder', 'vq_optimizer', 'scaler', 'config'}`. Save
  `checkpoint_vq_{epoch:03}.pth` with the same `save_freq` rule as the tile and slide checkpoints.
- `config` is the Stage-0 config plus `tile_score`, `tau` and `targets`.
- Baseline calls are unchanged, because the new arguments default to None.

### 7.6 Baseline edits (behaviour-preserving)
In the baseline path, `F.softmax(normalized_attn / 0.1, dim=0)` becomes `/ args.tau`, and
`total_loss = tile_loss + aloss_innerproduct` becomes `tile_loss + args.lam * aloss_innerproduct`. Nothing else in
the baseline path changes.

## 8. Inference — `tapfm/inference_blca.py`

- Add `--method` {tapfm, tapfm_msvq}. For `tapfm_msvq`, `discover_checkpoints` also requires
  `checkpoint_vq_{epoch:03d}.pth`.
- **Loading.** Read `config` from the VQ checkpoint. Build `MSVQ`, `MSVQDecoder` and `MSVQHead`. Load `msvq` from the VQ
  checkpoint, the head from the slide checkpoint (`slide_model` key) and the ViT as today. The decoder is not used.
- **`predict_slide_msvq`.** Sample tiles as today (`--k`, default 512). Then, per `batch_size` batch, under
  `torch.no_grad()` + autocast:
  ```
  cls, H, alpha, acls = pfm_forward_tokens_attn(model, x, ckpt=False, score=config['patch_score'],
                                                want_cls_score=(config['tile_score'] == 'cls'))   # sub-batches of 32
  with autocast(enabled=False): out = msvq.quantize(msvq.encode(H), train=False)
                                t = head.tile_descriptors(out['parts'], alpha.float())
  keep t (CPU fp32) and at = alpha.mean(-1) or acls
  ```
  After the last batch: `a = tile_weights(at, config['tau'])`, `probs = sigmoid(head.bag_logits(t, a))`.
  `quantize(train=False)` must not touch `usage_ema` or `steps`.
- **Optional.** `--save_scores` writes `scores_{set}_epochNNN.npz` with per-tile `at`, `a` and the 1×1 code `idx[0]`,
  for heatmaps.

## 9. Run scripts

- **`run_msvq_pretrain_blca.sh`.** Same header as `run_training_blca.sh`. Runs
  `pretrain_msvq.py --pfm hopt --splits_csv_path ../BLCA/manifest_withsplits.csv --tile_coords_csv_path ../BLCA/tile_coords_20x.csv --slides_dir_path "$SLIDES" --outdir /home/iit-du/tapfm_results/blca_hopt_msvq/msvq "$@"`.
- **`run_training_blca_msvq.sh`.** Same flags as `run_training_blca.sh`, plus
  `--method tapfm_msvq --msvq_ckpt /home/iit-du/tapfm_results/blca_hopt_msvq/msvq/msvq_stage0.pth --k_per_gpu 48`,
  with outdir `/home/iit-du/tapfm_results/blca_hopt_msvq`.
- **`run_cv_blca.sh`.** Add `METHOD=${METHOD:-tapfm}`. If it is `tapfm_msvq`:
  - default `CV_OUT=/home/iit-du/tapfm_results/blca_hopt_msvq_cv`;
  - per fold, run Stage 0 with the same arguments as `run_msvq_pretrain_blca.sh` (so the same
    `--tile_coords_csv_path ../BLCA/tile_coords_20x.csv` and `--slides_dir_path "$SLIDES"`), except
    `--splits_csv_path $MAN --outdir $OUT/msvq`, unless `$OUT/msvq/msvq_stage0.pth` exists;
  - then train with `--method tapfm_msvq --msvq_ckpt $OUT/msvq/msvq_stage0.pth`;
  - then run inference with `--method tapfm_msvq`.
  The rest of the script is unchanged.

## 10. Tests — `tapfm/tests/test_msvq.py`

All tests are CPU-only and use float64 where a tolerance is tight. Run them with `python -m pytest tapfm/tests -q`.

The tiny ViT is
`timm.models.vision_transformer.VisionTransformer(img_size=56, patch_size=14, embed_dim=48, depth=3, num_heads=4, reg_tokens=4, no_embed_class=True, class_token=True, global_pool='token', num_classes=0)`.
That gives G=4, N=16, P0=5. Use scales (1, 2, 4), C=32, d=4, E=8. If the installed timm rejects a keyword, drop it,
but keep `reg_tokens=4`.

| # | Test | Pass condition |
|---|---|---|
| T1 | `pool_mean` / `pool_mass` on random grids | equal to manual block means / block sums ÷ total (1e-12); weights sum to 1 |
| T2 | patch scores on the toy matrix of the HTML §2 (1 head, P0=1, N=4) | col = (0.2, 0.1333, 0.1, 0.1), row = (0.1, 0.1, 0.2, 0.1333) (1e-4); on random attention, sum(col) == sum(row) |
| T3 | backbone equivalence (eval mode) | tokens == `model.forward_features(x)`, cls == `model(x)` (1e-5). The patch rows of `A` inside `_scores`, and `alpha` for both `col` and `row`, == a reference computed from `blocks[-1].attn` with `fused_attn=False` and a forward hook (1e-6). `a_cls` == today's `get_cls_attention_weights_features` value (1e-6) |
| T4 | checkpointing | gradients of `(alpha.sum() + patches.sum())` w.r.t. every ViT parameter are equal with `ckpt=True` and `False` (rtol 1e-4); `blocks[0]` gradients are non-zero |
| T5 | telescoping | `grid(F) == parts[-1] + rest` (1e-5) |
| T6 | lookup | chunked cosine argmax == brute force |
| T7 | straight-through | `st` values == `parts`; `d/dF (w * st[s]).sum() == w` for every s |
| T8 | φ init | `Phi(x) == x` |
| T9 | init and restart | `init_codebook_` gives finite centres, at least min(C, #vectors) distinct; after zeroing some `usage_ema`, `maybe_restart_` changes those rows and zeros their Adam moments |
| T10 | **TAL identity** | tiny ViT + MSVQ + head + `WeightedCrossEntropyMILLoss`, train mode with no dropout, float64. (a) End-to-end: `L_agg.backward()` without detaching, ST inside. (b) §7.3 steps 3, 5, 7 with λ=1. ViT gradients equal (rtol 1e-5, atol 1e-8). With λ=0 they differ (max abs diff > 1e-6) |
| T11 | permutation invariance | permuting tiles (t, at) leaves logits unchanged (1e-6) |
| T12 | batched inference | `tile_descriptors` in 3 batches == 1 batch; final logits equal (1e-6) |
| T13 | baseline unchanged | baseline `encoder_backward` loss with `tau=0.1, lam=1` equals the old formula on random inputs |

## 11. Acceptance on the GPU machine

1. **Tests.** `python -m pytest tapfm/tests -q`: all pass.
2. **Stage-0 smoke.** `pretrain_msvq.py --max_slides 4 --epochs 1` on fold 0. Losses must fall over the epoch. Report
   `usage_pct`; if it is below 20 %, stop and report.
3. **Stage-1 smoke.** `training_tapfm.py --method tapfm_msvq --max_slides 3 --nepochs 1`. After each slide, print
   `torch.cuda.max_memory_allocated()`. If it exceeds 15.5 GB, rerun with `--k_per_gpu 40` and record that. All losses
   must be finite, `G_H` non-zero, and the scaler scale ≥ 1 after 10 steps.
4. **Fold 0.** Run Stage 0 + Stage 1 + inference on fold 0 and compare with the TAPFM baseline on fold 0 using
   `aggregate_cv.py`. Then run all folds with `METHOD=tapfm_msvq ./run_cv_blca.sh`.

## 12. Defaults and where each value comes from

| Value | Default | Source |
|---|---|---|
| patch score | `col`: attention received from the other patches (CLS, register and self rows skipped), last block, mean of 24 heads; `row` as an ablation | TAPFM Eq. 1's importance `A[cls,j]` with every other patch as a reader (ours); attention received, as in LTP |
| scales | 1, 2, 4, 8, 16 | PathVQ multi-scale list adapted to the 16×16 grid |
| C, d | 8192, 16 | PathVQ |
| encoder | Linear(D,D)–Tanh–Linear(D,d) | PathVQ App. A.3 + BEiT v2 `encode_task_layer` |
| decoder | Linear 16→768, 3 × Block(768, 12 heads, MLP 3072, pre-LN 1e-6, qkv bias), abs. pos-emb, LN, Linear 768→1536 | PathVQ App. A.3 + BEiT v2 Table 8 / `modeling_vqkd.py` |
| lookup | cosine | PathVQ Eq. 2 |
| quantizer loop and loss | area down, bicubic up, φ after up, `(1/S)Σ[β·mse(sg(F̂≤s),F) + mse(F̂≤s,sg(F))]`, β 0.25 | VAR `quant.py` |
| φ | ½·I + ½·Conv3×3, one per scale, identity init | VAR `Phi` (identity init and per-scale: ours) |
| codebook learning | gradient, no weight decay | VAR; BEiT v2 (no decay) |
| codebook init | cosine k-means, 10 iterations, on pyramid residuals | BEiT v2 k-means, adapted (ours) |
| dead-code restart | EMA 0.99, every 100 after 200, < 0.01 | ours |
| straight-through | `F + sg(F̂ − F)` | VQ-VAE, VAR, BEiT v2 |
| ψ | 16 → 256 → GELU → 256 | ours (replaces PathVQ's Conv module) |
| Stage 0 | 10 epochs, 256 tiles/slide, batch 64, AdamW 2e-4 → 1e-5, 1 warm-up epoch, β (0.9, 0.99), wd 1e-4 | PathVQ App. A.3 scaled down |
| alignment | `1 − cos(A t, z_cls)` | PathVQ Conv pre-alignment (target reading: ours) |
| Stage 1 lrs | ViT 1e-6, head 1e-5, tokenizer 1e-5 | TAPFM repo / ours |
| τ, λ | 0.1, 1.0 | repo / TAPFM |
| K | 48 | repo CV runs (16 GB) |
| GradScaler init | 2^10 | ours |
