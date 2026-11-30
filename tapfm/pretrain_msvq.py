"""Stage 0 of TAPFM-MSVQ (TAPFM_MSVQ_SPEC.md §6).

Pretrains the tokenizer (MLP encoder, multi-scale quantizer, decoder) and the cell embedding psi on frozen
ViT patch tokens, using only the fold's training slides (set == 'train').

Outputs (under --outdir):
  stage0_log.csv       every 50 steps: epoch, step, lr and the means of the losses since the previous row
  stage0_epochs.csv    every epoch: loss means, code usage and the code perplexity of each scale
  msvq_stage0_last.pth every epoch (resumed from automatically)
  msvq_stage0.pth      at the end; Stage 1 reads it with --msvq_ckpt
"""
import argparse
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import msvq as msvq_lib
import utils_tapfm

LOG_EVERY = 50


def get_args_parser():
    p = argparse.ArgumentParser(description='TAPFM-MSVQ Stage 0: tokenizer pretraining on a frozen ViT')
    # data
    p.add_argument('--splits_csv_path', type=str, required=True)
    p.add_argument('--tile_coords_csv_path', type=str, required=True)
    p.add_argument('--slides_dir_path', type=str, required=True)
    p.add_argument('--outdir', type=str, required=True)
    # sampling
    p.add_argument('--tiles_per_slide', type=int, default=256)
    p.add_argument('--buffer_slides', type=int, default=4, help='Slides whose tiles are shuffled together')
    p.add_argument('--vq_batch', type=int, default=64)
    p.add_argument('--pfm_batch', type=int, default=32, help='ViT sub-batch (no grad)')
    # schedule
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--min_lr', type=float, default=1e-5)
    p.add_argument('--warmup_epochs', type=int, default=1)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--betas', type=float, nargs=2, default=[0.9, 0.99])
    # architecture
    p.add_argument('--codebook_size', type=int, default=msvq_lib.CODEBOOK_SIZE)
    p.add_argument('--code_dim', type=int, default=msvq_lib.CODE_DIM)
    p.add_argument('--scales', type=int, nargs='+', default=list(msvq_lib.SCALES))
    p.add_argument('--phi', type=str, default='conv', choices=['conv', 'none'])
    p.add_argument('--phi_ratio', type=float, default=msvq_lib.PHI_RATIO)
    p.add_argument('--up_mode', type=str, default='bicubic')
    p.add_argument('--vq_beta', type=float, default=msvq_lib.VQ_BETA)
    p.add_argument('--psi_dim', type=int, default=msvq_lib.PSI_DIM)
    p.add_argument('--patch_score', type=str, default=msvq_lib.DEFAULT_PATCH_SCORE, choices=['row', 'col'])
    # loss weights
    p.add_argument('--rec_weight', type=float, default=1.0)
    p.add_argument('--vq_weight', type=float, default=1.0)
    p.add_argument('--align_weight', type=float, default=1.0)
    # codebook init and restarts
    p.add_argument('--init_slides', type=int, default=16)
    p.add_argument('--init_tiles_per_slide', type=int, default=64)
    p.add_argument('--kmeans_iters', type=int, default=10)
    p.add_argument('--kmeans_max_vectors', type=int, default=200000)
    p.add_argument('--restart_every', type=int, default=100)
    p.add_argument('--restart_warmup', type=int, default=200)
    p.add_argument('--restart_thresh', type=float, default=0.01)
    # misc
    p.add_argument('--seed', type=int, default=1634)
    p.add_argument('--use_amp', type=int, default=1)
    p.add_argument('--max_slides', type=int, default=None, help='Debug: use the first N training slides')
    p.add_argument('--gpu', type=int, default=None)
    return p


def make_dataset(args, k, seed):
    return utils_tapfm.SlideSequentialDataset(
        k=k, splits_csv_path=args.splits_csv_path, tile_coords_csv_path=args.tile_coords_csv_path,
        slides_dir_path=args.slides_dir_path, set_type='train', seed=seed)


def vit_tokens(model, x, args, dev):
    """No-grad ViT forward of one loader batch: cls (B,D) fp16, H (B,N,D) fp16, alpha (B,N) fp32, on the CPU."""
    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=args.use_amp, cache_enabled=False):
        cls, H, alpha, _ = msvq_lib.pfm_forward_chunked(model, x.to(dev, non_blocking=True), args.pfm_batch,
                                                        args.patch_score)
    return cls.half().cpu(), H.half().cpu(), alpha.float().cpu()


def stage0_step(msvq_model, decoder, head, align, opt, H, cls, alpha, args):
    """One minibatch (spec §6 step 6), fp32 with autocast off: L_rec + L_vq + L_align, AdamW step, restarts."""
    with msvq_lib.no_autocast(H):
        dt = msvq_model.codebook.dtype
        Fe = msvq_model.encode(H)
        out = msvq_model.quantize(Fe, train=True)
        st = msvq_model.straight_through(Fe, out['parts'])
        L_rec = msvq_lib.rec_loss(decoder(st[-1]), H)
        t = head.tile_descriptors([p.detach() for p in out['parts']], alpha.to(dt))   # psi + align only
        L_align = (1 - F.cosine_similarity(align(t), cls.to(dt), dim=-1)).mean()
        L = args.rec_weight * L_rec + args.vq_weight * out['loss_vq'] + args.align_weight * L_align
    opt.zero_grad(set_to_none=True)
    L.backward()
    opt.step()
    restarts = msvq_model.maybe_restart_(opt, out['pooled'], args.restart_every, args.restart_warmup,
                                         args.restart_thresh)
    return dict(L_rec=L_rec.item(), L_vq=out['loss_vq'].item(), L_align=L_align.item(), restarts=restarts,
                idx=out['idx'])


def code_stats(scale_hists):
    """Per-scale code histograms -> (usage_pct over all scales, [exp(entropy) of each scale])."""
    usage_pct = 100.0 * (torch.stack(scale_hists).sum(0) > 0).double().mean().item()
    ppl = []
    for h in scale_hists:
        p = h.double() / h.sum().clamp_min(1)
        p = p[p > 0]
        ppl.append(math.exp(-(p * p.log()).sum().item()))
    return usage_pct, ppl


def slide_groups(loader, n):
    """Group the loader's slides n at a time; each item is one slide's list of tile batches."""
    group = []
    for _, tile_batches in loader:
        group.append(tile_batches)
        if len(group) == n:
            yield group
            group = []
    if group:
        yield group


def append_csv(path, header, row):
    new = not os.path.exists(path)
    with open(path, 'a') as f:
        if new:
            f.write(','.join(header) + '\n')
        f.write(','.join(str(v) for v in row) + '\n')


@torch.no_grad()
def init_codebook(model, msvq_model, args, dev):
    """Spec §6 step 4: k-means init on the encoder outputs of init_slides x init_tiles_per_slide tiles."""
    ds = make_dataset(args, k=args.init_tiles_per_slide, seed=1634 + 7)
    ds.dfs = ds.dfs.head(args.init_slides).reset_index(drop=True)
    feats = []
    for _, tile_batches in ds.get_dataloader():
        for x in tile_batches:
            _, H, _ = vit_tokens(model, x, args, dev)
            feats.append(msvq_model.encode(H.to(dev)))
    Fe = torch.cat(feats)
    msvq_model.init_codebook_(Fe, max_vectors=args.kmeans_max_vectors, iters=args.kmeans_iters, seed=1634)
    print(f"Initialized the codebook by k-means on {Fe.shape[0]} tiles")


def main(args):
    print(f"Stage 0 with args: {args}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    dev = args.gpu
    os.makedirs(args.outdir, exist_ok=True)

    model = utils_tapfm.get_pfm().to(dev).eval().requires_grad_(False)
    D = model.embed_dim
    G = msvq_lib.grid_side(model, args.scales)
    scales = tuple(args.scales)

    dataset = make_dataset(args, k=args.tiles_per_slide, seed=1634)
    if args.max_slides:
        dataset.dfs = dataset.dfs.head(args.max_slides).reset_index(drop=True)
    loader = dataset.get_dataloader()

    msvq_model = msvq_lib.MSVQ(D, args.code_dim, args.codebook_size, scales, G, args.vq_beta, args.phi,
                               args.phi_ratio, args.up_mode).to(dev)
    decoder = msvq_lib.MSVQDecoder(args.code_dim, D, G * G).to(dev)
    head = msvq_lib.MSVQHead(args.code_dim, args.psi_dim, scales, G, n_classes=1).to(dev)   # only psi is used
    align = nn.Linear(len(scales) * args.psi_dim, D).to(dev)
    opt = torch.optim.AdamW(msvq_lib.vq_param_groups([msvq_model, decoder, head.psi, align], args.weight_decay),
                            lr=args.lr, betas=tuple(args.betas))
    config = dict(D=D, d=args.code_dim, C=args.codebook_size, scales=scales, G=G, phi=args.phi,
                  phi_ratio=args.phi_ratio, up_mode=args.up_mode, beta=args.vq_beta, psi_dim=args.psi_dim,
                  patch_score=args.patch_score)

    last_path = os.path.join(args.outdir, 'msvq_stage0_last.pth')
    start_epoch, step = 1, 0
    if os.path.isfile(last_path):
        ck = torch.load(last_path, map_location='cpu')
        if ck['config'] != config:
            raise ValueError(f"{last_path} was trained with {ck['config']}, not {config}")
        msvq_model.load_state_dict(ck['msvq'])
        decoder.load_state_dict(ck['decoder'])
        head.psi.load_state_dict(ck['psi'])
        align.load_state_dict(ck['align'])
        opt.load_state_dict(ck['optimizer'])
        start_epoch, step = ck['epoch'] + 1, ck['step']
        print(f"Resuming Stage 0 from {last_path}: epoch {ck['epoch']} done, step {step}")
    else:
        init_codebook(model, msvq_model, args, dev)

    steps_per_epoch = math.ceil(len(dataset.dfs) * args.tiles_per_slide / args.vq_batch)
    total, warmup = args.epochs * steps_per_epoch, args.warmup_epochs * steps_per_epoch
    loss_keys = ('L_rec', 'L_vq', 'L_align')
    log_path, epoch_path = os.path.join(args.outdir, 'stage0_log.csv'), os.path.join(args.outdir, 'stage0_epochs.csv')

    for epoch in range(start_epoch, args.epochs + 1):
        dataset.makeData(epoch)
        hists = [torch.zeros(args.codebook_size, dtype=torch.long, device=dev) for _ in scales]
        epoch_sums, epoch_steps = dict.fromkeys(loss_keys, 0.0), 0
        win, win_steps, win_restarts = dict.fromkeys(loss_keys, 0.0), 0, 0
        t0 = time.time()
        for group in slide_groups(loader, args.buffer_slides):
            outs = [vit_tokens(model, x, args, dev) for tile_batches in group for x in tile_batches]
            cls, H, alpha = (torch.cat([o[j] for o in outs]) for j in range(3))
            del outs
            perm = torch.randperm(len(H))
            for i in range(0, len(H), args.vq_batch):
                sel = perm[i:i + args.vq_batch]
                lr = msvq_lib.cosine_with_warmup(step, total, warmup, args.lr, args.min_lr)
                for g in opt.param_groups:
                    g['lr'] = lr
                r = stage0_step(msvq_model, decoder, head, align, opt, H[sel].to(dev), cls[sel].to(dev),
                                alpha[sel].to(dev), args)
                step += 1
                for s, idx in enumerate(r['idx']):
                    hists[s] += torch.bincount(idx.flatten(), minlength=args.codebook_size)
                for key in loss_keys:
                    win[key] += r[key]
                    epoch_sums[key] += r[key]
                win_steps, epoch_steps, win_restarts = win_steps + 1, epoch_steps + 1, win_restarts + r['restarts']
                if step % LOG_EVERY == 0:
                    m = {key: win[key] / win_steps for key in loss_keys}
                    print(f"epoch {epoch} step {step}/{total} lr {lr:.2e} L_rec {m['L_rec']:.4f} "
                          f"rec_cos {1 - m['L_rec']:.4f} L_vq {m['L_vq']:.5f} L_align {m['L_align']:.4f} "
                          f"restarts {win_restarts} ({time.time() - t0:.0f}s)", flush=True)
                    append_csv(log_path, ('epoch', 'step', 'lr', 'L_rec', 'rec_cos', 'L_vq', 'L_align', 'restarts'),
                               (epoch, step, lr, m['L_rec'], 1 - m['L_rec'], m['L_vq'], m['L_align'], win_restarts))
                    win, win_steps, win_restarts = dict.fromkeys(loss_keys, 0.0), 0, 0
            del cls, H, alpha

        usage_pct, ppl = code_stats(hists)
        means = {key: epoch_sums[key] / max(1, epoch_steps) for key in loss_keys}
        print(f"Epoch {epoch} done: L_rec {means['L_rec']:.4f} L_vq {means['L_vq']:.5f} "
              f"L_align {means['L_align']:.4f} code usage {usage_pct:.1f}% perplexity "
              + ' '.join(f"{g}x{g}={v:.0f}" for g, v in zip(scales, ppl)), flush=True)
        append_csv(epoch_path, ('epoch', 'step', 'L_rec', 'L_vq', 'L_align', 'usage_pct')
                   + tuple(f'ppl_{g}x{g}' for g in scales),
                   (epoch, step, means['L_rec'], means['L_vq'], means['L_align'], usage_pct, *ppl))
        ckpt = dict(msvq=msvq_model.state_dict(), decoder=decoder.state_dict(), psi=head.psi.state_dict(),
                    align=align.state_dict(), optimizer=opt.state_dict(), epoch=epoch, step=step, config=config)
        torch.save(ckpt, last_path)

    ckpt = dict(msvq=msvq_model.state_dict(), decoder=decoder.state_dict(), psi=head.psi.state_dict(),
                align=align.state_dict(), optimizer=opt.state_dict(), epoch=args.epochs, step=step, config=config)
    torch.save(ckpt, os.path.join(args.outdir, 'msvq_stage0.pth'))
    print(f"Saved {os.path.join(args.outdir, 'msvq_stage0.pth')}")


if __name__ == '__main__':
    args = get_args_parser().parse_args()
    args.use_amp = bool(args.use_amp)
    if args.gpu is not None and torch.cuda.is_available() and args.gpu < torch.cuda.device_count():
        args.gpu = torch.device(f"cuda:{args.gpu}")
    else:
        args.gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    main(args)
