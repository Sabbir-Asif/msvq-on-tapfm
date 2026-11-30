"""Stage 1 of TAPFM-MSVQ (TAPFM_MSVQ_SPEC.md §7): fine-tune H-Optimus-0 through the multi-scale tokenizer and head.

Starts from the Stage-0 tokenizer (--msvq_ckpt, from pretrain_msvq.py). For each slide, in this order: the head is
updated on L_agg, the tokenizer on L_rec + L_vq, and the ViT through the generalized TAL surrogate.
Writes convergence.csv, metrics_epoch_<N>.json and checkpoint_{tile,slide,vq}[_<NNN>].pth to --outdir; re-running
the same command resumes from the latest checkpoints.
"""
import argparse
import json
import os

import pandas as pd
import torch
import torch.optim as optim

import msvq as msvq_lib
import utils_tapfm


def make_grad_scaler(init_scale, enabled):
    """GradScaler for the ViT backward (torch.amp API when available; torch.cuda.amp is deprecated)."""
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
        return torch.amp.GradScaler('cuda', init_scale=init_scale, enabled=enabled)
    return torch.cuda.amp.GradScaler(init_scale=init_scale, enabled=enabled)


def setup_encoder(args):
    """H-Optimus-0, its AdamW (8-bit with --use_8bit_adam), the GradScaler of its backward and its LR schedule.

    Resumes all of them from <outdir>/checkpoint_tile.pth if it exists. Returns (model, optimizer, scaler,
    scheduler, start_epoch).
    """
    tile_model = utils_tapfm.get_pfm().to(args.gpu)
    params_groups = utils_tapfm.get_params_groups(tile_model)
    if args.use_8bit_adam:
        # 8-bit optimizer states: ~4x less memory for ViT-giant scale models
        import bitsandbytes as bnb
        tile_optimizer = bnb.optim.AdamW8bit(params_groups, lr=args.lr)
    else:
        tile_optimizer = optim.AdamW(params_groups, lr=args.lr)
    scaler = make_grad_scaler(args.grad_scaler_init, args.use_amp)
    print(f"Initialized encoder model with {sum(p.numel() for p in tile_model.parameters())} parameters")

    # one cosine cycle over the whole run, down to 1e-8
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(tile_optimizer, T_0=args.nepochs, T_mult=1,
                                                                     eta_min=1e-8)
    start_epoch = utils_tapfm.restart_from_checkpoint(
        os.path.join(args.outdir, 'checkpoint_tile.pth'),
        tile_model=tile_model,
        tile_optimizer=tile_optimizer,
        scaler=scaler
    )
    return tile_model, tile_optimizer, scaler, scheduler, start_epoch


def setup_head(args, head):
    """The head's AdamW (10x the ViT lr) and LR schedule, and the class-weighted MIL loss.

    Resumes the head from <outdir>/checkpoint_slide.pth if it exists. Returns (head, optimizer, criterion,
    scheduler, start_epoch).
    """
    head = head.to(args.gpu)

    # Class weights and alpha values of the multi-label loss, from the manifest's training slides:
    # alpha = 1 - positive fraction; class weight = inverse positive frequency, normalized to sum to J
    manifest = pd.read_csv(args.splits_csv_path)
    train_rows = manifest[manifest.set == 'train']
    pos_proportion = [float(train_rows[c].mean()) for c in args.target_list]
    pos_proportion = [min(max(p, 1e-3), 1 - 1e-3) for p in pos_proportion]
    alpha_values = torch.tensor([1 - p for p in pos_proportion], dtype=torch.float)
    cw = torch.tensor([1.0 / p for p in pos_proportion], dtype=torch.float)
    cw = cw * (len(args.target_list) / cw.sum())
    criterion = utils_tapfm.WeightedCrossEntropyMILLoss(class_weights=cw, alpha=alpha_values)

    head_optimizer = optim.AdamW(utils_tapfm.get_params_groups(head), lr=args.lr * 10)
    # cosine over the whole run, down to 1e-7
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(head_optimizer, T_0=args.nepochs, T_mult=2,
                                                                     eta_min=1e-7)
    start_epoch = utils_tapfm.restart_from_checkpoint(
        os.path.join(args.outdir, 'checkpoint_slide.pth'),
        slide_model=head,
        slide_optimizer=head_optimizer
    )
    print(f"Initialized aggregator model with {sum(p.numel() for p in head.parameters())} parameters")
    return head, head_optimizer, criterion, scheduler, start_epoch


def setup_tokenizer(args, tile_model):
    """Build the tokenizer, decoder and head from the Stage-0 checkpoint (spec §7.2).

    Resolves args.patch_score against the checkpoint config. Returns (msvq, decoder, head, vq_config), where
    vq_config is the Stage-0 config plus the Stage-1 patch_score, tile_score, tau and targets.
    """
    ckpt = torch.load(args.msvq_ckpt, map_location='cpu')
    cfg = dict(ckpt['config'])
    G = msvq_lib.grid_side(tile_model, cfg['scales'])
    if cfg['D'] != tile_model.embed_dim or cfg['G'] != G:
        raise ValueError(f"Stage-0 tokenizer was built for D={cfg['D']}, G={cfg['G']}; "
                         f"this ViT has D={tile_model.embed_dim}, G={G}")
    if args.patch_score is None:
        args.patch_score = cfg['patch_score']
    elif args.patch_score != cfg['patch_score']:
        print(f"WARNING: --patch_score {args.patch_score} differs from the Stage-0 checkpoint "
              f"({cfg['patch_score']}); using {args.patch_score}")
    msvq_model = msvq_lib.MSVQ(cfg['D'], cfg['d'], cfg['C'], cfg['scales'], cfg['G'], cfg['beta'], cfg['phi'],
                               cfg['phi_ratio'], cfg['up_mode'])
    decoder = msvq_lib.MSVQDecoder(cfg['d'], cfg['D'], cfg['G'] ** 2)
    msvq_model.load_state_dict(ckpt['msvq'])
    decoder.load_state_dict(ckpt['decoder'])
    head = msvq_lib.MSVQHead(cfg['d'], cfg['psi_dim'], cfg['scales'], cfg['G'], n_classes=len(args.target_list))
    head.psi.load_state_dict(ckpt['psi'])                       # norm and fc start fresh
    cfg.update(patch_score=args.patch_score, tile_score=args.tile_score, tau=float(args.tau),
               targets=list(args.target_list))
    print(f"Loaded Stage-0 tokenizer from {args.msvq_ckpt}: {cfg}")
    return msvq_model.to(args.gpu), decoder.to(args.gpu), head, cfg


def msvq_bag_forward(msvq_model, head, criterion, H, alpha, acls, label, args):
    """Tokenizer + head + L_agg for one slide's K tiles (spec §7.3 step 4, without the decoder).

    H (K,N,D), alpha (K,N), acls (K,) or None. Returns L_agg, logits (1,J), the quantizer output and the
    straight-through partial sums.
    """
    with msvq_lib.no_autocast(H):
        Fe = msvq_model.encode(H)
        out = msvq_model.quantize(Fe, train=True)
        st = msvq_model.straight_through(Fe, out['parts'])
        t = head.tile_descriptors(st, alpha)
        at = alpha.mean(-1) if args.tile_score == 'pyramid' else acls
        a = msvq_lib.MSVQHead.tile_weights(at, args.tau)
        logits = head.bag_logits(t, a)
        L_agg, _ = criterion(logits, label)
    return L_agg, logits, out, st


def _assign_grads(params, grads):
    for p, gp in zip(params, grads):
        p.grad = gp if gp is not None else torch.zeros_like(p)


def msvq_slide_step(tile_model, tile_optimizer, scaler, msvq_model, decoder, head, slide_optimizer,
                    vq_optimizer, criterion, tile_batches, label, args):
    """One slide in the exact order of spec §7.3: head, then tokenizer, then ViT (TAL)."""
    want_cls = args.tile_score == 'cls'
    # 1-2. ViT forward, graph kept
    Hs, alphas, aclss = [], [], []
    for x in tile_batches:
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=args.use_amp, cache_enabled=False):
            _, H_b, alpha_b, acls_b = msvq_lib.pfm_forward_tokens_attn(
                tile_model, x.to(args.gpu), ckpt=bool(args.grad_checkpointing),
                score=args.patch_score, want_cls_score=want_cls)
        Hs.append(H_b)
        alphas.append(alpha_b)
        aclss.append(acls_b)
    H, alpha = torch.cat(Hs), torch.cat(alphas)
    acls = torch.cat(aclss) if want_cls else None

    # 3. detached leaves: the graph cut between the ViT and tokenizer + head
    H_d = msvq_lib.at_least_fp32(H.detach()).requires_grad_(True)
    alpha_d = msvq_lib.at_least_fp32(alpha.detach()).requires_grad_(True)
    acls_d = msvq_lib.at_least_fp32(acls.detach()).requires_grad_(True) if want_cls else None

    # 4. aggregator side, fp32
    L_agg, logits, out, st = msvq_bag_forward(msvq_model, head, criterion, H_d, alpha_d, acls_d, label, args)
    with msvq_lib.no_autocast(H_d):
        sel = torch.randperm(H_d.shape[0], device=H_d.device)[:args.rec_tiles]
        L_rec = msvq_lib.rec_loss(decoder(st[-1][sel]), H_d[sel])

    # 5. (1) head on L_agg; G_H and g_alpha use the parameters before any update (TAPFM's order)
    leaves = [H_d, alpha_d] + ([acls_d] if want_cls else [])
    hp = list(head.parameters())
    g = torch.autograd.grad(L_agg, leaves + hp, retain_graph=True, allow_unused=True)
    G_H, g_alpha = g[0], g[1]
    g_acls = g[2] if want_cls else None
    _assign_grads(hp, g[len(leaves):])
    slide_optimizer.step()
    slide_optimizer.zero_grad(set_to_none=True)

    # 6. (2) tokenizer on L_rec + L_vq only (never on L_agg); releases the aggregator-side graph
    tp = list(msvq_model.parameters()) + list(decoder.parameters())
    gt = torch.autograd.grad(args.rec_weight * L_rec + args.vq_weight * out['loss_vq'], tp, allow_unused=True)
    _assign_grads(tp, gt)
    vq_optimizer.step()
    vq_optimizer.zero_grad(set_to_none=True)
    n_restart = msvq_model.maybe_restart_(vq_optimizer, out['pooled'], args.restart_every, 200, args.restart_thresh)

    # 7. (3) ViT through the generalized TAL surrogate, via the GradScaler
    L_feat = (msvq_lib.at_least_fp32(H) * G_H).sum()
    L_att = (alpha * g_alpha).sum()
    if want_cls:
        L_att = L_att + (acls * g_acls).sum()
    L_PFM = L_feat + args.lam * L_att
    tile_optimizer.zero_grad(set_to_none=True)
    scaler.scale(L_PFM).backward()
    scaler.step(tile_optimizer)
    scaler.update()
    tile_optimizer.zero_grad(set_to_none=True)

    return dict(L_agg=L_agg.item(), L_rec=L_rec.item(), L_vq=out['loss_vq'].item(), L_feat=L_feat.item(),
                L_att=L_att.item(), n_restart=n_restart, scale=scaler.get_scale(),
                prediction=torch.sigmoid(logits).detach(), codes=torch.cat([i.flatten() for i in out['idx']]))


def main(args):
    """Stage-1 training loop (spec §7.2, §7.4)."""
    print(f"Training with args: {args}")
    tile_model, tile_optimizer, scaler, tile_scheduler, tsepoch = setup_encoder(args)
    msvq_model, decoder, head, vq_config = setup_tokenizer(args, tile_model)
    head, head_optimizer, criterion, head_scheduler, ssepoch = setup_head(args, head)
    vq_optimizer = optim.AdamW(msvq_lib.vq_param_groups([msvq_model, decoder], 1e-4), lr=args.vq_lr,
                               betas=(0.9, 0.99))
    vsepoch = utils_tapfm.restart_from_checkpoint(
        os.path.join(args.outdir, 'checkpoint_vq.pth'),
        msvq=msvq_model, decoder=decoder, vq_optimizer=vq_optimizer)
    if not tsepoch == ssepoch == vsepoch:
        print("Epoch mismatch between encoder and aggregator checkpoints")
        print(f"Encoder: {tsepoch}, Aggregator: {ssepoch}, Tokenizer: {vsepoch}")
        raise ValueError("Epoch mismatch between encoder and aggregator checkpoints")
    start_epoch = tsepoch
    print(f"Resuming training from epoch {start_epoch}")

    dataset = utils_tapfm.SlideSequentialDataset(
        k=args.k_per_gpu,
        splits_csv_path=args.splits_csv_path,
        tile_coords_csv_path=args.tile_coords_csv_path,
        slides_dir_path=args.slides_dir_path,
        tilesize=args.tilesize,
        target_list=args.target_list,
    )
    if args.max_slides:
        dataset.dfs = dataset.dfs.head(args.max_slides).reset_index(drop=True)
    loader = dataset.get_dataloader()
    os.makedirs(args.outdir, exist_ok=True)

    for epoch in range(start_epoch, args.nepochs + 1):
        print(f"\nEpoch {epoch}/{args.nepochs}")
        dataset.makeData(epoch)
        sums = dict.fromkeys(('L_agg', 'L_rec', 'L_vq', 'L_feat', 'L_att'), 0.0)
        used = torch.zeros(msvq_model.C, dtype=torch.bool, device=args.gpu)
        epoch_predictions = []
        epoch_labels = []

        for slide_idx, tile_batches in loader:
            torch.cuda.empty_cache()
            label = dataset.get_target(slide_idx).to(args.gpu)
            r = msvq_slide_step(tile_model, tile_optimizer, scaler, msvq_model, decoder, head,
                                head_optimizer, vq_optimizer, criterion, tile_batches, label, args)
            for key in sums:
                sums[key] += r[key]
            used[r['codes']] = True
            epoch_predictions.append(r['prediction'].squeeze(0).cpu())
            epoch_labels.append(label.detach().cpu())
            mem = (f" - max mem {torch.cuda.max_memory_allocated(args.gpu) / 2**30:.2f}GB"
                   if torch.cuda.is_available() else "")
            print(f"Slide {slide_idx+1}/{len(loader)} - L_agg {r['L_agg']:.4f} L_rec {r['L_rec']:.4f} "
                  f"L_vq {r['L_vq']:.5f} L_feat {r['L_feat']:.3e} L_att {r['L_att']:.3e} "
                  f"restarts {r['n_restart']} scale {r['scale']:.0f}{mem}")

        n = len(loader)
        avg_loss = sums['L_agg'] / n
        avg_encoder_loss = (sums['L_feat'] + args.lam * sums['L_att']) / n
        usage_pct = 100.0 * used.float().mean().item()
        epoch_predictions = torch.stack(epoch_predictions).numpy()
        epoch_labels = torch.stack(epoch_labels).numpy()

        metrics = utils_tapfm.calculate_multilabel_metrics(epoch_predictions, epoch_labels, threshold=None)
        with open(os.path.join(args.outdir, f'metrics_epoch_{epoch}.json'), 'w') as f:
            json.dump(utils_tapfm.convert_to_serializable(metrics), f, indent=4)

        print(f"Epoch {epoch} - Aggregator Loss: {avg_loss:.4f} - Encoder Loss: {avg_encoder_loss:.4f} "
              f"- L_rec: {sums['L_rec'] / n:.4f} - L_vq: {sums['L_vq'] / n:.5f} - code usage: {usage_pct:.1f}%")
        print(f"Epoch {epoch} - AUC: {metrics['macro_auc']:.4f} - FPR: {metrics['macro_fpr']:.4f} - FNR: {metrics['macro_fnr']:.4f}")

        utils_tapfm.save_checkpoints(
            epoch, avg_loss, avg_encoder_loss, metrics,
            tile_model, head, tile_optimizer, head_optimizer, scaler, args,
            vq_modules={'msvq': msvq_model, 'decoder': decoder}, vq_optimizer=vq_optimizer, vq_config=vq_config,
            vq_columns={'L_rec': sums['L_rec'] / n, 'L_vq': sums['L_vq'] / n, 'usage_pct': usage_pct})

        tile_scheduler.step()
        head_scheduler.step()


def get_args_parser():
    p = argparse.ArgumentParser(description='TAPFM-MSVQ Stage 1: fine-tune H-Optimus-0 through the multi-scale tokenizer')
    # data and output
    p.add_argument('--splits_csv_path', type=str, required=True,
                   help='Manifest with slide_id, slide, patient_id, set (train/val/test) and the target columns')
    p.add_argument('--tile_coords_csv_path', type=str, required=True, help='Tile coordinates: slide_id, x, y, mult')
    p.add_argument('--slides_dir_path', type=str, required=True, help='Folder with the <slide>.svs files')
    p.add_argument('--outdir', type=str, required=True)
    p.add_argument('--msvq_ckpt', type=str, required=True, help='Stage-0 tokenizer (msvq_stage0.pth)')
    p.add_argument('--target_list', nargs='+', default=['FGFR3_Binary'], help='Target columns of the manifest')
    # training; the defaults are the BLCA runs on one 16 GB RTX A4000
    p.add_argument('--nepochs', type=int, default=20)
    p.add_argument('--lr', type=float, default=1e-6, help='ViT learning rate; the head uses 10x')
    p.add_argument('--k_per_gpu', type=int, default=48, help='Tiles sampled per slide')
    p.add_argument('--tilesize', type=int, default=224, help='Tile size in pixels')
    p.add_argument('--save_freq', type=int, default=5, help='Keep checkpoint_*_<NNN>.pth every N epochs')
    p.add_argument('--use_amp', type=int, default=1, help='fp16 autocast for the ViT (1/0)')
    p.add_argument('--use_8bit_adam', type=int, default=1, help='8-bit AdamW states for the ViT (1/0, bitsandbytes)')
    p.add_argument('--grad_checkpointing', type=int, default=1, help='Recompute ViT activations in backward (1/0)')
    p.add_argument('--gpu', type=int, default=None, help='GPU index')
    # MSVQ (TAPFM_MSVQ_SPEC.md §7.1)
    p.add_argument('--patch_score', type=str, default=None, choices=['row', 'col'],
                   help='Patch attention score; default: the one in the Stage-0 checkpoint config')
    p.add_argument('--tile_score', type=str, default='pyramid', choices=['pyramid', 'cls'],
                   help='Tile score: mean patch score (pyramid) or TAPFM CLS attention (cls)')
    p.add_argument('--tau', type=float, default=0.1, help='Temperature of the tile-weight softmax')
    p.add_argument('--lam', type=float, default=1.0, help='Weight of the attention term of the ViT loss')
    p.add_argument('--vq_lr', type=float, default=1e-5, help='Tokenizer learning rate')
    p.add_argument('--rec_tiles', type=int, default=8, help='Tiles per slide decoded for L_rec')
    p.add_argument('--rec_weight', type=float, default=1.0, help='Weight of L_rec')
    p.add_argument('--vq_weight', type=float, default=1.0, help='Weight of L_vq')
    p.add_argument('--restart_every', type=int, default=100, help='Dead-code restart period in steps')
    p.add_argument('--restart_thresh', type=float, default=0.01, help='Usage EMA below which a code is dead')
    p.add_argument('--grad_scaler_init', type=float, default=1024, help='Initial GradScaler scale of the ViT backward')
    p.add_argument('--max_slides', type=int, default=None, help='Debug: train on the first N slides only')
    return p


if __name__ == '__main__':
    args = get_args_parser().parse_args()
    args.use_amp = bool(args.use_amp)
    if args.gpu is not None and torch.cuda.is_available() and args.gpu < torch.cuda.device_count():
        args.gpu = torch.device(f"cuda:{args.gpu}")
    else:
        args.gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    main(args)
