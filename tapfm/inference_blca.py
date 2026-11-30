"""Inference for TAPFM-MSVQ on TCGA-BLCA (TAPFM_MSVQ_SPEC.md §8).

For every periodic checkpoint in --model_dir (checkpoint_{tile,slide,vq}_NNN.pth, written by training_tapfm.py):
  1. predict the val and test slides: K sampled tiles per slide, no augmentation, through H-Optimus-0, the
     multi-scale tokenizer and the MSVQHead
  2. compute AUC / FPR / FNR per target and macro/micro
The checkpoint with the best validation macro-AUC is selected (as in the TAPFM paper) and its test metrics are the
final result. The targets, patch score, tile score and tau are read from the checkpoint.

Outputs (under --outdir, default <model_dir>/inference):
  predictions_{val,test}_epochNNN.csv : per-slide probabilities + labels
  summary.json                        : metrics for all checkpoints + best selection
  predictions_test_best.csv           : test predictions of the selected checkpoint
  scores_{val,test}_epochNNN.npz      : with --save_scores: per-tile slide_id, x, y, tile score, tile weight, 1x1 code
"""
import argparse
import glob
import json
import os
import re
import time

import numpy as np
import openslide
import pandas as pd
import torch
import torchvision.transforms as transforms
from PIL import Image

import msvq as msvq_lib
import utils_tapfm


def build_transform():
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(utils_tapfm.HOPT_MEAN, utils_tapfm.HOPT_STD)])


def fmt_per_class(metrics, targets):
    return " ".join(f"{t.replace('_Binary', '')}={metrics['per_class'][f'class_{j}']['auc']:.4f}"
                    for j, t in enumerate(targets))


def discover_checkpoints(model_dir):
    """[(epoch, tile_path, slide_path)] for every epoch with all three periodic checkpoints (tile, slide, vq)."""
    pairs = []
    for tile_path in sorted(glob.glob(os.path.join(model_dir, 'checkpoint_tile_*.pth'))):
        m = re.search(r'checkpoint_tile_(\d+)\.pth$', tile_path)
        if not m:
            continue
        epoch = int(m.group(1))
        slide_path = os.path.join(model_dir, f'checkpoint_slide_{epoch:03d}.pth')
        vq_path = os.path.join(model_dir, f'checkpoint_vq_{epoch:03d}.pth')
        if os.path.isfile(slide_path) and os.path.isfile(vq_path):
            pairs.append((epoch, tile_path, slide_path))
    return pairs


def read_tiles(slide_obj, rows, args, transform):
    """Read and normalize the tiles of `rows` (level 0, resized to tilesize) -> (B,3,tilesize,tilesize)."""
    tiles = []
    for r in rows:
        size = int(np.round(args.tilesize * r.mult))
        img = Image.fromarray(np.array(slide_obj.read_region(
            location=(int(r.x), int(r.y)), size=(size, size), level=0
        ))).convert('RGB')
        if size != args.tilesize:
            img = img.resize((args.tilesize, args.tilesize), Image.LANCZOS)
        tiles.append(transform(img))
    return torch.stack(tiles)


def msvq_tile_outputs(msvq_model, head, H, alpha, acls, tile_score):
    """One batch, no grad: tile descriptors t (B,S*E), tile scores at (B,) and the 1x1 codes (B,)."""
    with msvq_lib.no_autocast(H):
        alpha = alpha.to(msvq_model.codebook.dtype)
        out = msvq_model.quantize(msvq_model.encode(H), train=False)
        t = head.tile_descriptors(out['parts'], alpha)
        at = alpha.mean(-1) if tile_score == 'pyramid' else acls.to(alpha.dtype)
    return t, at, out['idx'][0][:, 0]


def load_msvq(model_dir, epoch, slide_ckpt, device):
    """Tokenizer from checkpoint_vq_NNN.pth and MSVQHead from the slide checkpoint (the decoder is not needed)."""
    vq_ckpt = torch.load(os.path.join(model_dir, f'checkpoint_vq_{epoch:03d}.pth'), map_location='cpu')
    cfg = vq_ckpt['config']
    msvq_model = msvq_lib.MSVQ(cfg['D'], cfg['d'], cfg['C'], cfg['scales'], cfg['G'], cfg['beta'], cfg['phi'],
                               cfg['phi_ratio'], cfg['up_mode'])
    msvq_model.load_state_dict(vq_ckpt['msvq'])
    head = msvq_lib.MSVQHead(cfg['d'], cfg['psi_dim'], cfg['scales'], cfg['G'], n_classes=len(cfg['targets']))
    head = utils_tapfm.load_checkpoint(slide_ckpt, head, device, model_type='slide')
    return msvq_model.to(device).eval(), head.to(device).eval(), cfg


@torch.no_grad()
def predict_slide(tile_model, head, msvq_model, cfg, slide_obj, tile_rows, args, transform, device):
    """Sample K tiles; per batch keep only t and the tile score; pool across tiles after the last batch."""
    if len(tile_rows) >= args.k:
        tile_rows = tile_rows.sample(n=args.k, random_state=args.seed)
    rows = list(tile_rows.itertuples(index=False))
    ts, ats, codes = [], [], []
    for start in range(0, len(rows), args.batch_size):
        inputs = read_tiles(slide_obj, rows[start:start + args.batch_size], args, transform).to(device)
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=args.use_amp):
            _, H, alpha, acls = msvq_lib.pfm_forward_chunked(tile_model, inputs, args.pfm_batch, cfg['patch_score'],
                                                             want_cls_score=cfg['tile_score'] == 'cls')
        t, at, code = msvq_tile_outputs(msvq_model, head, H, alpha, acls, cfg['tile_score'])
        ts.append(t.cpu())
        ats.append(at.cpu())
        codes.append(code.cpu())
        del inputs, H, alpha, acls
    t, at = torch.cat(ts).to(device), torch.cat(ats).to(device)
    a = msvq_lib.MSVQHead.tile_weights(at, cfg['tau'])
    with msvq_lib.no_autocast(t):
        probs = torch.sigmoid(head.bag_logits(t, a)).cpu().numpy()[0]
    scores = dict(x=np.array([r.x for r in rows]), y=np.array([r.y for r in rows]), at=at.cpu().numpy(),
                  a=a.cpu().numpy(), code_1x1=torch.cat(codes).numpy())
    return probs, scores


def evaluate_set(tile_model, head, msvq_model, cfg, manifest, coords, args, transform, device, set_type):
    """Predict every slide of one set. Returns (per-slide predictions, metrics, per-tile scores)."""
    targets = cfg['targets']
    df = manifest[manifest.set == set_type].reset_index(drop=True)
    if args.max_slides:
        df = df.head(args.max_slides)
    preds, labels, slide_ids, tile_scores = [], [], [], []
    t0 = time.time()
    for i, row in df.iterrows():
        slide_obj = openslide.OpenSlide(os.path.join(args.slides_dir_path, row.slide + '.svs'))
        tile_rows = coords[coords.slide_id == row.slide_id]
        probs, scores = predict_slide(tile_model, head, msvq_model, cfg, slide_obj, tile_rows,
                                      args, transform, device)
        scores['slide_id'] = np.array([row.slide_id] * len(scores['at']))
        tile_scores.append(scores)
        slide_obj.close()
        preds.append(probs)
        labels.append([int(row[c]) for c in targets])
        slide_ids.append(row.slide_id)
        torch.cuda.empty_cache()
        print(f"  [{set_type}] {i+1}/{len(df)} {row.slide_id[:23]} "
              f"probs={np.round(probs, 3).tolist()} ({time.time()-t0:.0f}s)", flush=True)

    preds = np.array(preds)
    labels = np.array(labels)
    metrics = utils_tapfm.calculate_multilabel_metrics(preds, labels, threshold=None)

    out = pd.DataFrame({'slide_id': slide_ids})
    for j, c in enumerate(targets):
        out[f'{c}_label'] = labels[:, j]
        out[f'{c}_prob'] = preds[:, j]
    scores = ({k: np.concatenate([s[k] for s in tile_scores]) for k in tile_scores[0]} if tile_scores else None)
    return out, metrics, scores


def main():
    ap = argparse.ArgumentParser(description='TAPFM-MSVQ inference: evaluate every periodic checkpoint on val and test')
    ap.add_argument('--splits_csv_path', required=True, help='Manifest with the set column and the target columns')
    ap.add_argument('--tile_coords_csv_path', required=True, help='Tile coordinates: slide_id, x, y, mult')
    ap.add_argument('--slides_dir_path', required=True, help='Folder with the <slide>.svs files')
    ap.add_argument('--model_dir', required=True, help='Stage-1 output folder (training_tapfm.py --outdir)')
    ap.add_argument('--outdir', default=None, help='Default: <model_dir>/inference')
    ap.add_argument('--k', type=int, default=512, help='Tiles sampled per slide at inference')
    ap.add_argument('--batch_size', type=int, default=128, help='Tiles read and encoded at once')
    ap.add_argument('--pfm_batch', type=int, default=32, help='ViT sub-batch for the patch scores')
    ap.add_argument('--tilesize', type=int, default=224)
    ap.add_argument('--seed', type=int, default=1634)
    ap.add_argument('--use_amp', type=int, default=1)
    ap.add_argument('--sets', nargs='+', default=['val', 'test'])
    ap.add_argument('--max_slides', type=int, default=None, help='Debug: limit slides per set')
    ap.add_argument('--save_scores', action='store_true',
                    help='Write per-tile scores and 1x1 codes to scores_{set}_epochNNN.npz')
    args = ap.parse_args()
    args.use_amp = bool(args.use_amp)
    args.outdir = args.outdir or os.path.join(args.model_dir, 'inference')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.outdir, exist_ok=True)

    manifest = pd.read_csv(args.splits_csv_path)
    coords = pd.read_csv(args.tile_coords_csv_path)
    transform = build_transform()

    pairs = discover_checkpoints(args.model_dir)
    if not pairs:
        raise FileNotFoundError(f'No periodic checkpoints checkpoint_{{tile,slide,vq}}_NNN.pth in {args.model_dir}')
    print(f'Evaluating checkpoints at epochs: {[e for e, _, _ in pairs]}', flush=True)

    summary = {'k': args.k, 'checkpoints': {}}
    best = {'epoch': None, 'val_macro_auc': -1.0}
    targets = None

    for epoch, tile_ckpt, slide_ckpt in pairs:
        print(f'\n=== Checkpoint epoch {epoch} ===', flush=True)
        tile_model = utils_tapfm.load_checkpoint(tile_ckpt, utils_tapfm.get_pfm(), device, model_type='tile')
        tile_model = tile_model.to(device).eval()
        msvq_model, head, cfg = load_msvq(args.model_dir, epoch, slide_ckpt, device)
        targets = cfg['targets']

        entry = {}
        for set_type in args.sets:
            pred_df, metrics, scores = evaluate_set(tile_model, head, msvq_model, cfg, manifest, coords,
                                                    args, transform, device, set_type)
            pred_df.to_csv(os.path.join(args.outdir, f'predictions_{set_type}_epoch{epoch:03d}.csv'),
                           index=False)
            if args.save_scores and scores is not None:
                np.savez(os.path.join(args.outdir, f'scores_{set_type}_epoch{epoch:03d}.npz'), **scores)
            entry[set_type] = metrics
            print(f"  epoch {epoch} [{set_type}] macro_auc={metrics['macro_auc']:.4f} "
                  + fmt_per_class(metrics, targets), flush=True)

        summary['checkpoints'][f'epoch_{epoch}'] = entry
        if 'val' in entry and entry['val']['macro_auc'] > best['val_macro_auc']:
            best = {'epoch': epoch, 'val_macro_auc': entry['val']['macro_auc']}

        del tile_model, head, msvq_model
        torch.cuda.empty_cache()

    summary['targets'] = targets
    summary['best_checkpoint'] = best
    if best['epoch'] is not None and 'test' in summary['checkpoints'][f"epoch_{best['epoch']}"]:
        test_metrics = summary['checkpoints'][f"epoch_{best['epoch']}"]['test']
        summary['final_test_metrics'] = test_metrics
        src = os.path.join(args.outdir, f"predictions_test_epoch{best['epoch']:03d}.csv")
        if os.path.isfile(src):
            pd.read_csv(src).to_csv(os.path.join(args.outdir, 'predictions_test_best.csv'), index=False)
        print(f"\n=== FINAL (best epoch {best['epoch']}, val macro_auc={best['val_macro_auc']:.4f}) ===")
        print(f"TEST macro_auc={test_metrics['macro_auc']:.4f} " + fmt_per_class(test_metrics, targets))

    with open(os.path.join(args.outdir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=4, cls=utils_tapfm.NumpyEncoder)
    print(f"\nSaved results to {args.outdir}")


if __name__ == '__main__':
    main()
