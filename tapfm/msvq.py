"""TAPFM-MSVQ building blocks (spec: TAPFM_MSVQ_SPEC.md §5, math: resources/tapfm_msvq_math.html).

Patch p of a G x G grid is stored row-major (r = p // G, c = p % G), the order of timm's
flatten(2).transpose(1, 2).
"""
import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import Block
from torch.utils.checkpoint import checkpoint

DEFAULT_PATCH_SCORE = "col"            # decision 2; "row" also supported (ablation)
SCALES = (1, 2, 4, 8, 16)
CODE_DIM, CODEBOOK_SIZE, PSI_DIM = 16, 8192, 256
DEC_WIDTH, DEC_HEADS, DEC_DEPTH, DEC_MLP_RATIO = 768, 12, 3, 4.0
VQ_BETA, PHI_RATIO = 0.25, 0.5


def no_autocast(t):
    """Context that disables autocast on the device of tensor t (the tokenizer, head and losses run in fp32)."""
    return torch.autocast(device_type=t.device.type, enabled=False)


def at_least_fp32(t):
    """fp16 -> fp32; fp32 and fp64 unchanged (the spec's .float(), without downcasting float64 tests)."""
    return t.to(torch.promote_types(t.dtype, torch.float32))


def grid_side(model, scales=SCALES):
    """G of the ViT's patch grid, checking G*G == N and that every scale divides G."""
    G = model.patch_embed.grid_size[0]
    N = model.patch_embed.num_patches
    if G * G != N or any(G % g for g in scales):
        raise ValueError(f"patch grid {G}x{G} (N={N}) does not fit scales {tuple(scales)}")
    return G


# ------------------------------------------------------------------ pooling helpers (fp32)
def grid(x, G):
    """(B,N,C) -> (B,C,G,G)."""
    B, N, C = x.shape
    return x.transpose(1, 2).reshape(B, C, G, G)


def ungrid(x):
    """(B,C,g,g) -> (B,g*g,C)."""
    return x.flatten(2).transpose(1, 2)


def pool_mean(xg, g):
    """(B,C,G,G) -> (B,C,g,g) block means."""
    return xg if g == xg.shape[-1] else F.adaptive_avg_pool2d(xg, g)


def pool_mass(alpha, g, G):
    """(B,N) patch scores -> (B,g*g) cell weights: each cell's share of the tile's total score."""
    a = alpha.reshape(alpha.shape[0], 1, G, G)
    s = F.avg_pool2d(a, G // g) * (G // g) ** 2 if g < G else a
    s = s.flatten(1)
    return s / s.sum(-1, keepdim=True).clamp_min(1e-12)


def up(xg, G, mode="bicubic"):
    """(B,C,g,g) -> (B,C,G,G)."""
    if xg.shape[-1] == G:
        return xg
    return F.interpolate(xg, size=(G, G), mode=mode, align_corners=False)


# ------------------------------------------------------------------ patch attention scores
def patch_scores(A, P0, score=DEFAULT_PATCH_SCORE):
    """A: (B,H,N,T) softmax attention of the N patch rows over all T tokens. Returns alpha (B,N).

    col: attention patch p receives from the other patches; row: attention p gives to them.
    CLS/register columns and the self entry are left out; heads are averaged.
    """
    N = A.shape[-2]
    App = A[..., P0:]                                  # (B,H,N,N)
    diag = App.diagonal(dim1=-2, dim2=-1)              # (B,H,N)
    if score == "col":
        alpha = (App.sum(-2) - diag) / (N - 1)
    elif score == "row":
        alpha = (App.sum(-1) - diag) / (N - 1)
    else:
        raise ValueError(f"unknown patch score {score!r}; use 'col' or 'row'")
    return alpha.mean(1)


def _attention_rows(block, x_in, P0, want_cls=False):
    """Recompute `block`'s softmax attention from its input x_in (B,T,D), in fp32 or wider.

    Returns A (B,H,N,T), the patch rows over all tokens, and Ac (B,H,1,T), the CLS row (None unless want_cls).
    """
    attn = block.attn
    B, T, D = x_in.shape
    Hh = attn.num_heads
    qkv = attn.qkv(block.norm1(x_in)).reshape(B, T, 3, Hh, D // Hh).permute(2, 0, 3, 1, 4)
    q, k = qkv[0], qkv[1]
    if hasattr(attn, "q_norm"):
        q = attn.q_norm(q)
    if hasattr(attn, "k_norm"):
        k = attn.k_norm(k)
    with no_autocast(x_in):              # under fp16 autocast a cast alone would not keep the matmul in fp32
        q, kt = at_least_fp32(q), at_least_fp32(k).transpose(-2, -1)
        A = ((q[:, :, P0:] @ kt) * attn.scale).softmax(-1)
        Ac = ((q[:, :, :1] @ kt) * attn.scale).softmax(-1) if want_cls else None
    return A, Ac


def _scores(block, x_in, P0, score, want_cls_score):
    """Patch scores alpha (B,N) and, if asked, TAPFM's CLS tile score a_cls (B,) (TAPFM Eq. 1)."""
    A, Ac = _attention_rows(block, x_in, P0, want_cls_score)
    alpha = patch_scores(A, P0, score)
    a_cls = Ac[..., 0, P0:].mean(-1).mean(1) if want_cls_score else None
    return alpha, a_cls


def pfm_forward_tokens_attn(model, x, ckpt: bool, score: str = DEFAULT_PATCH_SCORE,
                            want_cls_score: bool = False):
    """Returns cls (B,D), patches (B,N,D), alpha (B,N) fp32, a_cls (B,) fp32 or None.

    Mirrors timm's VisionTransformer.forward_features. With ckpt, blocks[:-1] and the score computation are
    recomputed in the backward pass (non-reentrant checkpoints); model.set_grad_checkpointing is not used.
    """
    x = model.patch_embed(x)
    x = model._pos_embed(x)
    x = model.patch_drop(x)
    x = model.norm_pre(x)
    for blk in model.blocks[:-1]:
        x = checkpoint(blk, x, use_reentrant=False) if ckpt else blk(x)
    x_in = x
    tokens = model.norm(model.blocks[-1](x_in))
    cls = model.forward_head(tokens)
    P0 = model.num_prefix_tokens
    patches = tokens[:, P0:]
    if ckpt and torch.is_grad_enabled():
        alpha, a_cls = checkpoint(_scores, model.blocks[-1], x_in, P0, score, want_cls_score, use_reentrant=False)
    else:
        alpha, a_cls = _scores(model.blocks[-1], x_in, P0, score, want_cls_score)
    return cls, patches, alpha, a_cls


@torch.no_grad()
def pfm_forward_chunked(model, x, chunk=32, score=DEFAULT_PATCH_SCORE, want_cls_score=False):
    """No-grad pfm_forward_tokens_attn in sub-batches of `chunk` tiles (Stage 0, inference)."""
    outs = [pfm_forward_tokens_attn(model, x[i:i + chunk], ckpt=False, score=score, want_cls_score=want_cls_score)
            for i in range(0, len(x), chunk)]
    return tuple(torch.cat([o[j] for o in outs]) if outs[0][j] is not None else None for j in range(4))


# ------------------------------------------------------------------ tokenizer
def _init_weights_(module):
    """Linear: trunc_normal(.02) weights, zero biases. LayerNorm: weight 1, bias 0."""
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


class Phi(nn.Module):
    """VAR's phi: (1 - rho) h + rho Conv3x3(h). Identity at the start: centre tap = I, other taps and bias 0."""

    def __init__(self, d, rho=PHI_RATIO):
        super().__init__()
        self.rho = rho
        self.conv = nn.Conv2d(d, d, 3, padding=1, bias=True)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, :, 1, 1] = torch.eye(d)
            self.conv.bias.zero_()

    def forward(self, h):
        return (1 - self.rho) * h + self.rho * self.conv(h)


class MSVQ(nn.Module):
    """MLP encoder + multi-scale residual quantizer with one shared codebook (VAR loop, PathVQ cosine lookup)."""

    def __init__(self, D, d=CODE_DIM, C=CODEBOOK_SIZE, scales=SCALES, G=16, beta=VQ_BETA, phi="conv",
                 rho=PHI_RATIO, up_mode="bicubic"):
        super().__init__()
        if phi not in ("conv", "none"):
            raise ValueError(f"phi must be 'conv' or 'none', got {phi!r}")
        if any(G % g for g in scales):
            raise ValueError(f"every scale must divide the grid side {G}: {tuple(scales)}")
        self.D, self.d, self.C, self.scales, self.G = D, d, C, tuple(scales), G
        self.beta, self.up_mode = beta, up_mode
        self.enc = nn.Sequential(nn.Linear(D, D), nn.Tanh(), nn.Linear(D, d))
        _init_weights_(self.enc)
        self.codebook = nn.Parameter(torch.zeros(C, d))
        self.register_buffer("initted", torch.tensor(False))
        self.phis = nn.ModuleList([Phi(d, rho) if phi == "conv" else nn.Identity() for _ in self.scales])
        self.register_buffer("usage_ema", torch.zeros(C))
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))

    def encode(self, H):
        """(B,N,D) -> F (B,N,d), in the module's dtype (fp32) with autocast off."""
        with no_autocast(H):
            return self.enc(H.to(self.codebook.dtype))

    @torch.no_grad()
    def lookup(self, X, chunk=4096):
        """(M,d) -> (M,) index of the nearest word by cosine, in chunks of `chunk` rows."""
        cb = F.normalize(self.codebook, dim=-1)
        Xn = F.normalize(X, dim=-1)
        return torch.cat([(Xn[i:i + chunk] @ cb.T).argmax(-1) for i in range(0, len(Xn), chunk)])

    def quantize(self, Fe, train: bool):
        """Fe (B,N,d) encoder output -> dict(parts, idx, loss_vq, pooled, rest).

        parts[s] (B,d,G,G) is the partial sum F_hat<=s; the loop runs on sg(F), as VAR's f_no_grad.
        Usage statistics are updated only when train is True.
        """
        B, G, d = Fe.shape[0], self.G, self.d
        with no_autocast(Fe):
            f = grid(Fe, G)
            f_ng = f.detach()
            rest = f_ng.clone()
            fhat = torch.zeros_like(f)
            loss = 0.
            parts, idx_list, pooled = [], [], []
            for s, g in enumerate(self.scales):
                X = pool_mean(rest, g)                                          # (B,d,g,g)
                Xf = ungrid(X).reshape(-1, d)                                   # (B*g*g,d)
                idx = self.lookup(Xf)
                Cs = self.codebook[idx].view(B, g, g, d).permute(0, 3, 1, 2)   # raw words, grad -> codebook
                h = self.phis[s](up(Cs, G, self.up_mode))                       # (B,d,G,G)
                fhat = fhat + h
                rest = rest - h.detach()
                loss = loss + self.beta * F.mse_loss(fhat.detach(), f) + F.mse_loss(fhat, f_ng)
                parts.append(fhat)
                idx_list.append(idx.view(B, g * g))
                pooled.append(Xf.detach())
            loss = loss / len(self.scales)
            if train:                                                           # all scales together
                hits = torch.bincount(torch.cat([i.flatten() for i in idx_list]), minlength=self.C)
                self.usage_ema.mul_(0.99).add_(hits.to(self.usage_ema.dtype), alpha=0.01)
                self.steps += 1
        return dict(parts=parts, idx=idx_list, loss_vq=loss, pooled=pooled, rest=rest)

    def straight_through(self, Fe, parts):
        """F + sg(F_hat<=s - F) for every partial sum: values of parts, gradient copied onto F."""
        f = grid(Fe, self.G)
        return [f + (p - f).detach() for p in parts]

    @torch.no_grad()
    def init_codebook_(self, Fe, max_vectors=200_000, iters=10, seed=1634, chunk=4096):
        """Spherical k-means on Laplacian-pyramid residuals of Fe (M,N,d); centres are plain member means."""
        G, d, C = self.G, self.d, self.C
        rest = grid(Fe.to(self.codebook), G)
        vecs = []
        for g in self.scales:                                                   # phi = identity, no quantization
            X = pool_mean(rest, g)
            vecs.append(ungrid(X).reshape(-1, d))
            rest = rest - up(X, G, self.up_mode)
        V = torch.cat(vecs)
        gen = torch.Generator().manual_seed(seed)
        if len(V) > max_vectors:
            V = V[torch.randperm(len(V), generator=gen)[:max_vectors].to(V.device)]
        start = torch.randperm(len(V), generator=gen)[:C]
        if len(start) < C:                                  # fewer vectors than words: the rest with replacement
            start = torch.cat([start, torch.randint(len(V), (C - len(start),), generator=gen)])
        centers = V[start.to(V.device)].clone()
        Vn = F.normalize(V, dim=-1)
        for _ in range(iters):
            cn = F.normalize(centers, dim=-1)
            assign = torch.cat([(Vn[i:i + chunk] @ cn.T).argmax(-1) for i in range(0, len(V), chunk)])
            sums = torch.zeros_like(centers).index_add_(0, assign, V)
            counts = torch.bincount(assign, minlength=C)
            full = counts > 0                               # empty clusters keep their previous centre
            centers[full] = sums[full] / counts[full].unsqueeze(-1).to(V.dtype)
        self.codebook.data.copy_(centers)
        self.initted.fill_(True)

    @torch.no_grad()
    def maybe_restart_(self, optimizer, pooled, every=100, warmup=200, thresh=0.01):
        """Replace words whose usage EMA fell below thresh by pooled residuals (+ small noise). Returns the count."""
        step = int(self.steps)
        if not (step > warmup and step % every == 0):
            return 0
        dead = (self.usage_ema < thresh).nonzero(as_tuple=True)[0]
        if len(dead) == 0:
            return 0
        rows = torch.cat(pooled)
        if len(rows) >= len(dead):
            pick = torch.randperm(len(rows), device=rows.device)[:len(dead)]
        else:
            pick = torch.randint(len(rows), (len(dead),), device=rows.device)
        rows = rows[pick]
        rows = rows + torch.randn_like(rows) * (1e-3 * rows.std())
        self.codebook.data[dead] = rows.to(self.codebook.dtype)
        self.usage_ema[dead] = 1.0
        state = optimizer.state.get(self.codebook, {}) if optimizer is not None else {}
        for key in ("exp_avg", "exp_avg_sq"):
            if key in state:
                state[key][dead] = 0
        return len(dead)


class MSVQDecoder(nn.Module):
    """PathVQ App. A.3 + BEiT v2 VQ-KD decoder blocks: Linear d->width, pos-emb, Blocks, LN, Linear width->D."""

    def __init__(self, d=CODE_DIM, D=1536, N=256, width=DEC_WIDTH, heads=DEC_HEADS, depth=DEC_DEPTH,
                 mlp_ratio=DEC_MLP_RATIO):
        super().__init__()
        self.in_proj = nn.Linear(d, width)
        self.pos_embed = nn.Parameter(torch.zeros(1, N, width))
        self.blocks = nn.ModuleList([Block(dim=width, num_heads=heads, mlp_ratio=mlp_ratio, qkv_bias=True,
                                           norm_layer=partial(nn.LayerNorm, eps=1e-6)) for _ in range(depth)])
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.out_proj = nn.Linear(width, D)
        _init_weights_(self)
        nn.init.trunc_normal_(self.pos_embed, std=.02)

    def forward(self, fhat_st):
        """(B,d,G,G) -> (B,N,D)."""
        x = self.in_proj(ungrid(fhat_st)) + self.pos_embed
        for b in self.blocks:
            x = b(x)
        return self.out_proj(self.norm(x))


def rec_loss(O, H):
    """Mean over patches of 1 - cos(O, sg(H))."""
    return (1 - F.cosine_similarity(O, H.detach().to(O.dtype), dim=-1)).mean()


# ------------------------------------------------------------------ classifier head (theta_head)
class MSVQHead(nn.Module):
    """psi per cell, cell weights pi per scale -> tile descriptor t (S*E); TAPFM tile weights -> bag logits."""

    def __init__(self, d=CODE_DIM, E=PSI_DIM, scales=SCALES, G=16, n_classes=1):
        super().__init__()
        self.scales, self.G = tuple(scales), G
        self.psi = nn.Sequential(nn.Linear(d, E), nn.GELU(), nn.Linear(E, E))
        self.norm = nn.LayerNorm(len(self.scales) * E)
        self.fc = nn.Linear(len(self.scales) * E, n_classes)
        _init_weights_(self)

    def tile_descriptors(self, parts, alpha):
        """parts: S x (B,d,G,G) partial sums; alpha: (B,N) patch scores -> t (B, S*E)."""
        us = []
        for s, g in enumerate(self.scales):
            Y = ungrid(pool_mean(parts[s], g))                     # (B,g*g,d)
            pi = pool_mass(alpha, g, self.G)                       # (B,g*g)
            us.append((pi.unsqueeze(-1) * self.psi(Y)).sum(1))     # (B,E)
        return torch.cat(us, -1)

    @staticmethod
    def tile_weights(at, tau):
        """(K,) tile scores -> (K,) weights: TAPFM's min-max then softmax(/tau) across the bag."""
        m = (at - at.min()) / (at.max() - at.min() + 1e-8)
        return torch.softmax(m / tau, 0)

    def bag_logits(self, t, a):
        """t (K,S*E), a (K,) -> (1,J)."""
        Z = (a.unsqueeze(-1) * t).sum(0, keepdim=True)
        return self.fc(self.norm(Z))


# ------------------------------------------------------------------ optimizer groups and LR schedule
def vq_param_groups(modules, weight_decay):
    """No decay for 1-D params, biases, pos_embed, the codebook and LayerNorm params; decay for the rest."""
    decay, no_decay, seen = [], [], set()
    for module in modules:
        for mod in module.modules():
            for name, p in mod.named_parameters(recurse=False):
                if not p.requires_grad or id(p) in seen:
                    continue
                seen.add(id(p))
                if (p.ndim <= 1 or name.endswith("bias") or name in ("pos_embed", "codebook")
                        or isinstance(mod, nn.LayerNorm)):
                    no_decay.append(p)
                else:
                    decay.append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.}]


def cosine_with_warmup(step, total, warmup, lr, min_lr):
    """Linear 0 -> lr over `warmup` steps, then cosine lr -> min_lr at `total`."""
    if step < warmup:
        return lr * step / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * t))
