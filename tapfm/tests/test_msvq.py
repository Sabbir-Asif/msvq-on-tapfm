"""Tests of TAPFM_MSVQ_SPEC.md §10. CPU only, float64 where a tolerance is tight.

Run from the repo root: python -m pytest tapfm/tests -q
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import msvq as M  # noqa: E402

f64 = torch.float64


# ---------------------------------------------------------------- T1 pooling
def test_pool_mean_and_mass_match_block_means_and_sums():
    torch.manual_seed(0)
    B, C, G = 2, 3, 4
    xg = torch.randn(B, C, G, G, dtype=f64)
    alpha = torch.rand(B, G * G, dtype=f64)
    a = alpha.view(B, G, G)
    for g in (1, 2, 4):
        b = G // g
        want_mean = torch.empty(B, C, g, g, dtype=f64)
        want_sum = torch.empty(B, g, g, dtype=f64)
        for r in range(g):
            for c in range(g):
                want_mean[:, :, r, c] = xg[:, :, r * b:(r + 1) * b, c * b:(c + 1) * b].mean((-1, -2))
                want_sum[:, r, c] = a[:, r * b:(r + 1) * b, c * b:(c + 1) * b].sum((-1, -2))
        torch.testing.assert_close(M.pool_mean(xg, g), want_mean, rtol=0, atol=1e-12)
        pi = M.pool_mass(alpha, g, G)
        torch.testing.assert_close(pi, want_sum.flatten(1) / alpha.sum(-1, keepdim=True), rtol=0, atol=1e-12)
        torch.testing.assert_close(pi.sum(-1), torch.ones(B, dtype=f64), rtol=0, atol=1e-12)


def test_pool_mass_matches_html_section3_example():
    alpha = torch.tensor([[0.10, 0.10, 0.30, 0.50],
                          [0.10, 0.10, 0.40, 0.60],
                          [0.20, 0.20, 0.10, 0.10],
                          [0.20, 0.20, 0.10, 0.10]], dtype=f64).view(1, 16)
    torch.testing.assert_close(M.pool_mass(alpha, 2, 4),
                               torch.tensor([[0.1176, 0.5294, 0.2353, 0.1176]], dtype=f64), rtol=0, atol=1e-4)
    torch.testing.assert_close(M.pool_mass(alpha, 4, 4)[0, 7], torch.tensor(0.1765, dtype=f64), rtol=0, atol=1e-4)


def test_grid_is_row_major_and_ungrid_inverts_it():
    G = 4
    x = torch.arange(2 * 16 * 3, dtype=f64).view(2, 16, 3)
    xg = M.grid(x, G)
    assert torch.equal(xg[1, :, 2, 1], x[1, 2 * G + 1])     # patch p = r*G + c sits at [.., r, c]
    assert torch.equal(M.ungrid(xg), x)


def test_up_from_one_cell_is_a_copy_and_identity_at_full_grid():
    xg = torch.randn(2, 3, 1, 1, dtype=f64)
    torch.testing.assert_close(M.up(xg, 4), xg.expand(2, 3, 4, 4), rtol=0, atol=1e-12)
    full = torch.randn(2, 3, 4, 4, dtype=f64)
    assert M.up(full, 4) is full


# ---------------------------------------------------------- T2 patch scores
# HTML §2 worked example: rows/columns ordered cls, p1..p4; one head, no registers (P0 = 1).
TOY_A = torch.tensor([[0.20, 0.50, 0.10, 0.10, 0.10],
                      [0.30, 0.40, 0.10, 0.10, 0.10],
                      [0.60, 0.10, 0.10, 0.10, 0.10],
                      [0.10, 0.30, 0.20, 0.30, 0.10],
                      [0.50, 0.20, 0.10, 0.10, 0.10]], dtype=f64)


def test_patch_scores_on_html_toy_matrix():
    A_rows = TOY_A[1:].view(1, 1, 4, 5)                      # the patch rows, all 5 columns
    col = torch.tensor([[0.2, 0.1333, 0.1, 0.1]], dtype=f64)
    row = torch.tensor([[0.1, 0.1, 0.2, 0.1333]], dtype=f64)
    torch.testing.assert_close(M.patch_scores(A_rows, 1, 'col'), col, rtol=0, atol=1e-4)
    torch.testing.assert_close(M.patch_scores(A_rows, 1, 'row'), row, rtol=0, atol=1e-4)
    torch.testing.assert_close(M.patch_scores(A_rows, 1), col, rtol=0, atol=1e-4)   # default is the column score


def test_patch_scores_col_and_row_have_equal_sums_and_average_heads():
    torch.manual_seed(1)
    A = torch.randn(3, 4, 16, 21, dtype=f64).softmax(-1)    # B=3, 4 heads, N=16, T=21 (P0=5)
    col, row = M.patch_scores(A, 5, 'col'), M.patch_scores(A, 5, 'row')
    torch.testing.assert_close(col.sum(-1), row.sum(-1), rtol=0, atol=1e-12)
    assert not torch.allclose(col, row)
    per_head = torch.stack([M.patch_scores(A[:, h:h + 1], 5, 'col') for h in range(4)])
    torch.testing.assert_close(col, per_head.mean(0), rtol=0, atol=1e-12)


def test_patch_scores_rejects_unknown_score():
    with pytest.raises(ValueError):
        M.patch_scores(TOY_A[1:].view(1, 1, 4, 5), 1, 'diag')


# ------------------------------------------------------------------ tiny ViT (spec §10)
def make_tiny_vit(seed=0):
    """G=4, N=16, P0=5. Weights are larger than timm's init so attention maps are far from uniform."""
    from timm.models.vision_transformer import VisionTransformer
    torch.manual_seed(seed)
    kw = dict(img_size=56, patch_size=14, embed_dim=48, depth=3, num_heads=4, reg_tokens=4,
              no_embed_class=True, class_token=True, global_pool='token', num_classes=0)
    for optional in (None, 'no_embed_class', 'class_token', 'global_pool'):   # drop keywords timm rejects
        if optional:
            kw.pop(optional)
        try:
            model = VisionTransformer(**kw)
            break
        except TypeError:
            continue
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                p.normal_(0, 0.15)
    return model.double()


def tiny_tiles(n, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, 56, 56, generator=g, dtype=f64)


def test_grid_side_checks_grid_and_scales():
    model = make_tiny_vit()
    assert M.grid_side(model, (1, 2, 4)) == 4
    with pytest.raises(ValueError):
        M.grid_side(model, (1, 3))


# -------------------------------------------------- T3 backbone equivalence
def test_backbone_forward_matches_timm_and_attention_reference():
    model = make_tiny_vit().eval()
    x = tiny_tiles(3)
    P0, N = model.num_prefix_tokens, 16
    with torch.no_grad():
        cls, patches, alpha, a_cls = M.pfm_forward_tokens_attn(model, x, ckpt=False, score='col', want_cls_score=True)
        torch.testing.assert_close(patches, model.forward_features(x)[:, P0:], rtol=0, atol=1e-5)
        torch.testing.assert_close(cls, model(x), rtol=0, atol=1e-5)

        # reference attention: timm's own non-fused path, captured with hooks
        last = model.blocks[-1]
        last.attn.fused_attn = False
        cap = {}
        h1 = last.register_forward_pre_hook(lambda m, a: cap.__setitem__('x_in', a[0]))
        h2 = last.attn.attn_drop.register_forward_hook(lambda m, a, out: cap.__setitem__('A', out))
        model(x)
        h1.remove(), h2.remove()
        ref = cap['A']                                                     # (B,H,T,T)
        A, Ac = M._attention_rows(last, cap['x_in'], P0, want_cls=True)
        torch.testing.assert_close(A, ref[:, :, P0:], rtol=0, atol=1e-6)
        torch.testing.assert_close(Ac, ref[:, :, :1], rtol=0, atol=1e-6)

        off = ref[:, :, P0:, P0:] * (1 - torch.eye(N, dtype=f64))       # patch block, self entries removed
        col_ref = off.sum(-2).mean(1) / (N - 1)
        row_ref = off.sum(-1).mean(1) / (N - 1)
        torch.testing.assert_close(alpha, col_ref, rtol=0, atol=1e-6)
        _, _, alpha_row, _ = M.pfm_forward_tokens_attn(model, x, ckpt=False, score='row')
        torch.testing.assert_close(alpha_row, row_ref, rtol=0, atol=1e-6)

        # TAPFM's tile score (--tile_score cls): CLS row over the patches, mean over heads, then over patches
        torch.testing.assert_close(a_cls, ref[:, :, 0, P0:].mean(1).mean(-1), rtol=0, atol=1e-6)


def test_chunked_nograd_forward_equals_one_pass():
    model = make_tiny_vit().eval()
    x = tiny_tiles(5)
    one = M.pfm_forward_tokens_attn(model, x, ckpt=False, want_cls_score=True)
    with torch.enable_grad():
        chunked = M.pfm_forward_chunked(model, x, chunk=2, want_cls_score=True)
    assert not any(t.requires_grad for t in chunked)
    for a, b in zip(chunked, one):
        torch.testing.assert_close(a, b.detach(), rtol=0, atol=1e-10)


# ------------------------------------------------------- T4 checkpointing
@pytest.mark.parametrize('want_cls', [False, True])
def test_checkpointing_gives_the_same_vit_gradients(want_cls):
    model = make_tiny_vit().train()
    x = tiny_tiles(2)
    grads = []
    for ckpt in (False, True):
        model.zero_grad(set_to_none=True)
        _, patches, alpha, a_cls = M.pfm_forward_tokens_attn(model, x, ckpt=ckpt, want_cls_score=want_cls)
        loss = alpha.sum() + patches.sum() + (a_cls.sum() if want_cls else 0)
        loss.backward()
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys() and len(grads[0]) == len(list(model.parameters()))
    for n in grads[0]:
        torch.testing.assert_close(grads[1][n], grads[0][n], rtol=1e-4, atol=1e-10)
    assert any(grads[1][n].abs().max() > 0 for n in grads[1] if n.startswith('blocks.0.'))


# ------------------------------------------------------------------ tokenizer and head
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

HTML_V = torch.tensor([[1.0, 0.0], [0.0, 0.8], [0.6, 0.6], [0.4, -0.2], [-0.3, 0.2], [-0.6, -0.6]], dtype=f64)
HTML_F = torch.tensor([[[0.9, 0.5], [1.1, 0.3], [0.2, 0.9], [0.4, 0.7]]], dtype=f64)
HTML_FHAT = torch.tensor([[1.0, 0.4], [1.0, 0.4], [0.3, 0.8], [0.3, 0.8]], dtype=f64)


def make_msvq(C=32, phi='conv', seed=0):
    torch.manual_seed(seed)
    return M.MSVQ(D=48, d=4, C=C, scales=(1, 2, 4), G=4, phi=phi).double()


def random_codebook_(q, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        q.codebook.copy_(torch.randn(q.codebook.shape, generator=g, dtype=f64))


def make_head(n_classes=2):
    torch.manual_seed(5)
    return M.MSVQHead(d=4, E=8, scales=(1, 2, 4), G=4, n_classes=n_classes).double()


def test_quantize_html_section5_worked_example():
    q = M.MSVQ(D=8, d=2, C=6, scales=(1, 2), G=2, phi='none').double()
    with torch.no_grad():
        q.codebook.copy_(HTML_V)
    out = q.quantize(HTML_F, train=False)
    assert out['idx'][0].tolist() == [[2]] and out['idx'][1].tolist() == [[3, 3, 4, 4]]   # words 3; 4,4,5,5 (1-based)
    torch.testing.assert_close(M.ungrid(out['parts'][0])[0], torch.full((4, 2), 0.6, dtype=f64), rtol=0, atol=1e-12)
    torch.testing.assert_close(M.ungrid(out['parts'][1])[0], HTML_FHAT, rtol=0, atol=1e-12)
    # (1/S) sum_s (1 + beta) mse(F_hat<=s, F) = 0.625 * (0.74/8 + 0.08/8)
    torch.testing.assert_close(out['loss_vq'], torch.tensor(0.0640625, dtype=f64), rtol=0, atol=1e-12)


def test_quantize_telescopes():                                                     # T5
    q = make_msvq()
    random_codebook_(q)
    with torch.no_grad():
        for phi in q.phis:                                   # a non-identity phi: the identity must still hold
            phi.conv.weight.add_(0.1 * torch.randn_like(phi.conv.weight))
    Fe = torch.randn(3, 16, 4, dtype=f64)
    out = q.quantize(Fe, train=False)
    torch.testing.assert_close(M.grid(Fe, 4), out['parts'][-1] + out['rest'], rtol=0, atol=1e-5)
    assert [tuple(i.shape) for i in out['idx']] == [(3, 1), (3, 4), (3, 16)]


def test_quantize_updates_usage_only_in_train_mode():
    q = make_msvq()
    random_codebook_(q)
    Fe = torch.randn(2, 16, 4, dtype=f64)
    q.quantize(Fe, train=False)
    assert int(q.steps) == 0 and float(q.usage_ema.abs().sum()) == 0.0
    q.quantize(Fe, train=True)
    assert int(q.steps) == 1
    assert abs(float(q.usage_ema.sum()) - 0.01 * 2 * (1 + 4 + 16)) < 1e-12   # 42 lookups, EMA from zero
    assert (q.usage_ema >= 0).all()


def test_lookup_chunked_equals_brute_force():                                       # T6
    q = make_msvq()
    random_codebook_(q)
    X = torch.randn(50, 4, dtype=f64)
    brute = F.cosine_similarity(X[:, None, :], q.codebook.detach()[None], dim=-1).argmax(-1)
    assert torch.equal(q.lookup(X, chunk=7), brute)


def test_straight_through_values_and_gradients():                                   # T7
    q = make_msvq()
    random_codebook_(q)
    Fe = torch.randn(2, 16, 4, dtype=f64, requires_grad=True)
    out = q.quantize(Fe, train=False)
    st = q.straight_through(Fe, out['parts'])
    for s in range(3):
        torch.testing.assert_close(st[s], out['parts'][s], rtol=0, atol=1e-12)
        w = torch.randn_like(st[s])
        g, = torch.autograd.grad((w * st[s]).sum(), Fe, retain_graph=True)
        torch.testing.assert_close(g, M.ungrid(w), rtol=0, atol=1e-12)


def test_phi_starts_as_identity():                                                  # T8
    x = torch.randn(2, 4, 4, 4, dtype=f64)
    torch.testing.assert_close(M.Phi(4).double()(x), x, rtol=0, atol=1e-12)


@pytest.mark.parametrize('n_tiles', [8, 1])                  # 168 vectors >= C; 21 vectors < C
def test_init_codebook_gives_finite_distinct_centres(n_tiles):                      # T9
    q = make_msvq(C=32)
    q.init_codebook_(torch.randn(n_tiles, 16, 4, dtype=f64))
    cb = q.codebook.detach()
    assert bool(q.initted) and torch.isfinite(cb).all()
    assert len(torch.unique(cb, dim=0)) >= min(32, n_tiles * 21)


def test_maybe_restart_replaces_dead_codes_and_zeros_their_moments():              # T9
    q = make_msvq(C=32)
    q.init_codebook_(torch.randn(8, 16, 4, dtype=f64))
    opt = torch.optim.AdamW(q.parameters(), lr=1e-3)
    out = q.quantize(torch.randn(4, 16, 4, dtype=f64, requires_grad=True), train=True)
    out['loss_vq'].backward()
    opt.step()
    st = opt.state[q.codebook]
    dead = torch.tensor([3, 7, 11])
    alive = torch.ones(32, dtype=torch.bool)
    alive[dead] = False
    with torch.no_grad():
        st['exp_avg'].fill_(0.5), st['exp_avg_sq'].fill_(0.5)
        q.usage_ema.fill_(1.0)
        q.usage_ema[dead] = 0.0
        q.steps.fill_(250)
    assert q.maybe_restart_(opt, out['pooled']) == 0          # not a restart step (every 100 after 200)
    q.steps.fill_(300)
    before = q.codebook.detach().clone()
    assert q.maybe_restart_(opt, out['pooled']) == 3
    cb = q.codebook.detach()
    assert torch.equal(cb[alive], before[alive])
    assert (cb[dead] != before[dead]).any(-1).all()
    assert (torch.cdist(cb[dead], torch.cat(out['pooled'])).min(-1).values < 1e-2).all()   # pooled rows + small noise
    assert (st['exp_avg'][dead] == 0).all() and (st['exp_avg_sq'][dead] == 0).all()
    assert (st['exp_avg'][alive] == 0.5).all()
    assert (q.usage_ema[dead] == 1).all()


def test_decoder_shape_and_cosine_rec_loss():
    dec = M.MSVQDecoder(d=4, D=48, N=16, width=32, heads=4, depth=2).double()
    O = dec(torch.randn(3, 4, 4, 4, dtype=f64))
    assert O.shape == (3, 16, 48) and len(dec.blocks) == 2
    H = torch.randn(3, 16, 48, dtype=f64, requires_grad=True)
    assert abs(M.rec_loss(2.0 * H.detach(), H).item()) < 1e-12      # cosine ignores length
    assert abs(M.rec_loss(-H.detach(), H).item() - 2.0) < 1e-12
    M.rec_loss(O, H).backward()
    assert H.grad is None                                            # the target is sg(H)


def test_head_tile_descriptor_html_section10_example():
    head = M.MSVQHead(d=2, E=2, scales=(1, 2), G=2, n_classes=1).double()
    head.psi = nn.Identity()                                         # identity psi, as on the page
    parts = [M.grid(torch.full((1, 4, 2), 0.6, dtype=f64), 2), M.grid(HTML_FHAT[None], 2)]
    t = head.tile_descriptors(parts, torch.tensor([[0.10, 0.30, 0.05, 0.15]], dtype=f64))
    torch.testing.assert_close(t, torch.tensor([[0.6, 0.6, 0.7667, 0.5333]], dtype=f64), rtol=0, atol=1e-4)


def test_tile_weights_html_section3_example():
    at = torch.tensor([0.2125, 0.1500, 0.1800], dtype=f64)
    torch.testing.assert_close(M.MSVQHead.tile_weights(at, 0.1), torch.tensor([0.9945, 0.0, 0.0055], dtype=f64),
                               rtol=0, atol=1e-4)
    torch.testing.assert_close(M.MSVQHead.tile_weights(at, 1.0), torch.tensor([0.5096, 0.1875, 0.3030], dtype=f64),
                               rtol=0, atol=1e-4)


def test_bag_logits_invariant_to_tile_order():                                      # T11
    head = make_head()
    t, at = torch.randn(7, 24, dtype=f64), torch.rand(7, dtype=f64)
    perm = torch.randperm(7)
    logits = head.bag_logits(t, M.MSVQHead.tile_weights(at, 0.1))
    permuted = head.bag_logits(t[perm], M.MSVQHead.tile_weights(at[perm], 0.1))
    assert logits.shape == (1, 2)
    torch.testing.assert_close(permuted, logits, rtol=0, atol=1e-6)


def test_batched_tile_descriptors_and_logits_equal_one_pass():                      # T12
    q = make_msvq()
    q.init_codebook_(torch.randn(8, 16, 4, dtype=f64))
    head = make_head()
    H, alpha = torch.randn(9, 16, 48, dtype=f64), torch.rand(9, 16, dtype=f64)

    def descriptors(Hb, ab):
        return head.tile_descriptors(q.quantize(q.encode(Hb), train=False)['parts'], ab)

    with torch.no_grad():
        t1 = descriptors(H, alpha)
        t3 = torch.cat([descriptors(H[i:i + 3], alpha[i:i + 3]) for i in range(0, 9, 3)])
        torch.testing.assert_close(t3, t1, rtol=0, atol=1e-6)
        a = M.MSVQHead.tile_weights(alpha.mean(-1), 0.1)
        torch.testing.assert_close(head.bag_logits(t3, a), head.bag_logits(t1, a), rtol=0, atol=1e-6)


def test_vq_param_groups_exclude_codebook_bias_norm_and_pos_embed_from_decay():
    q = make_msvq()
    dec = M.MSVQDecoder(d=4, D=48, N=16, width=32, heads=4, depth=1)
    decay_g, no_decay_g = M.vq_param_groups([q, dec], 1e-4)
    decay, no_decay = {id(p) for p in decay_g['params']}, {id(p) for p in no_decay_g['params']}
    assert decay_g['weight_decay'] == 1e-4 and no_decay_g['weight_decay'] == 0.0
    for p in (q.codebook, dec.pos_embed, dec.norm.weight, dec.norm.bias, q.enc[0].bias,
              dec.blocks[0].norm1.weight, q.phis[0].conv.bias):
        assert id(p) in no_decay
    for p in (q.enc[0].weight, q.enc[2].weight, dec.in_proj.weight, dec.blocks[0].attn.qkv.weight,
              q.phis[0].conv.weight):
        assert id(p) in decay
    assert len(decay) + len(no_decay) == len(list(q.parameters())) + len(list(dec.parameters()))


def test_cosine_with_warmup():
    lr, mn = 2e-4, 1e-5
    assert M.cosine_with_warmup(0, 100, 10, lr, mn) == 0.0
    assert abs(M.cosine_with_warmup(5, 100, 10, lr, mn) - 1e-4) < 1e-15
    assert abs(M.cosine_with_warmup(10, 100, 10, lr, mn) - lr) < 1e-15
    assert abs(M.cosine_with_warmup(55, 100, 10, lr, mn) - (lr + mn) / 2) < 1e-15
    assert abs(M.cosine_with_warmup(100, 100, 10, lr, mn) - mn) < 1e-15


def test_vq_loss_sends_only_the_commitment_term_to_the_encoder():
    """HTML §5 example: dL_vq/dF = (beta/S) * sum_s 2 (F - F_hat<=s) / numel = 0.03125 * (R2 + R3)."""
    q = M.MSVQ(D=8, d=2, C=6, scales=(1, 2), G=2, phi='none').double()
    with torch.no_grad():
        q.codebook.copy_(HTML_V)
    Fe = HTML_F.clone().requires_grad_(True)
    out = q.quantize(Fe, train=False)
    gF, gV = torch.autograd.grad(out['loss_vq'], [Fe, q.codebook])
    want = 0.03125 * torch.tensor([[0.2, 0.0], [0.6, -0.4], [-0.5, 0.4], [-0.1, 0.0]], dtype=f64)
    torch.testing.assert_close(gF[0], want, rtol=0, atol=1e-12)
    # codebook term: (1/S) sum_s 2 (F_hat<=s - F) / numel, summed over the cells that chose each word
    torch.testing.assert_close(gV[2], torch.tensor([-0.025, 0.0], dtype=f64), rtol=0, atol=1e-12)
    assert gV[[0, 1, 5]].abs().max() == 0                          # unused words get no gradient


# ------------------------------------------------------------------ Stage 1 (training_tapfm.py)
from types import SimpleNamespace  # noqa: E402


class RecordingOptimizer(torch.optim.SGD):
    """lr=0 SGD that keeps a copy of the gradients it is asked to apply (parameters never change)."""

    def __init__(self, params):
        super().__init__(params, lr=0.0)
        self.grads = None

    def step(self, closure=None):
        self.grads = [None if p.grad is None else p.grad.detach().clone()
                      for group in self.param_groups for p in group['params']]


def stage1_args(**kw):
    a = dict(gpu=torch.device('cpu'), use_amp=False, grad_checkpointing=1, patch_score='col', tile_score='pyramid',
             tau=0.1, lam=1.0, rec_tiles=2, rec_weight=1.0, vq_weight=1.0, restart_every=100, restart_thresh=0.01)
    a.update(kw)
    return SimpleNamespace(**a)


def stage1_parts():
    import utils_tapfm
    vit = make_tiny_vit().train()
    q = make_msvq()
    q.init_codebook_(torch.randn(8, 16, 4, dtype=f64))
    dec = M.MSVQDecoder(d=4, D=48, N=16, width=32, heads=4, depth=1).double()
    head = make_head(n_classes=2)
    crit = utils_tapfm.WeightedCrossEntropyMILLoss(class_weights=torch.tensor([0.8, 1.2]), alpha=torch.tensor([0.7, 0.6]))
    return vit, q, dec, head, crit


def end_to_end_grads(vit, q, head, crit, batches, label, args):
    """Reference: plain L_agg.backward() through ViT, tokenizer (straight-through) and head, nothing detached."""
    import training_tapfm
    vit.zero_grad(set_to_none=True), head.zero_grad(set_to_none=True)
    outs = [M.pfm_forward_tokens_attn(vit, x, ckpt=bool(args.grad_checkpointing), score=args.patch_score,
                                      want_cls_score=args.tile_score == 'cls') for x in batches]
    H, alpha = torch.cat([o[1] for o in outs]), torch.cat([o[2] for o in outs])
    acls = torch.cat([o[3] for o in outs]) if args.tile_score == 'cls' else None
    L_agg = training_tapfm.msvq_bag_forward(q, head, crit, H, alpha, acls, label, args)[0]
    L_agg.backward()
    return [p.grad.clone() for p in vit.parameters()], [p.grad.clone() for p in head.parameters()]


def tal_step_grads(vit, q, dec, head, crit, batches, label, args):
    """§7.3 as implemented: returns the gradients handed to the ViT, head and tokenizer optimizers."""
    import training_tapfm
    opts = [RecordingOptimizer(m.parameters()) for m in (vit, head)]
    vq_opt = RecordingOptimizer(list(q.parameters()) + list(dec.parameters()))
    scaler = training_tapfm.make_grad_scaler(1024, enabled=False)
    res = training_tapfm.msvq_slide_step(vit, opts[0], scaler, q, dec, head, opts[1], vq_opt, crit, batches, label, args)
    return opts[0].grads, opts[1].grads, vq_opt.grads, res


@pytest.mark.parametrize('tile_score', ['pyramid', 'cls'])
def test_tal_gives_the_end_to_end_vit_gradient(tile_score):                         # T10
    vit, q, dec, head, crit = stage1_parts()
    batches, label = [tiny_tiles(3, seed=11), tiny_tiles(3, seed=12)], torch.tensor([1.0, 0.0])
    args = stage1_args(tile_score=tile_score, lam=1.0)
    ref_vit, ref_head = end_to_end_grads(vit, q, head, crit, batches, label, args)
    vit_g, head_g, _, res = tal_step_grads(vit, q, dec, head, crit, batches, label, args)
    for got, want in zip(vit_g, ref_vit):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-8)
    for got, want in zip(head_g, ref_head):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-8)
    assert max(g.abs().max() for g in vit_g) > 0
    assert res['prediction'].shape == (1, 2) and res['codes'].numel() == 6 * 21
    assert all(np.isfinite(res[k]) for k in ('L_agg', 'L_rec', 'L_vq', 'L_feat', 'L_att'))


def test_tal_without_the_attention_term_differs():                                  # T10, lambda = 0
    vit, q, dec, head, crit = stage1_parts()
    batches, label = [tiny_tiles(3, seed=11), tiny_tiles(3, seed=12)], torch.tensor([1.0, 0.0])
    ref_vit, _ = end_to_end_grads(vit, q, head, crit, batches, label, stage1_args())
    vit_g = tal_step_grads(vit, q, dec, head, crit, batches, label, stage1_args(lam=0.0))[0]
    assert max((got - want).abs().max() for got, want in zip(vit_g, ref_vit)) > 1e-6


def test_l_agg_never_reaches_the_tokenizer_optimizer():                             # decision 7
    vit, q, dec, head, crit = stage1_parts()
    batches, label = [tiny_tiles(3, seed=11), tiny_tiles(3, seed=12)], torch.tensor([1.0, 0.0])
    tok_g = tal_step_grads(vit, q, dec, head, crit, batches, label, stage1_args(rec_weight=0.0, vq_weight=0.0))[2]
    assert max(g.abs().max() for g in tok_g) == 0
    tok_g = tal_step_grads(vit, q, dec, head, crit, batches, label, stage1_args())[2]
    assert q.codebook.grad is None and max(g.abs().max() for g in tok_g) > 0


def test_cli_defaults_are_the_pipeline_settings():
    import training_tapfm
    a = training_tapfm.get_args_parser().parse_args(['--splits_csv_path', 'm.csv', '--tile_coords_csv_path', 'c.csv',
                                                     '--slides_dir_path', 's', '--outdir', 'o', '--msvq_ckpt', 'k.pth'])
    assert (a.tau, a.lam, a.tile_score, a.patch_score) == (0.1, 1.0, 'pyramid', None)
    assert (a.vq_lr, a.rec_tiles, a.grad_scaler_init, a.max_slides) == (1e-5, 8, 1024, None)
    assert (a.nepochs, a.lr, a.k_per_gpu, a.tilesize, a.save_freq) == (20, 1e-6, 48, 224, 5)
    assert (a.use_amp, a.use_8bit_adam, a.grad_checkpointing, a.target_list) == (1, 1, 1, ['FGFR3_Binary'])


def test_save_checkpoints_vq_files_columns_and_resume(tmp_path):                   # §7.5
    import training_tapfm
    import utils_tapfm
    metrics = {'macro_auc': 0.5, 'micro_auc': 0.5, 'per_class': {'class_0': {'auc': 0.5}}}
    lin = nn.Linear(2, 2)
    opt = torch.optim.SGD(lin.parameters(), lr=0.1)
    scaler = training_tapfm.make_grad_scaler(1024, enabled=False)
    args = SimpleNamespace(outdir=str(tmp_path), target_list=['FGFR3_Binary'], save_freq=5)
    q, dec = make_msvq(), M.MSVQDecoder(d=4, D=48, N=16, width=32, heads=4, depth=1).double()
    random_codebook_(q)
    vq_opt = torch.optim.AdamW(M.vq_param_groups([q, dec], 1e-4), lr=1e-5)
    cfg = {'d': 4, 'scales': (1, 2, 4), 'patch_score': 'col', 'tile_score': 'pyramid', 'tau': 0.1, 'targets': ['FGFR3_Binary']}
    for epoch in (4, 5):
        utils_tapfm.save_checkpoints(epoch, 0.1, 0.2, metrics, lin, lin, opt, opt, scaler, args,
                                     vq_modules={'msvq': q, 'decoder': dec}, vq_optimizer=vq_opt, vq_config=cfg,
                                     vq_columns={'L_rec': 0.3, 'L_vq': 0.4, 'usage_pct': 50.0})
    for name in ('tile', 'slide', 'vq'):
        assert not os.path.exists(os.path.join(args.outdir, f'checkpoint_{name}_004.pth'))
        assert os.path.exists(os.path.join(args.outdir, f'checkpoint_{name}_005.pth'))
    lines = open(os.path.join(args.outdir, 'convergence.csv')).read().splitlines()
    assert lines[0] == 'epoch,aggregator_loss,encoder_loss,macro_auc,micro_auc,FGFR3_auc,L_rec,L_vq,usage_pct'
    assert lines[1:] == ['4,0.1,0.2,0.5,0.5,0.5,0.3,0.4,50.0', '5,0.1,0.2,0.5,0.5,0.5,0.3,0.4,50.0']
    ck = torch.load(os.path.join(args.outdir, 'checkpoint_vq.pth'))
    assert set(ck) == {'epoch', 'msvq', 'decoder', 'vq_optimizer', 'config'} and ck['config'] == cfg
    assert set(torch.load(os.path.join(args.outdir, 'checkpoint_tile.pth'))) == \
        {'epoch', 'tile_model', 'tile_optimizer', 'scaler'}

    q2, dec2 = make_msvq(seed=9), M.MSVQDecoder(d=4, D=48, N=16, width=32, heads=4, depth=1).double()
    start = utils_tapfm.restart_from_checkpoint(os.path.join(args.outdir, 'checkpoint_vq.pth'), msvq=q2, decoder=dec2,
                                                vq_optimizer=torch.optim.AdamW(M.vq_param_groups([q2, dec2], 1e-4)))
    assert start == 6 and torch.equal(q2.codebook, q.codebook) and torch.equal(dec2.pos_embed, dec.pos_embed)


# ------------------------------------------------------------------ Stage 0 (pretrain_msvq.py)
def stage0_parts():
    q = make_msvq()
    q.init_codebook_(torch.randn(8, 16, 4, dtype=f64))
    dec = M.MSVQDecoder(d=4, D=48, N=16, width=32, heads=4, depth=1).double()
    head = M.MSVQHead(d=4, E=8, scales=(1, 2, 4), G=4, n_classes=1).double()
    align = nn.Linear(3 * 8, 48).double()
    return q, dec, head, align


def stage0_args(**kw):
    a = dict(rec_weight=1.0, vq_weight=1.0, align_weight=1.0, restart_every=100, restart_warmup=200, restart_thresh=0.01)
    a.update(kw)
    return SimpleNamespace(**a)


def stage0_batch():
    g = torch.Generator().manual_seed(21)
    return (torch.randn(8, 16, 48, generator=g, dtype=f64), torch.randn(8, 48, generator=g, dtype=f64),
            torch.rand(8, 16, generator=g, dtype=f64))


def test_stage0_step_lowers_the_losses_on_a_fixed_batch():
    import pretrain_msvq
    q, dec, head, align = stage0_parts()
    opt = torch.optim.AdamW(M.vq_param_groups([q, dec, head.psi, align], 1e-4), lr=2e-3, betas=(0.9, 0.99))
    H, cls, alpha = stage0_batch()
    first = pretrain_msvq.stage0_step(q, dec, head, align, opt, H, cls, alpha, stage0_args())
    for _ in range(40):
        last = pretrain_msvq.stage0_step(q, dec, head, align, opt, H, cls, alpha, stage0_args())
    assert last['L_rec'] < first['L_rec'] and last['L_align'] < first['L_align']
    assert [tuple(i.shape) for i in last['idx']] == [(8, 1), (8, 4), (8, 16)] and int(q.steps) == 41


def test_stage0_alignment_trains_only_psi_and_the_map():
    import pretrain_msvq
    q, dec, head, align = stage0_parts()
    groups = [list(q.parameters()) + list(dec.parameters()), list(head.psi.parameters()) + list(align.parameters())]
    opt = RecordingOptimizer(groups[0] + groups[1])
    H, cls, alpha = stage0_batch()
    pretrain_msvq.stage0_step(q, dec, head, align, opt, H, cls, alpha, stage0_args(rec_weight=0.0, vq_weight=0.0))
    tok, psi = opt.grads[:len(groups[0])], opt.grads[len(groups[0]):]
    assert all(g is None or g.abs().max() == 0 for g in tok)       # alignment reads sg(F_hat)
    assert all(g is not None for g in psi) and max(g.abs().max() for g in psi) > 0


def test_code_stats_usage_and_perplexity():
    import pretrain_msvq
    usage, ppl = pretrain_msvq.code_stats([torch.tensor([2, 2, 0, 0]), torch.tensor([1, 0, 0, 3])])
    assert usage == 75.0                                            # codes 0, 1, 3 chosen at least once
    assert abs(ppl[0] - 2.0) < 1e-9 and abs(ppl[1] - 1.7548) < 1e-4   # exp(entropy) of (.5,.5) and (.25,.75)


# ------------------------------------------------------------------ inference (inference_blca.py)
@pytest.mark.parametrize('tile_score', ['pyramid', 'cls'])
def test_inference_tile_outputs_in_batches_equal_one_pass(tile_score):            # T12, inference path
    import inference_blca
    q = make_msvq()
    q.init_codebook_(torch.randn(8, 16, 4, dtype=f64))
    head = make_head()
    H, alpha, acls = torch.randn(9, 16, 48, dtype=f64), torch.rand(9, 16, dtype=f64), torch.rand(9, dtype=f64)
    one = inference_blca.msvq_tile_outputs(q, head, H, alpha, acls, tile_score)
    batches = [inference_blca.msvq_tile_outputs(q, head, H[i:i + 3], alpha[i:i + 3], acls[i:i + 3], tile_score)
               for i in range(0, 9, 3)]
    for j in range(3):
        torch.testing.assert_close(torch.cat([b[j] for b in batches]), one[j], rtol=0, atol=1e-6)
    torch.testing.assert_close(one[1], alpha.mean(-1) if tile_score == 'pyramid' else acls, rtol=0, atol=1e-12)
    assert one[0].shape == (9, 24) and one[2].shape == (9,) and int(q.steps) == 0   # quantize(train=False)


def test_discover_checkpoints_needs_the_vq_file(tmp_path):
    import inference_blca
    for name in ('checkpoint_tile_005.pth', 'checkpoint_slide_005.pth',
                 'checkpoint_tile_010.pth', 'checkpoint_slide_010.pth', 'checkpoint_vq_010.pth'):
        (tmp_path / name).write_bytes(b'')
    assert [p[0] for p in inference_blca.discover_checkpoints(str(tmp_path))] == [10]
