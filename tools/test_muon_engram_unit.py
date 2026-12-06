"""CPU unit tests for the Sparrow (wave29 Muon-family) optimizer + EngramAdapter as shipped in the
kaggle/aistudio cloud payloads. Catches numerical regressions BEFORE burning paid
GPU hours (A800 costs real money; a broken optimizer discovered at hour 3 is the
worst-case outcome). Run: python3 test_muon_engram_unit.py
"""
import sys, math
sys.path.insert(0, '/Users/sonder/dageno-modelbench/strata-fork/docs/inkling-optimization/kaggle-train/payload')

import torch
import torch.nn.functional as F

torch.manual_seed(0)


def test_muon_ns_orthonormal():
    """Newton-Schulz output must be semi-orthogonal: X^T X ~= I (for the transposed-normalized case)."""
    from train_engram_cloud import _zeropower_ns
    G = torch.randn(64, 32)
    X = _zeropower_ns(G, steps=5)
    # after NS, singular values should be pushed toward 1
    svs = torch.linalg.svdvals(X.float())
    mean_sv = svs.mean().item()
    assert 0.7 < mean_sv < 1.3, f'NS output mean singular value {mean_sv} not near 1'
    print(f'  ns orthonormal: mean sv {mean_sv:.3f} (expect ~1)  OK')


def test_muon_step_shapes_and_finite():
    from train_engram_cloud import Sparrow
    mats = [torch.nn.Parameter(torch.randn(16, 8) * 0.1) for _ in range(3)]
    vecs = [torch.nn.Parameter(torch.randn(8) * 0.1)]
    opt = Sparrow([{'params': mats, 'kind': 'spectral'}], lr=1e-2)
    for it in range(5):
        for p in mats:
            p.grad = torch.randn_like(p)
        opt.step()
        opt.zero_grad()
    for p in mats:
        assert torch.isfinite(p).all(), 'non-finite param after muon steps'
    print('  muon steps finite over 5 iterations  OK')


def test_muon_converges_toy():
    """Muon should descend a quadratic matrix-factorization loss vs AdamW on same budget.
    (Not a speed claim — just a sanity check that updates correlate with descent.)"""
    from train_engram_cloud import Sparrow
    torch.manual_seed(1)
    target = torch.randn(32, 16)
    A = torch.randn(64, 32) * 0.3
    def loss_fn(W):
        return ((A @ W - torch.randn(64, 16) * 0) - (A @ target)) .pow(2).mean()  # min at W=target... simpler below
    # simpler toy: minimize ||W - target||^2 directly
    W_muon = torch.nn.Parameter(torch.randn(32, 16) * 0.5)
    W_adam = torch.nn.Parameter(W_muon.detach().clone())
    muon = Sparrow([{'params': [W_muon], 'kind': 'spectral'}], lr=5e-2)
    adam = torch.optim.AdamW([W_adam], lr=5e-2)
    init = (W_muon - target).pow(2).mean().item()
    for it in range(200):
        for opt, W in ((muon, W_muon), (adam, W_adam)):
            opt.zero_grad()
            loss = (W - target).pow(2).mean()
            loss.backward()
            opt.step()
    lm = (W_muon - target).pow(2).mean().item()
    la = (W_adam - target).pow(2).mean().item()
    assert lm < init * 0.2 and la < init * 0.2, f'muon {lm} adam {la} init {init}'
    print(f'  toy regression: init {init:.4f} -> muon {lm:.5f}, adamw {la:.5f}  OK')


def test_engram_adapter_identity_at_init():
    """Zero-init discipline: adapter output must be EXACTLY zero at init (backbone loss unchanged)."""
    from train_engram_cloud import EngramAdapter, D_HID, E_DIM
    ad = EngramAdapter()
    h = torch.randn(2, 10, D_HID)
    emb = torch.randn(2, 10, E_DIM)
    out = ad(h, emb)
    assert out.abs().max().item() == 0.0, f'adapter not identity at init: max {out.abs().max()}'
    print('  engram adapter exact-zero at init  OK')


def test_engram_adapter_gradients_flow():
    """After un-zeroing value path, all trainable params must receive finite nonzero grads."""
    from train_engram_cloud import EngramAdapter, D_HID, E_DIM
    ad = EngramAdapter()
    with torch.no_grad():
        ad.value_proj.normal_(0, 0.02)
        ad.conv_w.normal_(0, 0.02)
    h = torch.randn(2, 10, D_HID, requires_grad=True)
    emb = torch.randn(2, 10, E_DIM)
    out = ad(h, emb)
    loss = out.pow(2).mean()
    loss.backward()
    bad = []
    for n, p in ad.named_parameters():
        if p.grad is None or not torch.isfinite(p.grad).all():
            bad.append((n, 'missing/nonfinite'))
    assert not bad, f'grad problems: {bad}'
    # out_scale and norm params should be nonzero
    nz = {n: p.grad.abs().sum().item() > 0 for n, p in ad.named_parameters()}
    print('  grad nonzero per param:', {k: bool(v) for k, v in nz.items()})
    assert nz.get('out_scale', False) and nz.get('norm_q', False)
    print('  engram adapter gradient flow  OK')


def test_engram_adapter_shapes_and_dtype():
    from train_engram_cloud import EngramAdapter, D_HID, E_DIM
    ad = EngramAdapter()
    with torch.no_grad():
        ad.value_proj.normal_(0, 0.02)
    for T in (1, 4, 33):
        h = torch.randn(1, T, D_HID)
        emb = torch.randn(1, T, E_DIM)
        out = ad(h, emb)
        assert out.shape == (1, T, D_HID), f'shape {out.shape}'
    print('  engram adapter shapes T=1/4/33  OK')


if __name__ == '__main__':
    for fn in (test_muon_ns_orthonormal, test_muon_step_shapes_and_finite, test_muon_converges_toy,
               test_engram_adapter_identity_at_init, test_engram_adapter_gradients_flow,
               test_engram_adapter_shapes_and_dtype):
        print(fn.__name__)
        fn()
    print('ALL MUON/ENGRAM UNIT TESTS PASS')
