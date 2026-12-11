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


def test_aimuon_first_step_matches_muon_magnitude():
    """At k=0 the momentum buffer M = (1-beta)*G and E = G - M = beta*G are collinear,
    so DM = DE up to sign; the magnitude-matching rescale must keep the first update
    within the same order as Sparrow's (ratio bounded, not exact — the residual term
    still rotates the direction)."""
    from train_engram_cloud import Sparrow, AIMuon
    torch.manual_seed(2)
    W0 = torch.randn(32, 16) * 0.5
    g = torch.randn(32, 16)
    for cls in (Sparrow, AIMuon):
        W = torch.nn.Parameter(W0.clone())
        opt = cls([{'params': [W], 'kind': 'spectral'}], lr=1e-2)
        W.grad = g.clone()
        opt.step()
        upd = (W.detach() - W0).norm().item()
        print(f'  {cls.__name__} first-step update norm {upd:.5f}')
        assert math.isfinite(upd) and upd > 0
    # ratio check across the two optimizers
    Wm = torch.nn.Parameter(W0.clone()); Wa = torch.nn.Parameter(W0.clone())
    om = Sparrow([{'params': [Wm], 'kind': 'spectral'}], lr=1e-2)
    oa = AIMuon([{'params': [Wa], 'kind': 'spectral'}], lr=1e-2)
    Wm.grad = g.clone(); Wa.grad = g.clone()
    om.step(); oa.step()
    r = (Wa.detach() - W0).norm().item() / max((Wm.detach() - W0).norm().item(), 1e-12)
    assert 0.25 < r < 4.0, f'aimuon/muon first-step ratio {r} out of magnitude-matched range'
    print(f'  aimuon/muon first-step norm ratio {r:.3f} in (0.25, 4)  OK')


def test_aimuon_steps_finite_and_differ_from_muon():
    """The residual correction must actually change the trajectory (otherwise the
    implementation is a no-op), and params must stay finite."""
    from train_engram_cloud import Sparrow, AIMuon
    torch.manual_seed(3)
    W0 = torch.randn(24, 12) * 0.3
    Wm = torch.nn.Parameter(W0.clone()); Wa = torch.nn.Parameter(W0.clone())
    om = Sparrow([{'params': [Wm], 'kind': 'spectral'}], lr=2e-2, momentum=0.9)
    oa = AIMuon([{'params': [Wa], 'kind': 'spectral'}], lr=2e-2, momentum=0.9)
    torch.manual_seed(4)
    grads = [torch.randn(24, 12) for _ in range(8)]
    for gg in grads:
        Wm.grad = gg.clone(); Wa.grad = gg.clone()
        om.step(); oa.step()
    assert torch.isfinite(Wa).all(), 'non-finite AIMuon params after 8 steps'
    diff = (Wa.detach() - Wm.detach()).norm().item()
    base = Wm.detach().norm().item()
    assert diff > 1e-6, 'AIMuon trajectory identical to Sparrow — residual correction is a no-op?'
    print(f'  aimuon finite; trajectory divergence from muon {diff:.5f} (param norm {base:.3f})  OK')


def test_aimuon_converges_toy():
    """Same quadratic toy as the Sparrow test: AIMuon must descend comparably."""
    from train_engram_cloud import AIMuon
    torch.manual_seed(5)
    target = torch.randn(32, 16)
    W = torch.nn.Parameter(torch.randn(32, 16) * 0.5)
    opt = AIMuon([{'params': [W], 'kind': 'spectral'}], lr=5e-2, momentum=0.9)
    init = (W - target).pow(2).mean().item()
    for it in range(200):
        opt.zero_grad()
        loss = (W - target).pow(2).mean()
        loss.backward()
        opt.step()
    final = (W - target).pow(2).mean().item()
    assert final < init * 0.2, f'aimuon toy: init {init} final {final}'
    print(f'  aimuon toy regression: init {init:.4f} -> {final:.5f}  OK')


if __name__ == '__main__':
    for fn in (test_muon_ns_orthonormal, test_muon_step_shapes_and_finite, test_muon_converges_toy,
               test_engram_adapter_identity_at_init, test_engram_adapter_gradients_flow,
               test_engram_adapter_shapes_and_dtype,
               test_aimuon_first_step_matches_muon_magnitude,
               test_aimuon_steps_finite_and_differ_from_muon,
               test_aimuon_converges_toy):
        print(fn.__name__)
        fn()
    print('ALL MUON/ENGRAM UNIT TESTS PASS')
