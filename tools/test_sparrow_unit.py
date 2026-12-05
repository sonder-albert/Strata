"""CPU unit tests for the Sparrow reimplementation (paper-pseudocode derivation).
Run: python3 test_sparrow_unit.py
"""
import sys
sys.path.insert(0, '/Users/sonder/dageno-modelbench/strata-fork/tools')
import torch
from sparrow import Sparrow, _row_norm, _row_clip, _zeropower_ns, assign_kinds

torch.manual_seed(0)


def test_row_ops():
    G = torch.randn(8, 4)
    rn = _row_norm(G, 1.0)
    assert torch.allclose(rn.norm(dim=-1), torch.ones(8), atol=1e-5), 'row norms must be exactly r'
    Gbig = torch.randn(8, 4) * 5
    rc = _row_clip(Gbig, 1.0)
    assert (rc.norm(dim=-1) <= 1.0 + 1e-5).all(), 'row clip caps at r'
    Gsmall = torch.randn(8, 4) * 0.01
    rc2 = _row_clip(Gsmall, 1.0)
    assert torch.allclose(rc2, Gsmall, atol=1e-6), 'rows under r unchanged by clip'
    print('  row ops exact  OK')


def test_direction_kinds():
    p = torch.nn.Parameter(torch.randn(16, 4))  # tall m>d
    sp = Sparrow([{'params': [p], 'kind': 'gate_value'}])
    G = torch.randn(16, 4)
    m, d = 16, 4
    s = 1.0
    r = s * min(1.0, (d / m) ** 0.5)
    D = sp.direction(G, 'gate_value', s, (m, d))
    row_norms = D.norm(dim=-1)
    assert (row_norms <= r * s / s + 1e-3).all() or (row_norms <= r + 1e-3).all(), f'gate_value rows must respect clip: {row_norms.max()} vs r {r}'
    Dr = sp.direction(G, 'row', s, (m, d))
    assert torch.allclose(Dr.norm(dim=-1), torch.full((m,), r), atol=1e-4), 'row kind exact norm'
    Ds = sp.direction(G, 'spectral', s, (m, d))
    svs = torch.linalg.svdvals(Ds / s)
    assert 0.5 < svs.mean().item() < 1.5, 'spectral direction near-orthogonal'
    print(f'  directions: row exact-norm, gate_value clipped (max {row_norms.max():.3f} vs r {r:.3f}), spectral orthogonal  OK')


def test_sparrow_step_and_convergence():
    torch.manual_seed(1)
    target = torch.randn(32, 16)
    W = torch.nn.Parameter(torch.randn(32, 16) * 0.5)
    sp = Sparrow([{'params': [W], 'kind': 'spectral'}], lr=0.02, momentum=0.9)
    init = (W - target).pow(2).mean().item()
    for _ in range(300):
        sp.zero_grad()
        loss = (W - target).pow(2).mean()
        loss.backward()
        sp.step()
    fin = (W - target).pow(2).mean().item()
    assert fin < init * 0.3, f'no convergence: {init} -> {fin}'
    assert torch.isfinite(W).all()
    print(f'  convergence toy: {init:.4f} -> {fin:.5f}  OK')


def test_square_degenerates_to_muon():
    """On square matrices, spectral direction = muon NS output scaled — same object."""
    G = torch.randn(8, 8)
    sp = Sparrow([{'params': [torch.nn.Parameter(torch.randn(8, 8))], 'kind': 'spectral'}])
    D1 = sp.direction(G, 'spectral', 1.0, (8, 8))
    D2 = _zeropower_ns(G, 5) * 1.0
    assert torch.allclose(D1, D2, atol=1e-5), 'spectral must equal plain NS orthogonalization'
    print('  square spectral == muon NS  OK')


def test_assign_kinds():
    ps = [
        ('layers.0.attn.gate_proj.weight', torch.nn.Parameter(torch.randn(4, 4))),
        ('layers.0.mlp.gate.weight', torch.nn.Parameter(torch.randn(4, 4))),
        ('layers.0.attn.o_proj.weight', torch.nn.Parameter(torch.randn(4, 4))),
    ]
    groups = assign_kinds(ps, attn_gate_names=('attn.gate',), swiglu_gv_names=('mlp.gate',))
    kinds = sorted(g['kind'] for g in groups)
    assert kinds == ['gate_value', 'row', 'spectral'], kinds
    print('  assign_kinds routing  OK')


if __name__ == '__main__':
    for fn in (test_row_ops, test_direction_kinds, test_sparrow_step_and_convergence,
               test_square_degenerates_to_muon, test_assign_kinds):
        print(fn.__name__)
        fn()
    print('ALL SPARROW UNIT TESTS PASS')
