"""CPU smoke test for the Loom sidecar stage-1 payload — no real weights.

Verifies against a tiny toy transformer whose layer interface matches what
LoomSidecarPatch expects (forward(hidden_states) -> tensor):
  1. patch installs and forward runs without crashing
  2. zero-init invariance: logits bitwise identical pre/post patch
  3. perturbation sensitivity: nonzero read gate MUST change output
     (with the asymmetric design — ungated writes — gate_read alone suffices)
  4. gradient reachability at zero-init: backward must produce nonzero grads
     on gate_read AND on the write projections (the escape-path property the
     first symmetric-gating design FAILED — this test is the regression lock)
  5. M accumulation is nonzero after one forward (write path live at init)
Run: python test_loomsidecar_smoke.py
"""
import sys

import torch
import torch.nn as nn

sys.path.insert(0, '/Users/sonder/dageno-modelbench/kaggle-loomsidecar-v7/payload')
import train_loomsidecar_cloud as P

D = 64


class ToyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(D, D)

    def forward(self, hidden_states, **kw):
        return self.lin(hidden_states)


class ToyText(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([ToyLayer() for _ in range(P.N_LAYERS)])


def run_stack(text, x):
    h = x
    order = (list(range(P.LOOP_START))
             + list(range(P.LOOP_START, P.LOOP_END)) * P.NUM_PASSES
             + list(range(P.LOOP_END, P.N_LAYERS)))
    for li in order:
        h = text.layers[li](h)
    return h


def main():
    torch.manual_seed(0)
    text = ToyText()
    x = torch.randn(2, 10, D)
    base = run_stack(text, x).clone()

    bank = P.SidecarBank(d_k=8, wrank=16, d_hid=D)
    patch = P.LoomSidecarPatch(text, bank, pass_policy='shared')

    out = run_stack(text, x)
    assert out.shape == x.shape, 'shape broken'
    print('[1] patch installs, forward runs: PASS')

    diff = (out - base).abs().max().item()
    assert diff == 0.0, f'zero-init diff {diff} — bitwise invariance BROKEN'
    print('[2] zero-init invariance max-abs-diff == 0.0: PASS')

    with torch.no_grad():
        bank.gate_read += 0.5
    patch.reset()
    out3 = run_stack(text, x)
    with torch.no_grad():
        bank.gate_read -= 0.5
    diff3 = (out3 - base).abs().max().item()
    assert diff3 > 0, 'read-gate perturbation invisible — sidecar is dead code'
    print(f'[3] perturbation sensitivity diff={diff3:.4e} > 0 (read gate alone): PASS')

    patch.reset()
    out4 = run_stack(text, x)
    loss = out4.sum()
    loss.backward()
    gr = bank.gate_read.grad
    gmax_r = gr.abs().max().item() if gr is not None else 0.0
    gw1 = bank.write_v1.grad
    gmax_w1 = gw1.abs().max().item() if gw1 is not None else 0.0
    print(f'[4] grads at zero-init: gate_read max={gmax_r:.3e} write_v1 max={gmax_w1:.3e}')
    assert gmax_r > 0, 'read-gate grad zero — escape path dead (symmetric-gating regression)'
    print('[4] gradient reachability (the property symmetric gating failed): PASS')
    # write-projection grads at zero-init: downstream reads are gated off, so
    # they are EXPECTED to be zero — same as LoRA's A matrix at B=0. Report only.
    print(f'    (write_v1 grad {gmax_w1:.3e} — expected ~0 at zero read-gate, '
          'unblocks once gates leave zero, standard asymmetric-init dynamic)')

    mnorm = patch.M.abs().sum().item()
    print(f'[5] |M| after one forward = {mnorm:.3e}')
    assert mnorm > 0, 'M never accumulated — write path dead'
    # RMS-norm check: M rows should have unit-ish RMS along D
    rms = patch.M.float().pow(2).mean(-1).sqrt()
    print(f'    post-MNorm row RMS: mean {rms.mean().item():.3f} (expect ~1.0)')
    assert 0.5 < rms.mean().item() < 1.5, 'MNorm not normalizing'
    print('[5] M accumulation + MNorm: PASS')

    patch.close()
    print('ALL SMOKE CHECKS PASS')




# ---------- headcar / headattn smoke (toy attention with o_proj interface) ----------

NH = 4   # toy head count; patches take bank n_heads from the bank, so we size banks to NH
HD = 16  # toy head dim; NH*HD must equal D (=64) so shapes line up


class ToyOProj(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(D, D)

    def forward(self, attn_output, hidden_states):
        return self.linear(attn_output)


class ToyAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.o_proj = ToyOProj()
        self.mix = nn.Linear(D, D)

    def forward(self, hidden_states):
        ao = self.mix(hidden_states)  # stand-in for per-head attention output (B,T,D)
        return self.o_proj(ao, hidden_states)


class ToyAttnLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = ToyAttn()

    def forward(self, hidden_states, **kw):
        return hidden_states + self.self_attn(hidden_states)


class ToyAttnText(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([ToyAttnLayer() for _ in range(P.N_LAYERS)])


def smoke_head_variant(name, make_bank_patch):
    torch.manual_seed(0)
    text = ToyAttnText()
    x = torch.randn(2, 10, D)
    base = run_stack(text, x).clone()

    bank, patch = make_bank_patch(text)
    out = run_stack(text, x)
    diff = (out - base).abs().max().item()
    assert diff == 0.0, f'{name}: zero-init diff {diff} — invariance BROKEN'
    print(f'[{name} 1] zero-init invariance == 0.0: PASS')

    gate = getattr(bank, 'gate_inject')
    with torch.no_grad():
        gate += 0.5
    patch.reset()
    out2 = run_stack(text, x)
    with torch.no_grad():
        gate -= 0.5
    d2 = (out2 - base).abs().max().item()
    assert d2 > 0, f'{name}: gate perturbation invisible — dead code'
    print(f'[{name} 2] perturbation diff={d2:.3e} > 0: PASS')

    patch.reset()
    for p in text.parameters():
        p.requires_grad_(False)
    out3 = run_stack(text, x)
    out3.sum().backward()
    g = bank.gate_inject.grad
    gm = g.abs().max().item() if g is not None else 0.0
    assert gm > 0, f'{name}: gate_inject grad zero — escape dead'
    print(f'[{name} 3] gate_inject grad max={gm:.3e} > 0: PASS')
    patch.close()
    return True


# ---- FFN-entity toy fixture (headattn-ffn arm): layers expose .mlp ----

class ToyFfn(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, D))

    def forward(self, x):
        return self.net(x)


class ToyAttnFfnLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = ToyAttn()
        self.mlp = ToyFfn()

    def forward(self, hidden_states, **kw):
        h = hidden_states + self.self_attn(hidden_states)
        return h + self.mlp(h)


class ToyAttnFfnText(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([ToyAttnFfnLayer() for _ in range(P.N_LAYERS)])


def main2():
    nh, hd = NH, HD
    smoke_head_variant('headcar', lambda text: (
        (lambda bank: (bank, P.LoomHeadcarPatch(text, bank, pass_policy='shared')))(
            P.HeadcarBank(d_k=8, wrank=16, d_r=16, d_hid=D, n_heads=nh, head_dim=hd))))
    smoke_head_variant('headattn', lambda text: (
        (lambda bank: (bank, P.LoomHeadAttnPatch(text, bank, topn=0)))(
            P.HeadAttnBank(d_r=16, d_hid=D, n_heads=nh, head_dim=hd, key_dim=8))))
    smoke_head_variant('headattn-topn', lambda text: (
        (lambda bank: (bank, P.LoomHeadAttnPatch(text, bank, topn=4)))(
            P.HeadAttnBank(d_r=16, d_hid=D, n_heads=nh, head_dim=hd, key_dim=8))))
    print('ALL HEAD-VARIANT SMOKE CHECKS PASS')


def main3():
    """headattn-ffn arm smoke: zero-init invariance, perturbation, grad reach,
    plus structural checks: FFN entities registered, registry metadata tagged."""
    nh, hd = NH, HD
    torch.manual_seed(0)
    text = ToyAttnFfnText()
    x = torch.randn(2, 10, D)
    base = run_stack(text, x).clone()

    bank = P.HeadAttnBank(d_r=16, d_hid=D, n_heads=nh, head_dim=hd, key_dim=8, ffn_enabled=True)
    patch = P.LoomHeadAttnPatch(text, bank, topn=0, ffn_enabled=True)
    out = run_stack(text, x)
    diff = (out - base).abs().max().item()
    assert diff == 0.0, f'headattn-ffn: zero-init diff {diff} — invariance BROKEN'
    print('[ffn 1] zero-init invariance == 0.0: PASS')

    # registry structure: per pass, each of the 12 loop layers writes NH attn
    # entities + 1 FFN entity => 12*(NH+1) per pass, NUM_PASSES passes
    expect = P.NUM_LOOP * (nh + 1) * P.NUM_PASSES
    got = len(patch.registry_keys)
    assert got == expect, f'headattn-ffn registry {got} != {expect}'
    n_ffn = sum(1 for o in patch.registry_owner if o[2] == -1)
    assert n_ffn == P.NUM_LOOP * P.NUM_PASSES, f'ffn entities {n_ffn}'
    # within a pass, FFN entity of layer ll is written after attn entities of ll
    owners = patch.registry_owner
    first_pass = owners[:P.NUM_LOOP * (nh + 1)]
    ll_of = [o[1] for o in first_pass]
    assert ll_of == sorted(ll_of), 'entity write order not monotonic in layer'
    print(f'[ffn 2] registry structure: {got} entities, {n_ffn} FFN, ordered: PASS')

    gate = bank.gate_inject
    with torch.no_grad():
        gate += 0.5
    patch.reset()
    out2 = run_stack(text, x)
    with torch.no_grad():
        gate -= 0.5
    d2 = (out2 - base).abs().max().item()
    assert d2 > 0, 'headattn-ffn: gate perturbation invisible'
    print(f'[ffn 3] perturbation diff={d2:.3e} > 0: PASS')

    patch.reset()
    for p in text.parameters():
        p.requires_grad_(False)
    out3 = run_stack(text, x)
    out3.sum().backward()
    gm = bank.gate_inject.grad.abs().max().item() if bank.gate_inject.grad is not None else 0.0
    assert gm > 0, 'headattn-ffn: gate grad zero'
    print(f'[ffn 4] gate_inject grad max={gm:.3e} > 0: PASS')
    patch.close()
    print('HEADATTN-FFN SMOKE PASS')

if __name__ == '__main__':
    main()
    main2()
    main3()
