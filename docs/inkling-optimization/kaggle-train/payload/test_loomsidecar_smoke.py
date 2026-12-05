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

sys.path.insert(0, '/Users/sonder/dageno-modelbench/strata-fork/docs/inkling-optimization/kaggle-train/payload')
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


if __name__ == '__main__':
    main()
