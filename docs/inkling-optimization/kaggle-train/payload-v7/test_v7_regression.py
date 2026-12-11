"""v6/v7 bitwise regression gold standard (brief requirement 验证要求 #3).

Same tiny fixture, same seed: v7 running with
  --write-keys frozen --no-key-rmsnorm   (all other v7 features inert at defaults)
must produce a loss sequence BITWISE identical to the v6 payload, and final
bank parameters bitwise identical. This is the regression lock proving that
v7 is a strict superset: no silent behavioral drift in the shared machinery.

Both module files are loaded under distinct names to avoid the module-name
collision (both files are train_loomsidecar_cloud.py).

Run: python test_v7_regression.py
"""
import importlib.util
import sys

import torch
import torch.nn as nn

failures = []


def check(name, cond, detail=''):
    print(f'[{"PASS" if cond else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    if not cond:
        failures.append(name)


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


V6 = load_mod('/Users/sonder/dageno-modelbench/kaggle-loomsidecar/payload/train_loomsidecar_cloud.py',
              'loom_train_v6')
V7 = load_mod('/Users/sonder/dageno-modelbench/kaggle-loomsidecar-v7/payload/train_loomsidecar_cloud.py',
              'loom_train_v7')

D = 64
NH, HD = 4, 16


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
        ao = self.mix(hidden_states)
        return self.o_proj(ao, hidden_states)


class ToyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = ToyAttn()

    def forward(self, hidden_states, **kw):
        return hidden_states + self.self_attn(hidden_states)


class ToyText(nn.Module):
    def __init__(self, n_layers):
        super().__init__()
        self.layers = nn.ModuleList([ToyLayer() for _ in range(n_layers)])


def run_stack(text, x, P):
    h = x
    order = (list(range(P.LOOP_START))
             + list(range(P.LOOP_START, P.LOOP_END)) * P.NUM_PASSES
             + list(range(P.LOOP_END, P.N_LAYERS)))
    for li in order:
        h = text.layers[li](h)
    return h


def train_fixture(P, topn, steps=12, is_v7=False):
    """Train one tiny-fixture arm and return (losses, bank, output_final).
    Replicates the runner's training semantics in miniature: same sample
    stream, loss = output sum proxy (fixture has no CE), AdamW on bank params
    matching split_optimizers' vector routing is unnecessary — the point is
    identical UPDATE MATH, so we use plain SGD-free manual steps identical
    for both sides: torch.optim.AdamW over all bank params."""
    torch.manual_seed(0)
    text = ToyText(P.N_LAYERS)
    torch.manual_seed(1)
    xs = [torch.randn(2, 10, D) for _ in range(steps)]
    bank = P.HeadAttnBank(d_r=16, d_hid=D, n_heads=NH, head_dim=HD, key_dim=8)
    if is_v7:
        # the regression configuration: v6-compatible frozen write end, no key
        # RMSNorm; all other v7 features inert at CLI defaults
        patch = P.LoomHeadAttnPatch(text, bank, topn=topn,
                                    write_keys='frozen', key_rmsnorm=False,
                                    use_pass_emb=True, commit_beta=0.0)
    else:
        patch = P.LoomHeadAttnPatch(text, bank, topn=topn)
    for p in text.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(list(bank.parameters()), lr=1e-3, weight_decay=0.0)
    losses = []
    for step in range(steps):
        if is_v7 and hasattr(patch, 'set_step'):
            patch.set_step(step)
        x = xs[step]
        patch.reset()
        out = run_stack(text, x, P)
        loss = out.pow(2).mean()
        losses.append(float(loss.detach()))
        loss.backward()
        opt.step()
        opt.zero_grad()
    out_final = run_stack(text, xs[0], P).detach().clone()
    patch.close()
    return losses, bank, out_final


def main():
    for topn, label in ((0, 'dense'), (4, 'topn')):
        l6, b6, o6 = train_fixture(V6, topn, is_v7=False)
        l7, b7, o7 = train_fixture(V7, topn, is_v7=True)
        check(f'[{label}] loss sequence bitwise identical ({len(l6)} steps)',
              l6 == l7,
              'first divergence at step ' +
              (str(next((i for i, (a, b) in enumerate(zip(l6, l7)) if a != b), -1))
               if l6 != l7 else 'none'))
        same_params = True
        worst = 0.0
        for (n6, p6), (n7, p7) in zip(b6.named_parameters(), b7.named_parameters()):
            if n6 in ('rport_w1', 'read_q', 'write_k', 'gate_inject'):
                if not torch.equal(p6, p7):
                    same_params = False
                    worst = max(worst, (p6 - p7).abs().max().item())
        check(f'[{label}] final shared bank params bitwise identical', same_params,
              f'worst diff {worst:.3e}')
        check(f'[{label}] final forward output bitwise identical',
              torch.equal(o6, o7),
              f'maxdiff={(o6 - o7).abs().max().item():.3e}')

    # init-parity proof: v7 shared tensors must be drawn from the same
    # generator sequence as v6 (ordering lock)
    ba6 = V6.HeadAttnBank(d_r=16, d_hid=D, n_heads=NH, head_dim=HD, key_dim=8)
    ba7 = V7.HeadAttnBank(d_r=16, d_hid=D, n_heads=NH, head_dim=HD, key_dim=8)
    for nm in ('rport_w1', 'read_q', 'write_k'):
        same = torch.equal(dict(ba6.named_parameters())[nm].detach(),
                           dict(ba7.named_parameters())[nm].detach())
        check(f'init parity: {nm} bitwise identical across v6/v7 banks', same)
    check('init parity: Wk_shadow == write_k at construction',
          torch.equal(ba7.Wk_shadow, dict(ba7.named_parameters())['write_k'].detach()))

    print()
    if failures:
        print('FAILURES:', failures)
        sys.exit(1)
    print('BITWISE REGRESSION GOLD STANDARD: ALL PASS')


if __name__ == '__main__':
    main()
