"""v7 stage-2 selftest suite S1-S9 (loom-v7-stage2-design.md section 9).

S1-S3 are the v6 inheritance (zero-init invariance, perturbation sensitivity,
gradient reachability) re-verified on the v7 implementation. S4-S9 are the
v7 additions. Everything runs on the tiny toy fixture, CPU, no real weights.

Run: python test_v7_selftest.py
"""
import sys
sys.path.insert(0, '/Users/sonder/dageno-modelbench/kaggle-loomsidecar-v7/payload')

import torch
import torch.nn as nn

import train_loomsidecar_cloud as P

D = 64
NH, HD = 4, 16
failures = []


def check(name, cond, detail=''):
    print(f'[{"PASS" if cond else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    if not cond:
        failures.append(name)


# ---------- toy fixture ----------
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


class ToyFfn(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, D))

    def forward(self, x):
        return self.net(x)


class ToyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = ToyAttn()
        self.mlp = ToyFfn()

    def forward(self, hidden_states, **kw):
        h = hidden_states + self.self_attn(hidden_states)
        return h + self.mlp(h)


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


def make_text_and_x(seed=0):
    torch.manual_seed(seed)
    text = ToyText()
    x = torch.randn(2, 10, D)
    return text, x


def make_bank(ffn=False):
    return P.HeadAttnBank(d_r=16, d_hid=D, n_heads=NH, head_dim=HD, key_dim=8,
                          ffn_enabled=ffn)


# ---------- S1-S3: v6 inheritance on the v7 implementation ----------
def s123():
    text, x = make_text_and_x()
    base = run_stack(text, x).clone()
    bank = make_bank()
    patch = P.LoomHeadAttnPatch(text, bank, topn=0)
    out = run_stack(text, x)
    d1 = (out - base).abs().max().item()
    check('S1 zero-init invariance', d1 == 0.0, f'diff={d1}')

    with torch.no_grad():
        bank.gate_inject += 0.5
    patch.reset()
    out2 = run_stack(text, x)
    with torch.no_grad():
        bank.gate_inject -= 0.5
    d2 = (out2 - base).abs().max().item()
    check('S2 perturbation sensitivity', d2 > 0, f'diff={d2:.3e}')

    patch.reset()
    for p in text.parameters():
        p.requires_grad_(False)
    run_stack(text, x).sum().backward()
    g = bank.gate_inject.grad
    gm = g.abs().max().item() if g is not None else 0.0
    check('S3 gradient reachability', gm > 0, f'gate grad max={gm:.3e}')
    patch.close()


# ---------- S4: EMA update correctness ----------
def s4():
    bank = make_bank()
    lam, freq = 0.999, 5
    init_shadow = bank.Wk_shadow.clone()
    init_wk = bank.write_k.detach().clone()

    # frozen-arm discipline probe: shadow stays at init while write_k is unchanged
    for _ in range(3 * freq):
        bank.ema_update(lam, freq)
    check('S4a frozen/unchanged-write_k shadow == init (fixed point)',
          torch.equal(bank.Wk_shadow, init_shadow) and torch.equal(bank.write_k.detach(), init_wk))

    # artificial gradient step: move write_k, then tick
    bank2 = make_bank()
    delta = torch.randn_like(bank2.write_k) * 0.01
    with torch.no_grad():
        bank2.write_k += delta
    pre = bank2.Wk_shadow.clone()
    moved = []
    for i in range(freq - 1):
        moved.append(bank2.ema_update(lam, freq))
    check('S4b shadow untouched on non-divisible steps',
          not any(moved) and torch.equal(bank2.Wk_shadow, pre))
    bank2.write_k  # current value v1
    v1 = bank2.write_k.detach().clone()
    s0 = bank2.Wk_shadow.clone()
    fired = bank2.ema_update(lam, freq)   # this is the freq-th tick
    expect = s0.mul(lam).add(v1, alpha=1.0 - lam)  # same fp32 op order as impl
    exact = torch.equal(bank2.Wk_shadow, expect)
    # reference in fp64: the deviation of the fp32 result from the exact
    # arithmetic must be at fp32 rounding scale, not a logic error
    expect64 = s0.double() * lam + v1.double() * (1.0 - lam)
    dev = (bank2.Wk_shadow.double() - expect64).abs().max().item()
    check('S4c F-th step shadow == lam*old + (1-lam)*write_k (fp32-exact)',
          fired and exact and dev < 1e-6,
          f'exact={exact} fp64-deviation={dev:.3e}')


# ---------- S5: STE gradient flow ----------
def s5():
    # unit-level verification of the exact STE formula used inside read_block
    torch.manual_seed(0)
    logits = torch.randn(2, 3, 2, 10, requires_grad=True)
    topn = 3
    topv, topi = logits.topk(topn, dim=-1)
    mask = torch.zeros_like(logits).scatter_(-1, topi, 1.0)
    dense_w = torch.softmax(logits, dim=-1)
    sparse_w = torch.softmax(logits.masked_fill(mask == 0, -1e4), dim=-1)
    w = sparse_w.detach() - dense_w.detach() + dense_w
    # forward: at selected positions w must equal sparse softmax elementwise;
    # everywhere w must equal sparse_w bitwise (the dense/dense-detach cancel)
    fwd_same = torch.equal(w, sparse_w)
    check('S5a forward values == hard sparse softmax (bitwise)', fwd_same)
    # backward: grad logits must be nonzero at UNSELECTED positions (STE core)
    w.sum().backward()
    g = logits.grad
    unsel = mask == 0
    gun = g[unsel].abs().max().item()
    check('S5b unselected positions receive nonzero gradient', gun > 0,
          f'max|grad| at unselected={gun:.3e}')

    # patch-level: topn arm, bumped gate, read_q must receive gradient
    text, x = make_text_and_x()
    bank = make_bank()
    sched = P.RouterSchedule(warmup=0)   # hard selection from step 0
    patch = P.LoomHeadAttnPatch(text, bank, topn=2, sched=sched)
    with torch.no_grad():
        bank.gate_inject += 0.3
    patch.reset()
    for p in text.parameters():
        p.requires_grad_(False)
    run_stack(text, x).sum().backward()
    gm = bank.read_q.grad.abs().max().item() if bank.read_q.grad is not None else 0.0
    check('S5c topn arm read_q gradient flows through STE', gm > 0, f'max={gm:.3e}')
    patch.close()


# ---------- S6: checkpoint recompute x EMA/buffer interaction ----------
def s6():
    text, x = make_text_and_x()
    bank = make_bank()
    patch = P.LoomHeadAttnPatch(text, bank, topn=0,
                                write_keys='ema', commit_beta=0.25)
    # (a) same input forward twice with a backward in between (forces recompute
    #     inside checkpoint) — registry contents must be bitwise identical
    patch.reset()
    run_stack(text, x)
    snap1 = [k.clone() for k in patch.registry_keys]
    out = run_stack(text, x)
    # trigger backward (recompute of checkpointed read blocks)
    shadow_pre = bank.Wk_shadow.clone()
    out.sum().backward()
    patch.reset()
    run_stack(text, x)
    snap2 = [k.clone() for k in patch.registry_keys]
    same = len(snap1) == len(snap2) and all(torch.equal(a, b) for a, b in zip(snap1, snap2))
    check('S6a registry bitwise stable across backward recompute', same)

    # (b) EMA shadow untouched by autograd
    check('S6b EMA shadow unchanged by backward', torch.equal(bank.Wk_shadow, shadow_pre))

    # (c) training forward records zero monitor counts
    n_counts = sum(patch.entropy_n) + sum(len(c) for c in patch.sel_count)
    check('S6c zero monitor counts during training forward', n_counts == 0,
          f'entropy_n sum={sum(patch.entropy_n)}')
    patch.close()


# ---------- S7: commitment loss gradient isolation ----------
def s7():
    text, x = make_text_and_x()
    bank = make_bank()
    patch = P.LoomHeadAttnPatch(text, bank, topn=0,
                                write_keys='ema', commit_beta=0.25)
    assert patch.commit_active
    with torch.no_grad():
        bank.gate_inject += 0.3   # open gates so the forward is live
    patch.reset()
    for p in text.parameters():
        p.requires_grad_(False)
    run_stack(text, x)
    commit = patch.drain_commit()
    check('S7a commitment loss accumulated', commit is not None and float(commit) > 0,
          f'commit={None if commit is None else float(commit)}')
    bank.zero_grad(set_to_none=True)
    (0.25 * commit).backward()
    gwk = bank.write_k.grad.abs().max().item() if bank.write_k.grad is not None else 0.0
    grq = bank.read_q.grad.abs().max().item() if bank.read_q.grad is not None else 0.0
    ggi = bank.gate_inject.grad.abs().max().item() if bank.gate_inject.grad is not None else 0.0
    check('S7b write_k receives commitment gradient', gwk > 0, f'max={gwk:.3e}')
    check('S7c read_q isolated from commitment (sg)', grq == 0.0, f'max={grq:.3e}')
    check('S7d gate_inject isolated from commitment', ggi == 0.0, f'max={ggi:.3e}')
    patch.close()


# ---------- S8: gate schedule invariance ----------
def s8():
    sched = P.RouterSchedule(warmup=4, gate_ramp=2, tau0=2.0, gumbel0=0.5)
    check('S8a lambda_open(0)==0, ramp complete and stable after G',
          sched.lambda_open(0) == 0.0 and sched.lambda_open(2) == 1.0
          and sched.lambda_open(50) == 1.0,
          f'l0={sched.lambda_open(0)} l2={sched.lambda_open(2)} l50={sched.lambda_open(50)}')

    text, x = make_text_and_x()
    base = run_stack(text, x).clone()
    bank = make_bank()
    patch = P.LoomHeadAttnPatch(text, bank, topn=0, sched=sched)
    # at step 0 lambda_open == 0: even a bumped gate cannot leak — total invariance
    with torch.no_grad():
        bank.gate_inject += 0.5
    patch.set_step(0)
    patch.reset()
    out0 = run_stack(text, x)
    d0 = (out0 - base).abs().max().item()
    check('S8b step-0 invariance under lambda_open=0 even with open gate', d0 == 0.0,
          f'diff={d0}')
    # past the ramp the same bumped gate MUST be visible (schedule terminates)
    patch.set_step(10)
    patch.reset()
    out10 = run_stack(text, x)
    d10 = (out10 - base).abs().max().item()
    check('S8c post-ramp injection live (schedule terminates)', d10 > 0, f'diff={d10:.3e}')

    # eval-mode noise: two identical no_grad forwards during warmup are
    # bitwise identical — Gumbel noise never leaks into no_grad/eval passes
    patch.set_step(1)   # inside warmup: sigma > 0 for training
    tau, sigma = sched.tau_sigma(1)
    check('S8d warmup training noise scheduled (sigma>0 at step 1)', sigma > 0, f'sigma={sigma}')
    patch.reset()
    with torch.no_grad():
        a = run_stack(text, x).clone()
    patch.reset()
    with torch.no_grad():
        b = run_stack(text, x).clone()
    check('S8e eval/no_grad forward deterministic (noise-free)', torch.equal(a, b))
    patch.close()


# ---------- S9: temperature restart trigger ----------
def s9():
    sched = P.RouterSchedule(warmup=0, tau0=2.0, temp_restart=True,
                             restart_thresh=0.15, restart_streak=2, max_restarts=3)
    # one low reading is not enough
    r1 = sched.maybe_restart(10, 0.10)
    check('S9a single low-entropy boundary does not trigger', r1 is None)
    r2 = sched.maybe_restart(20, 0.10)
    check('S9b two consecutive low-entropy boundaries trigger restart',
          r2 == 'restart' and sched.restart_count == 1 and sched.restart_steps == [20],
          f'ev={r2} count={sched.restart_count}')
    # tau reset at the restart step, re-anneals after
    t_now, sg_now = sched.tau_sigma(20)
    check('S9c tau reset to tau0 at restart step', t_now == 2.0, f'tau={t_now}')
    t_mid, _ = sched.tau_sigma(20 + max(1, sched.W // 2) + 5 if sched.W else 20 + 3)
    # with W=0 the re-anneal window is rw = max(1, 0) = 1 step: tau back to 1 after it
    check('S9d re-anneal window exists then tau back to 1.0',
          sched.tau_sigma(21)[0] == 1.0, f'tau@21={sched.tau_sigma(21)[0]}')
    # high entropy resets the streak
    sched.maybe_restart(30, 0.5)
    check('S9e high-entropy boundary resets streak', sched.low_entropy_streak == 0)
    r3 = sched.maybe_restart(40, 0.10)
    check('S9f streak restart requires 2 consecutive again', r3 is None)
    # drive to the cap: two more full triggers then the 4th must be collapse-fail
    for step in (50, 60, 70, 80):
        sched.maybe_restart(step, 0.10)
    check('S9g restart cap reached at 3', sched.restart_count == 3,
          f'count={sched.restart_count}')
    r4 = sched.maybe_restart(90, 0.10)
    check('S9h 4th trigger marks collapse-resistant-fail instead',
          r4 == 'collapse-fail' and sched.restart_count == 3 and sched.collapse_fail_marked,
          f'ev={r4}')
    # state round-trip (crash-resume format)
    sd = sched.state_dict()
    sched2 = P.RouterSchedule(warmup=0, tau0=2.0, temp_restart=True)
    sched2.load_state_dict(sd)
    check('S9i sched state round-trips through checkpoint dict',
          sched2.restart_count == 3 and sched2.restart_steps == sched.restart_steps
          and sched2.collapse_fail_marked)


def main():
    s123()
    s4()
    s5()
    s6()
    s7()
    s8()
    s9()
    print()
    if failures:
        print('FAILURES:', failures)
        sys.exit(1)
    print('ALL S1-S9 SELFTESTS PASS')


if __name__ == '__main__':
    main()
