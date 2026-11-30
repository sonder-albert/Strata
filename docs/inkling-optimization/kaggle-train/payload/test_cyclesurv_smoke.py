"""CPU smoke tests for train_cyclesurv_cloud.py.

Tiny random Inkling2Loop config only - no real weights, no GPU, no network.
Proves:
  1. the cycle detector masks exactly the periodic stretch on synthetic
     looped text and stays quiet on random text;
  2. the copy-survival hinge: perfect-copy student -> surv ~1, penalty
     positive, gradient flows back into the copy logit;
  3. the forward-KL term: nonzero for divergent distributions, ~0 when
     student == teacher;
  4. LoRA injection finds 5 attention linears per decoder layer of a real
     tiny Inkling2LoopForCausalLM, leaves the model output UNCHANGED at
     init (B=0), and the full training loss backprops into A and B;
  5. one Sparrow step actually moves the LoRA matrices.

Run:  python test_cyclesurv_smoke.py   (needs torch + transformers>=5.x)
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import train_cyclesurv_cloud as tc

FAILS = []


def check(name, cond, detail=''):
    tag = 'PASS' if cond else 'FAIL'
    print(f'[{tag}] {name}' + (f'  ({detail})' if detail else ''))
    if not cond:
        FAILS.append(name)


# --------------------------------------------------------------------------
# 1. detector on synthetic periodic text
# --------------------------------------------------------------------------
def test_detector_clean():
    rng = np.random.default_rng(0)
    prefix = rng.integers(1, 500, size=20).tolist()
    chunk = rng.integers(1, 500, size=24).tolist()   # divisors 8,12,24
    suffix = rng.integers(1, 500, size=15).tolist()
    seq = prefix + chunk * 4 + suffix                # 4 occurrences of the chunk
    mask, lag = tc.detect_cycles(seq)

    n = len(chunk)
    # occurrences: 1: [20,44) 2: [44,68) 3: [68,92) 4: [92,116)
    # design: detection starts at the 3rd occurrence (first repetition is
    # not yet a loop) and stops PERSIST-1 tokens before the periodic run
    # ends / sequence ends.
    occ3 = mask[len(prefix) + 2 * n + 2: len(prefix) + 3 * n - 2]
    check('detector: 3rd occurrence fully masked',
          all(occ3), f'{sum(occ3)}/{len(occ3)} positions')
    occ2 = mask[len(prefix) + n + 2: len(prefix) + 2 * n - 2]
    check('detector: 2nd occurrence NOT masked (first repeat is not a loop)',
          not any(occ2), f'{sum(occ2)} hits')
    occ4_head = mask[len(prefix) + 3 * n + 1: len(prefix) + 4 * n - tc.PERSIST]
    check('detector: 4th occurrence masked until persistence tail',
          all(occ4_head), f'{sum(occ4_head)}/{len(occ4_head)} positions')
    tail = mask[len(prefix) + 4 * n - tc.PERSIST + 1: len(prefix) + 4 * n]
    check('detector: persistence tail unmarked', not any(tail), f'{sum(tail)} hits')
    pre_hits = sum(mask[:len(prefix) - 2])
    suf_hits = sum(mask[len(seq) - len(suffix) + 2:])
    check('detector: random prefix clean', pre_hits == 0, f'{pre_hits} hits')
    check('detector: random suffix clean', suf_hits == 0, f'{suf_hits} hits')
    lags = [l for l in lag[len(prefix) + 2 * n + 2: len(prefix) + 3 * n - 2] if l]
    check('detector: lag divides true period',
          bool(lags) and all(n % l == 0 for l in lags),
          f'lags {sorted(set(lags))}, true {n}')


def test_detector_random_clean():
    rng = np.random.default_rng(7)
    seq = rng.integers(1, 2000, size=200).tolist()
    mask, lag = tc.detect_cycles(seq)
    check('detector: random text has no cycles', not any(mask),
          f'{sum(mask)} hits / 200')


def test_detector_copy_source():
    # on a perfect repetition, the copy continuation token equals the true
    # continuation wherever the periodic run continues.
    chunk = list(range(100, 116))
    seq = [1, 2, 3] + chunk * 3 + [4, 5]
    mask, lag = tc.detect_cycles(seq)
    bad = 0
    for j in range(len(seq) - 1):
        if mask[j] and lag[j]:
            c = seq[j - lag[j] + 1]
            if j + 1 < len(seq) and mask[j + 1] and c != seq[j + 1]:
                bad += 1
    check('detector: copy continuation == true continuation on perfect repeat',
          bad == 0, f'{bad} mismatches')


# --------------------------------------------------------------------------
# 2. copy-survival hinge
# --------------------------------------------------------------------------
def test_copy_surv_hinge():
    torch.manual_seed(0)
    V, B, L = 50, 2, 12
    logits = torch.randn(B, L, V, requires_grad=True)
    copy_tok = torch.randint(0, V, (B, L))
    cyc = torch.zeros(B, L, dtype=torch.bool)
    cyc[:, 4:9] = True
    with torch.no_grad():
        for b in range(B):
            for i in range(L):
                logits[b, i, copy_tok[b, i]] += 12.0
    loss, surv = tc.cycle_surv_loss(logits, copy_tok, cyc, target=0.02)
    check('hinge: perfect-copy student survival ~1', surv > 0.95, f'surv={surv:.4f}')
    check('hinge: penalty positive when surv >> target', loss.item() > 0.5,
          f'loss={loss.item():.4f}')
    loss.backward()
    g = logits.grad
    gi = g[0, 4]
    ctok = copy_tok[0, 4]
    check('hinge: gradient flows into copy logit',
          abs(gi[ctok].item()) > 1e-4, f'g_copy={gi[ctok].item():.5f}')
    noncyc_grad = g[:, :4].abs().max().item()
    check('hinge: no gradient at non-cycle positions',
          noncyc_grad == 0.0, f'max|g|={noncyc_grad:.2e}')

    logits2 = torch.randn(B, L, V)
    with torch.no_grad():
        for b in range(B):
            for i in range(L):
                logits2[b, i, copy_tok[b, i]] -= 12.0
    loss2, surv2 = tc.cycle_surv_loss(logits2, copy_tok, cyc, target=0.02)
    check('hinge: dead zone at low survival (exactly 0)',
          loss2.item() == 0.0 and surv2 < 0.02,
          f'surv={surv2:.2e} loss={loss2.item():.2e}')


# --------------------------------------------------------------------------
# 3. KL anchor
# --------------------------------------------------------------------------
def test_kl():
    torch.manual_seed(1)
    V, B, L = 40, 2, 8
    t = torch.randn(B, L, V)
    kl_same = tc.kl_per_position(t.clone(), t)
    check('kl: identical distributions -> ~0',
          kl_same.abs().max().item() < 1e-5, f'max {kl_same.abs().max():.2e}')
    s_diff = t + torch.randn(B, L, V) * 1.5
    kl_diff = tc.kl_per_position(s_diff, t)
    check('kl: divergent distributions -> positive nonzero',
          bool((kl_diff > 1e-3).all().item()), f'mean {kl_diff.mean():.3f} nats')


# --------------------------------------------------------------------------
# 4/5. end-to-end on a tiny real Inkling2LoopForCausalLM (random init, CPU)
# --------------------------------------------------------------------------
def make_tiny_model():
    from transformers.models.inkling2_loop.configuration_inkling2_loop import (
        Inkling2LoopTextConfig)
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopForCausalLM)
    n_layers = 3
    cfg = Inkling2LoopTextConfig(
        vocab_size=300,
        unpadded_vocab_size=300,
        hidden_size=32,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        sliding_window_size=32,
        d_rel=4,
        rel_extent=32,
        layer_types=['sliding_attention' if i == 0 else 'full_attention'
                     for i in range(n_layers)],
        max_position_embeddings=256,
        conv_kernel_size=2,
        moe_intermediate_size=24,
        n_routed_experts=4,
        num_experts_per_tok=2,
        pad_token_id=0,
        n_layers_per_attn_res_block=1,
        loop_layer_index_start=1,
        loop_layer_index_end=2,
        loop_num_passes=2,
        loop_gate_rank=8,
    )
    torch.manual_seed(0)
    model = Inkling2LoopForCausalLM(cfg)
    return model.float().eval()


def test_end_to_end():
    try:
        model = make_tiny_model()
    except Exception as e:
        check('tiny Inkling2Loop model constructs', False, repr(e)[:160])
        return
    check('tiny Inkling2Loop model constructs', True)

    text_model = tc.find_text_model(model)
    n_layers = len(text_model.layers)

    rng = np.random.default_rng(3)
    seq = [5, 6, 7] + list(range(20, 36)) * 3 + [8, 9, 10, 11]
    inp = torch.tensor([seq[:-1]])
    with torch.no_grad():
        ref = model(input_ids=inp, use_cache=False).logits.clone()

    injected = tc.inject_lora(text_model, n_layers=n_layers)
    check('lora: 5 modules injected per layer',
          len(injected) == 5 * n_layers, f'{len(injected)} for {n_layers} layers')

    with torch.no_grad():
        out0 = model(input_ids=inp, use_cache=False).logits
    delta = (out0 - ref).abs().max().item()
    check('lora: output unchanged at init (B=0)', delta < 1e-5,
          f'max|delta|={delta:.2e}')

    for m in injected:
        with torch.no_grad():
            m.B.normal_(0, 0.05)
    tout = tc.teacher_forward(model, inp)
    sout = tc.student_forward(model, inp)
    tdiff = (tout - ref).abs().max().item()
    sdiff = (sout - ref).abs().max().item()
    check('teacher bypass: exact base forward', tdiff < 2e-4, f'max|d|={tdiff:.2e}')
    check('lora: perturbed B changes student output', sdiff > 1e-4,
          f'max|d|={sdiff:.3f}')

    rows = [list(rng.integers(1, 250, size=80)) for _ in range(6)]
    brng = np.random.default_rng(11)
    ids, copy_tok, cyc, keep = tc.build_batch(rows, brng, batchsize=2,
                                              seq_len=72, pad_id=0,
                                              device=torch.device('cpu'))
    check('batch: some cycle positions detected', bool(cyc.any()),
          f'{int(cyc.sum())} cyc / {int(keep.sum())} keep positions')

    inp = ids[:, :-1]
    s_logits = tc.student_forward(model, inp)
    t_logits = tc.teacher_forward(model, inp)
    l_cyc, surv = tc.cycle_surv_loss(s_logits, copy_tok, cyc)
    kl = tc.kl_per_position(s_logits.float(), t_logits)
    l_keep = kl[keep].mean()
    loss = l_cyc + 5.0 * l_keep
    check('loss: finite scalar', torch.isfinite(loss).item(),
          f'loss={loss.item():.4f} surv={surv:.3f} keep_kl={l_keep.item():.4f}')

    loss.backward()
    grads = [(m.A.grad is not None and m.A.grad.abs().sum().item() > 0,
              m.B.grad is not None and m.B.grad.abs().sum().item() > 0)
             for m in injected]
    check('backward: grads reach all A matrices', all(g[0] for g in grads),
          f'{sum(g[0] for g in grads)}/{len(grads)}')
    check('backward: grads reach all B matrices', all(g[1] for g in grads),
          f'{sum(g[1] for g in grads)}/{len(grads)}')

    b_before = injected[0].B.detach().clone()
    mats = []
    for m in injected:
        mats += [m.A, m.B]
    opt = tc.Sparrow([{'params': mats, 'kind': 'spectral'}], lr=1e-2)
    opt.step()
    moved = (injected[0].B.detach() - b_before).abs().max().item()
    check('sparrow: one step moves LoRA weights', moved > 0, f'max move {moved:.2e}')

    erng = np.random.default_rng(5)
    metrics = tc.evaluate(model, rows, erng, seq_len=72, pad_id=0,
                          device=torch.device('cpu'), n_batches=1, batchsize=2)
    finite = all(np.isfinite(v) for v in metrics.values())
    check('evaluate: finite keep_kl/keep_top1/cycle_surv', finite,
          ' '.join(f'{k}={v:.3f}' for k, v in metrics.items()))


if __name__ == '__main__':
    torch.set_grad_enabled(True)
    test_detector_clean()
    test_detector_random_clean()
    test_detector_copy_source()
    test_copy_surv_hinge()
    test_kl()
    test_end_to_end()
    print()
    if FAILS:
        print(f'{len(FAILS)} FAILURES: {FAILS}')
        sys.exit(1)
    print('ALL SMOKE TESTS PASSED')
