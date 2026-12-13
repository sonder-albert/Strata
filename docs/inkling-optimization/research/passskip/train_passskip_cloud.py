"""Pass-count-conditioned controller-bias adaptation for prefill pass-skip.

Sibling of train_ctrlgate_cloud.py (SKILL.md L2453 design contract: "fewer
prefill passes = controller/message state shaped as if only the used passes
ran -> train pass-count-conditioned controller bias").

Deployment target (engine already ships the measurement channel):
  INK_PREFILL_PASSES=N (ink_metal_runner.h:3384) — pure-prefill steps run N
  of 3 loop passes; decode steps keep the full 3. Skipped prefill passes leave
  prompt-range K/V and conv state at the skipped per-pass storage slots ZERO
  (engine buffers are zero-initialized at allocation), so decode-time pass-2/3
  attention over the prompt reads exp(bias-pos)*0 contributions: softmax
  denominator inflation without numerator contribution, plus zero conv taps.
  The model was never trained for that surface — quality collapses untreated
  (the experimental channel exists exactly to measure this).

What this trains: per-(pass-count-conditioned) additive biases on the SAME
gate surfaces as ctrlgate — the checkpoint's own message-gate logits:

    forget = tanh(forget_gate_proj(gh) + bias[n_cond][pass_slot][0])
    msg    = tanh(message_gate_proj(gh) + bias[n_cond][pass_slot][1])

    n_cond in {0: prefill ran 1 pass, 1: prefill ran 2 passes, 2: full 3}
    pass_slot in {0: pass-1 messages, 1: pass-2 messages} (unchanged ctrlgate
    indexing; pass 0 has no messages).

The bias table is therefore conditioned on the *prompt's* pass count — a
server-wide static at inference, folded into the same broadcast adds the
ctrlgate fold already implements; zero new inference ops, kernel unchanged
(bias vector is looked up by (n_cond, pass_slot) at FOLD time, not runtime).

Training protocol (two-segment teacher forcing, deployment-faithful):
  Segment P (no grad): prompt forward with config.loop_num_passes monkey-
    patched to N. Exactly the inference prefill: fewer passes executed,
    per-pass cache slots of the skipped passes never written.
  Surgery: zero K/V + zero conv state inserted into the unwritten loop-layer
    cache slots (pass-1 ids 24..35 and/or pass-2 ids 36..47) shaped like the
    populated pass-0 slots — emulating the engine's zero-filled prompt range
    at the skipped per-pass storage. Zeros are detached constants: the channel
    being adapted is a fixed input condition, not a gradient path.
  Segment D (grad): answer forward teacher-forced, FULL 3 passes (deployment
    decode), bias conditioned on n_cond = N-1 everywhere it fires. CE over
    answer positions only — the deployment objective is decode quality; the
    prompt positions are scaffolding.
  The prefill-time firings of the bias (N=2: pass-1 gates) run inside the
  no-grad segment — no gradient starvation: pass_slot 0 is shared with the
  decode forward's pass-1 firings, which carry the gradient. Same sharing
  argument as ctrlgate's counter mechanism.

Loss-mask note: positions are un-padded right-aligned batches; padding rows
use eos and CE ignores eos (same as ctrlgate).

Combination contract with ctrlgate v1/v2 (see prefill-passskip-design.md):
  --init-bias-from loads the ctrlgate artifact into ALL n_cond slots as the
  starting point; training then moves the shallow-prefill slots off the v1
  point. v1 deployed at N=3 is exactly n_cond=2, which converges back toward
  the init — one artifact replaces ctrlgate across all server configs instead
  of stacking two additive biases (pre-tanh logit adds are not independent;
  joint training owns the interference).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D_HID = 2304
LOOP_START = 6
LOOP_END = 18          # exclusive; 12 loop layers
NUM_PASSES = 3
N_LAYERS = 24
NUM_LOOP = LOOP_END - LOOP_START
N_MSG_PASSES = NUM_PASSES - 1     # pass slots: 0 = pass-1 msgs, 1 = pass-2 msgs
N_CONDS = NUM_PASSES              # n_cond = prefill_passes - 1 in {0,1,2}
GATE_KINDS = ('q', 'k', 'v', 'mlp')


def log(*a):
    print(*a, flush=True)


def pass_cache_ids(n_passes):
    """cache layer indices of loop layers per executed pass.
    pass p in {1,2} reads/writes N_LAYERS + (p-1)*NUM_LOOP .. +NUM_LOOP-1
    (HF modeling: cache_offset = num_hidden_layers + (p-1)*num_loop - loop_start,
     physical layer_idx 6..17 -> ids 24..35 (pass1), 36..47 (pass2))."""
    out = {}
    for p in range(1, n_passes):
        base = N_LAYERS + (p - 1) * NUM_LOOP
        out[p] = list(range(base, base + NUM_LOOP))
    return out


class CondPassBiasBank(nn.Module):
    """bias[kind][layer][n_cond][pass_slot][gate][D]; gate: 0=forget, 1=message."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(
            len(GATE_KINDS), NUM_LOOP, N_CONDS, N_MSG_PASSES, 2, D_HID))


class CondGateBiasPatch:
    """ctrlgate's GateBiasPatch with the n_cond condition added.

    The pass-slot counter logic is IDENTICAL (per-gate counter mod
    N_MSG_PASSES, reset per training step): the slot distribution of a
    full-pass decode forward is unchanged by how many passes prefill ran,
    because messages are computed from the previous pass's states and
    reconstruct fully within one forward. The condition is set per step
    (the sampled prefill pass count of this batch) — one n_cond per step,
    matching deployment (server-wide static).
    """

    def __init__(self, text_model, bank):
        self.bank = bank
        self.n_cond = N_CONDS - 1     # default: full-pass condition
        self.wrapped = []
        layers = text_model.layers
        for ll in range(NUM_LOOP):
            layer = layers[LOOP_START + ll]
            for ki, kind in enumerate(GATE_KINDS):
                gate = getattr(layer, f'{kind}_message_gate')
                orig = gate.forward
                counter = {'k': 0}

                def make(orig=orig, counter=counter, ki=ki, ll=ll, bank=bank, patch=self):
                    def fwd(hidden_states, message):
                        hs, msg = hidden_states.float(), message.float()
                        gh = torch.cat([orig.norm(hs), orig.norm(msg)], dim=-1)
                        gh = orig.down_proj(gh.to(orig.down_proj.weight.dtype)).float()
                        k = counter['k']
                        counter['k'] = (k + 1) % N_MSG_PASSES
                        b = bank.bias[ki, ll, patch.n_cond, k]
                        forget = torch.tanh(orig.forget_gate_proj(gh) + b[0])
                        msg_g = torch.tanh(orig.message_gate_proj(gh) + b[1])
                        return (1 - forget) * hs + msg_g * msg
                    return fwd

                gate.forward = make()
                self.wrapped.append((gate, orig, counter))

    def set_cond(self, n_cond):
        self.n_cond = int(n_cond)

    def reset(self):
        for _, _, c in self.wrapped:
            c['k'] = 0

    def close(self):
        for gate, orig, _ in self.wrapped:
            gate.forward = orig


def zero_fill_missing_passes(cache, n_prefill):
    """Insert zero K/V + zero conv state into the loop-layer cache slots of
    passes the shallow prefill never executed — the HF-side emulation of the
    engine's zero-initialized per-pass prompt-range storage (mtl_rt.mm:311:
    every Metal buffer is memset to zero at allocation; skipped prefill passes
    never write their per-pass prompt rows, so decode reads exact zeros).

    pass-0 slots (physical ids 6..17) are always populated by any prefill and
    provide the shape templates. Zeros are detached constants: the shallow-KV
    surface is an input condition, not a gradient path — the adaptation
    surface (the gates) fires in the grad segment.

    Cache internals (transformers 5.x): layer.keys/.values grow by concat and
    are empty tensors before the first write; conv state lives in
    layer.conv_states[state_idx] (LinearAttentionCacheLayerMixin) with
    has_previous_state gating whether decode reads it. Setting the zero tensor
    AND the flags reproduces "allocated but never written" exactly.
    """
    executed = set(range(1, n_prefill))     # passes beyond pass 0 that DID run
    tmpl = cache.layers[LOOP_START]         # pass-0 physical layer 6: always populated
    filled_kv = []
    filled_conv = 0
    for p in range(1, NUM_PASSES):
        if p in executed:
            continue
        for cid in pass_cache_ids(NUM_PASSES)[p]:
            layer = cache.layers[cid]
            keys = getattr(layer, 'keys', None)
            empty = (keys is None) or (not torch.is_tensor(keys)) or keys.numel() == 0
            if empty:
                layer.keys = torch.zeros_like(tmpl.keys)
                layer.values = torch.zeros_like(tmpl.values)
                if hasattr(layer, 'is_initialized'):
                    layer.is_initialized = True
                filled_kv.append(cid)
            tconv = getattr(tmpl, 'conv_states', None)
            lconv = getattr(layer, 'conv_states', None)
            if tconv and lconv is not None:
                for sidx, st in tconv.items():
                    if torch.is_tensor(st):
                        lconv[sidx] = torch.zeros_like(st)
                        if hasattr(layer, 'is_conv_states_initialized'):
                            layer.is_conv_states_initialized[sidx] = True
                        if hasattr(layer, 'has_previous_state'):
                            layer.has_previous_state[sidx] = True
                        filled_conv += 1
    return filled_kv, filled_conv


def set_num_passes(model_cfg_owner, n):
    """Monkey-patch the loop pass count for one forward. The HF text model
    reads self.config.loop_num_passes in its forward; patch the config object
    the model actually holds. Returns a restore closure."""
    cfg = model_cfg_owner.config
    old = cfg.loop_num_passes
    cfg.loop_num_passes = n

    def restore():
        cfg.loop_num_passes = old
    return restore


try:
    from zombiedisc import ZombieDisc
except ImportError:
    class ZombieDisc:
        def __init__(self, *a, **k): pass
        def phase(self, *a, **k): pass
        def witness(self, *a, **k): pass
        def step(self, *a, **k): pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--seq-len', type=int, default=512)
    ap.add_argument('--batchsize', type=int, default=2,
                    help='rows per training step. Rows run as separate batch-1 '
                         'forwards: prompt/answer boundaries are positional surgery '
                         'targets and cannot be padded without corrupting the very '
                         'surface being trained (padding rows would sit inside the '
                         'zero-KV region unlike anything deployment produces). '
                         'Length-bucketed batching is a documented future optimization.')
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--eval-every', type=int, default=50)
    ap.add_argument('--out', default='/kaggle/working/passskip_adapter.pt')
    ap.add_argument('--quant4', action='store_true')
    ap.add_argument('--n1-prob', type=float, default=0.35,
                    help='sampling probability of 1-pass prefill per step')
    ap.add_argument('--n2-prob', type=float, default=0.35,
                    help='sampling probability of 2-pass prefill per step; '
                         'remainder trains the full-pass (n_cond=2) condition')
    ap.add_argument('--prompt-frac-lo', type=float, default=0.25,
                    help='prompt/answer split: prompt length sampled in '
                         '[frac_lo, 1-frac_lo] of the sequence')
    ap.add_argument('--min-prompt', type=int, default=48)
    ap.add_argument('--min-answer', type=int, default=32)
    ap.add_argument('--init-bias-from', default=None,
                    help='optional ctrlgate_adapter.pt: initialize EVERY n_cond '
                         'slot from the v1/v2 pass bias (combination contract: one '
                         'artifact replaces ctrlgate across server configs)')
    ap.add_argument('--surgery-witness', action='store_true',
                    help='first-step verification: assert zero-filled slots match '
                         'pass-0 shapes and prompt length, print counts. Vacuity '
                         'guard for the cache surgery — the whole adaptation channel '
                         'is void if the zeros never land.')
    args = ap.parse_args()

    zd = ZombieDisc('passskip', deadline_min=int(os.environ.get('ZOMBIEDISC_DEADLINE_MIN', '30')))
    zd.phase('boot', done=True)

    # 2026-12-07 pre-queue audit fix: this script originally carried the
    # bitsandbytes-NF4 + AutoModel direct-load path — the exact DEATH LOAD PATH
    # that killed depthkv v2 (transformers' three loading routes all fail on the
    # native nvfp4 checkpoint; the wave fp-solve pre-launch intercept documented
    # the same trap). Parfit's streaming native loader (same module family as
    # depthkv/ctrlgate/loopgate) is the only live route. --quant4 is now a
    # legacy no-op: native-quant JIT experts are always active.
    from transformers import DynamicCache
    from native_inkling_loader import load_native_model, chunked_softcap_ce  # noqa: F401

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()
    zd.phase('weights-load', done=False)
    model, missing, unexpected = load_native_model(args.checkpoint, device)
    zd.phase('weights-load', done=True)
    log(f'backbone loaded in {time.time()-t0:.0f}s (native-quant JIT experts)')

    bad_missing = [m for m in missing if 'rotary' not in m and 'inv_freq' not in m]
    zd.witness('weights_load', n_missing=len(missing), n_bad=len(bad_missing), n_unexpected=len(unexpected))
    inner = model.model if hasattr(model, 'model') else model
    text_model = getattr(inner, 'language_model', None) or getattr(inner, 'llm', None) or inner
    layers = text_model.layers
    assert len(layers) == N_LAYERS, f'expected {N_LAYERS} layers, got {len(layers)}'
    cfg = text_model.config
    assert cfg.loop_layer_index_start == LOOP_START and cfg.loop_layer_index_end == LOOP_END
    assert cfg.loop_num_passes == NUM_PASSES

    first_dev = next(model.parameters()).device
    bank = CondPassBiasBank().to(first_dev).float()
    if args.init_bias_from:
        art = torch.load(args.init_bias_from, map_location='cpu')
        src = art['pass_bias']['bias'] if 'pass_bias' in art else art['bias']
        # ctrlgate artifact: [kind, layer, pass_slot, gate, D] -> broadcast into n_cond
        assert src.shape == (len(GATE_KINDS), NUM_LOOP, N_MSG_PASSES, 2, D_HID),             f'unexpected ctrlgate bias shape {tuple(src.shape)}'
        with torch.no_grad():
            bank.bias.copy_(src.float().unsqueeze(2).expand(-1, -1, N_CONDS, -1, -1, -1))
        log(f'initialized all n_cond slots from {args.init_bias_from}')
    # Same optimizer contract as ctrlgate: all-vectors -> AdamW, weight_decay=0
    # (hillclimb iter-039 lesson; Muon has nothing to orthogonalize on 1-D vectors).
    adamw = torch.optim.AdamW(bank.parameters(), lr=args.lr, weight_decay=0.0)

    texts = []
    with open(args.data) as f:
        for line in f:
            try:
                texts.append(json.loads(line)['text'])
            except Exception:
                texts.append(line.strip())
    log(f'{len(texts)} texts')

    from transformers import AutoTokenizer
    inkt = AutoTokenizer.from_pretrained(args.checkpoint)
    samples = []
    for t in texts:
        ids = inkt(t, add_special_tokens=False)['input_ids'][:args.seq_len + 1]
        if len(ids) > args.min_prompt + args.min_answer + 1:
            samples.append(ids)
        if len(samples) >= args.batchsize * 200:
            break
    log(f'{len(samples)} samples')

    patch = CondGateBiasPatch(text_model, bank)
    rng = np.random.default_rng(0)
    tlosses = []
    n_hist = {1: 0, 2: 0, 3: 0}
    log('training...')
    for step in range(args.steps):
        bi = rng.integers(0, len(samples), args.batchsize)
        rows = []
        for i in bi:
            ids = samples[i]
            # random prompt/answer split inside [lo, 1-lo]
            lo = max(args.min_prompt, int(len(ids) * args.prompt_frac_lo))
            hi = min(len(ids) - args.min_answer, len(ids) - int(len(ids) * args.prompt_frac_lo))
            if hi <= lo:
                continue
            cut = int(rng.integers(lo, hi))
            rows.append((ids[:cut], ids[cut:]))
        if not rows:
            continue
        r = rng.random()
        n_prefill = 1 if r < args.n1_prob else (2 if r < args.n1_prob + args.n2_prob else 3)
        n_hist[n_prefill] += 1

        # per-row forward (batch=1 per row: prompt lengths differ and the cache
        # surgery is positional; ctrlgate batches full sequences, we cannot pad
        # the prompt boundary — padding would inject fake prompt positions whose
        # zero-KV surgery does not match deployment).
        step_loss = 0.0
        n_rows = 0
        for prompt_ids, answer_ids in rows:
            inp_p = torch.tensor([prompt_ids], dtype=torch.long, device=first_dev)
            inp_a = torch.tensor([answer_ids[:-1]], dtype=torch.long, device=first_dev)
            gold_a = torch.tensor([answer_ids[1:]], dtype=torch.long, device=first_dev)

            # ---- segment P: shallow prefill, no grad ----
            restore = set_num_passes(text_model, n_prefill)
            patch.set_cond(n_prefill - 1)
            patch.reset()
            cache = DynamicCache(config=model.config)
            with torch.no_grad():
                model(input_ids=inp_p, past_key_values=cache, use_cache=True)
            restore()
            filled_kv, filled_conv = zero_fill_missing_passes(cache, n_prefill)
            if args.surgery_witness and step == 0:
                layer0 = cache.layers[LOOP_START]
                expect_kv = (NUM_PASSES - n_prefill) * NUM_LOOP
                ok = len(filled_kv) == expect_kv
                zc = cache.layers[filled_kv[0]].keys if filled_kv else None
                shape_ok = zc is not None and zc.shape == layer0.keys.shape
                plen_ok = zc is not None and zc.shape[-2] == len(prompt_ids)
                log(f'SURGERYWITNESS n={n_prefill} kv_slots {len(filled_kv)}/{expect_kv} '
                    f'conv_fills {filled_conv} shape_match {shape_ok} plen_match {plen_ok} '
                    f'pass0 keys {tuple(layer0.keys.shape)}')
                assert ok and (expect_kv == 0 or (shape_ok and plen_ok)), \
                    'surgery vacuity: zero-fill did not land where deployment needs it' 

            # ---- segment D: full-pass teacher-forced answer, grad ----
            patch.reset()   # re-phase the pass-slot counters for the decode forward
            restore = set_num_passes(text_model, NUM_PASSES)
            out = model(input_ids=inp_a, past_key_values=cache, use_cache=True)
            restore()
            logits = out.logits.float()
            loss_row = F.cross_entropy(
                logits.view(-1, logits.shape[-1]), gold_a.reshape(-1),
                ignore_index=int(inkt.eos_token_id or 0))
            (loss_row / max(1, len(rows))).backward()
            # JIT experts backward weight-cache wipe (engram/ctrlgate discipline):
            # the native loader's autograd Function caches dequantized expert
            # weights per forward; without the wipe they accumulate across the
            # per-row loop and exhaust the T4 budget long before 1000 steps.
            for layer in layers:
                owner = getattr(layer.mlp.experts.forward, '__self__', None)
                if owner is not None and hasattr(owner, '_wcache'):
                    owner._wcache.clear()
            step_loss += float(loss_row.detach().item())
            n_rows += 1

        adamw.step(); adamw.zero_grad()
        tlosses.append(step_loss / max(1, n_rows))
        zd.step(step, loss=round(step_loss / max(1, n_rows), 4))
        if step % args.eval_every == 0:
            recent = tlosses[-args.eval_every:]
            bmax = bank.bias.abs().max().item()
            # per-condition bias magnitude spread: is the conditioning being used?
            with torch.no_grad():
                spread = float((bank.bias[:, :, 0] - bank.bias[:, :, 2]).abs().max().item())
            log(f'step {step}: loss {np.mean(recent):.4f} '
                f'|bias|max {bmax:.4f} n{n_prefill} |Δ(n1 vs n3)|max {spread:.4f} hist {n_hist}')

    zd.phase('training-loop', done=True)
    patch.close()
    torch.save({'cond_pass_bias': bank.state_dict(),
                'config': {'loop_start': LOOP_START, 'loop_end': LOOP_END,
                           'num_passes': NUM_PASSES, 'gate_kinds': GATE_KINDS,
                           'd_hid': D_HID, 'n_conds': N_CONDS,
                           'n_cond_meaning': 'prefill_passes - 1',
                           'init_bias_from': args.init_bias_from}},
               args.out)
    log(f'saved {args.out}; wall {(time.time()-t0)/60:.0f} min')


if __name__ == '__main__':
    main()
