"""Loom-style matrix-memory sidecar adaptation on cloud GPU (stage-1 verdict experiment).

Origin: user directive to test arXiv 2611.30634 (Loom Attention) as a small-scale
post-hoc adaptation. research/loom-attention-audit.md verdict: faithful LoomMHA
cannot be grafted (needs per-head ports, FFN_M write channel, V-from-M attention
semantics — none exist in Inkling's attention); the ONLY defensible small-scale
path is a zero-init matrix-memory SIDECAR with the original attention kept as the
residual backbone, trained briefly, and judged against a parameter-matched LoRA
control. This file implements exactly that experiment. It is NOT a faithful
LoomFormer — simplifications vs the paper (documented in the audit, sections 3-4):

  * no per-head port decomposition: one read port per layer per token
  * no MShift cross-token mixing (temporal mixing stays the attention's job)
  * no FFN_M funnel: writes are low-rank projections of the layer output
  * M is a depth-accumulating second residual stream at layer boundaries,
    not a replacement of attention internals

Mechanism (per loop-core layer ll in [6,17], token t, hidden x):

    u_t   = x_t W_r                       # read port, R^{d_k}     (random init)
    x_t  += g_r * (u_t @ M_t)             # gated read into residual stream
    ... original layer forward ...
    k_t   = h_t W_k                       # write key, R^{d_k}     (random init)
    o_t   = (h_t W_{v1}) W_{v2}           # low-rank write value, rank wrank
    M_t   = MNorm(M_t + k_t outer o_t)    # UNGATED write, RMS-normed, depth-accumulating

CRITICAL zero-init asymmetry (caught by the CPU smoke test, 2026-12-05):
gating BOTH ends is a dead adapter — write-gate zero means M stays identically
zero, reads emit zero regardless of their gate, and NO gradient reaches any
parameter (rd = u @ 0 = 0 kills d loss/d gate_read; gate_read = 0 kills the
write path's downstream). The escape requires LoRA-style asymmetry: the write
path is ALWAYS ACTIVE (its projections are random-init and nonzero, exactly
like LoRA's A matrix) and only the READ gate is zero-initialized. Then at init
reads contribute exactly 0.0 (bitwise invariance holds) while M already fills
with content, so d loss/d gate_read = rd != 0 for every layer after the first
write — the adapter can escape zero. MNorm (RMS over the D axis, per the
paper's MNorm) keeps the depth-accumulating outer products bounded.

Looped-pass semantics (--m-pass-policy): physical layers 6..17 fire NUM_PASSES
times per forward. `shared` = M persists across passes (one memory for the whole
forward); `reset` = M zeroed whenever layer 6 fires at pass index 0. The paper
has zero coverage of weight-shared depth recurrence; this is arm-D territory.

Arms (--arm):
  base            no patch (loss anchor)
  lora            parameter-matched LoRA on attention q/k/v projections (KEY CONTROL)
  sidecar         the matrix-memory sidecar
  sidecar-static  read port frozen at init (separates dynamic-routing gain)

Verdict protocol (pre-registered in loom-attention-audit.md section 4):
  sidecar >> lora at same params/tokens  => mechanism transfers, scale up
  sidecar ~= lora                        => gain is parameter-count, DROP the line
  selftest diff != 0                     => integration defect, fix before any training

--selftest mode: load checkpoint, run forward before/after patching on identical
input, require max-abs-diff of logits == 0.0 exactly, plus a perturbed-gate
forward must differ (proves the patch is wired into the graph), plus gradients
must reach sidecar parameters. This is the admission gate for all real runs.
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


def log(*a):
    print(*a, flush=True)


class SidecarBank(nn.Module):
    """All sidecar parameters for the 12 loop layers, in one module so the
    optimizer and checkpointing stay trivial."""

    def __init__(self, d_k=16, wrank=64, d_hid=D_HID, n_loop=NUM_LOOP):
        super().__init__()
        self.d_k, self.wrank = d_k, wrank
        self.d_hid, self.n_loop = d_hid, n_loop
        g = torch.Generator().manual_seed(1234)
        scale = 0.02
        self.read_port = nn.Parameter(torch.randn(n_loop, d_hid, d_k, generator=g) * scale)
        self.write_key = nn.Parameter(torch.randn(n_loop, d_hid, d_k, generator=g) * scale)
        self.write_v1 = nn.Parameter(torch.randn(n_loop, d_hid, wrank, generator=g) * scale)
        self.write_v2 = nn.Parameter(torch.randn(n_loop, wrank, d_hid, generator=g) * scale)
        self.gate_read = nn.Parameter(torch.zeros(n_loop, d_hid))

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


class LoomSidecarPatch:
    """Wrap each loop layer's forward: read-inject before, write-accumulate after.

    M layout: [B, T, d_k, D] per training step, re-zeroed via reset(). Pass
    detection: firing count of physical layer LOOP_START modulo NUM_PASSES.
    """

    def __init__(self, text_model, bank, pass_policy='shared', loop_start=LOOP_START):
        self.bank = bank
        self.pass_policy = pass_policy
        self.pass_counter = {'k': 0}
        self.M = None
        self.wrapped = []
        self.n_loop = bank.n_loop
        self.loop_start = loop_start
        layers = text_model.layers
        for ll in range(self.n_loop):
            layer = layers[loop_start + ll]
            orig = layer.forward

            def make(orig=orig, ll=ll, patch=self):
                def fwd(*args, **kwargs):
                    hidden = args[0] if args else kwargs.get('hidden_states')
                    active = hidden is not None and torch.is_tensor(hidden) and hidden.dim() == 3
                    if active:
                        patch._ensure_M(hidden)
                        if ll == 0:
                            k = patch.pass_counter['k']
                            patch.pass_counter['k'] = (k + 1) % NUM_PASSES
                            if patch.pass_policy == 'reset' and k == 0:
                                patch.M = torch.zeros_like(patch.M)
                        x = hidden.float()
                        u = torch.einsum('btd,dk->btk', x, patch.bank.read_port[ll].float())
                        rd = torch.einsum('btk,btkd->btd', u, patch.M.float())
                        x = x + patch.bank.gate_read[ll].float() * rd
                        hidden = x.to(hidden.dtype)
                        if args:
                            args = (hidden,) + tuple(args[1:])
                        else:
                            kwargs['hidden_states'] = hidden
                    out = orig(*args, **kwargs)
                    if active:
                        hs = out[0] if isinstance(out, tuple) else out
                        if torch.is_tensor(hs) and hs.dim() == 3:
                            h = hs.float()
                            kk = torch.einsum('btd,dk->btk', h, patch.bank.write_key[ll].float())
                            v = torch.einsum('btd,dr->btr', h, patch.bank.write_v1[ll].float())
                            v = torch.einsum('btr,rd->btd', v, patch.bank.write_v2[ll].float())
                            dM = torch.einsum('btk,btd->btkd', kk, v)
                            # MNorm: RMS over the D axis keeps depth-accumulating
                            # outer products bounded (paper's MNorm, section 2);
                            # writes are deliberately UNGATED — see module docstring.
                            Mnew = patch.M.float() + dM
                            rms = Mnew.pow(2).mean(-1, keepdim=True).add(1e-8).sqrt()
                            patch.M = Mnew / rms
                    return out
                return fwd

            layer.forward = make()
            self.wrapped.append((layer, orig))

    def _ensure_M(self, hidden):
        B, T, _ = hidden.shape
        if self.M is None or self.M.shape[0] != B or self.M.shape[1] != T:
            self.M = torch.zeros(B, T, self.bank.d_k, self.bank.d_hid,
                                 device=hidden.device, dtype=torch.float32)

    def reset(self):
        self.pass_counter['k'] = 0
        if self.M is not None:
            self.M = torch.zeros_like(self.M)

    def close(self):
        for layer, orig in self.wrapped:
            layer.forward = orig


def _find_attn_projections(layer):
    """Best-effort discovery of q/k/v projections on an Inkling loop layer."""
    found = {}
    containers = [layer]
    for attr in ('self_attn', 'attn', 'attention'):
        sub = getattr(layer, attr, None)
        if sub is not None:
            containers.insert(0, sub)
    for cont in containers:
        for kind in ('q_proj', 'k_proj', 'v_proj', 'query', 'key', 'value'):
            lin = getattr(cont, kind, None)
            if isinstance(lin, nn.Linear):
                short = 'q' if kind.startswith('q') else ('k' if kind.startswith('k') else 'v')
                found.setdefault(short, lin)
        if len(found) == 3:
            break
    return list(found.items())


def selftest(model, first_dev, make_patch):
    """Admission gate: zero-init invariance, perturbation sensitivity, grad reachability."""
    torch.manual_seed(0)
    ids = torch.randint(1000, 50000, (1, 32), device=first_dev)
    with torch.no_grad():
        base = model(input_ids=ids).logits.float().clone()

    bank, patch = make_patch()
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        patched = model(input_ids=ids).logits.float().clone()
    diff = (patched - base).abs().max().item()
    log(f'[selftest] zero-init invariance max-abs-diff = {diff}')
    ok1 = (diff == 0.0)

    with torch.no_grad():
        bank.gate_read += 0.5
        bumped = model(input_ids=ids).logits.float().clone()
        bank.gate_read -= 0.5
    diff2 = (bumped - base).abs().max().item()
    log(f'[selftest] perturbed-gate diff = {diff2} (must be > 0)')
    ok2 = (diff2 > 0)

    patch.reset()
    out = model(input_ids=ids)
    loss = out.logits.float().sum()
    loss.backward()
    gmax = bank.gate_read.grad.abs().max().item() if bank.gate_read.grad is not None else 0.0
    log(f'[selftest] gate grad max = {gmax} (must be > 0)')
    ok3 = (gmax > 0)
    patch.close()
    model.zero_grad(set_to_none=True)

    verdict = 'PASS' if (ok1 and ok2 and ok3) else 'FAIL'
    log(f'[selftest] invariance={ok1} sensitivity={ok2} grad={ok3} -> {verdict}')
    return verdict == 'PASS'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--data', default=None)
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--seq-len', type=int, default=512)
    ap.add_argument('--batchsize', type=int, default=4)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--eval-every', type=int, default=50)
    ap.add_argument('--out', default='/kaggle/working/loomsidecar_adapter.pt')
    ap.add_argument('--quant4', action='store_true')
    ap.add_argument('--arm', choices=['base', 'lora', 'sidecar', 'sidecar-static'],
                    default='sidecar')
    ap.add_argument('--d-k', type=int, default=16,
                    help='matrix memory row count (paper: d_k=16 already effective)')
    ap.add_argument('--wrank', type=int, default=64, help='write-value low rank')
    ap.add_argument('--m-pass-policy', choices=['shared', 'reset'], default='shared',
                    help='M across loop passes: shared = one memory per forward, '
                         'reset = zeroed at each pass start (arm-D probe; paper silent)')
    ap.add_argument('--selftest', action='store_true',
                    help='run the admission gate only, then exit')
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM
    cc = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    compute_dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
    log(f'cuda cc{cc[0]}.{cc[1]} -> {compute_dtype}')
    from transformers import AutoModelForImageTextToText  # noqa

    def _load(quant):
        kw = dict(device_map='auto')
        if quant:
            from transformers import BitsAndBytesConfig
            kw['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True)
        else:
            kw['torch_dtype'] = compute_dtype
        try:
            return AutoModelForImageTextToText.from_pretrained(args.checkpoint, **kw)
        except ValueError as e:
            if 'same quantization config class' in str(e) or 'NVFP4' in str(e):
                kw2 = dict(device_map='auto', torch_dtype=compute_dtype)
                try:
                    return AutoModelForImageTextToText.from_pretrained(args.checkpoint, **kw2)
                except Exception:
                    return AutoModelForCausalLM.from_pretrained(args.checkpoint, **kw2)
            return AutoModelForCausalLM.from_pretrained(args.checkpoint, **kw)
        except Exception:
            return AutoModelForCausalLM.from_pretrained(args.checkpoint, **kw)

    t0 = time.time()
    if args.quant4:
        try:
            model = _load(quant=True)
            log('backbone NF4 across GPUs')
        except Exception as e:
            log(f'NF4 failed ({e}); {compute_dtype} single GPU')
            model = _load(quant=False)
    else:
        model = _load(quant=False)
    for p in model.parameters():
        p.requires_grad_(False)
    log(f'backbone loaded in {time.time()-t0:.0f}s arm={args.arm} policy={args.m_pass_policy}')

    inner = model.model if hasattr(model, 'model') else model
    text_model = getattr(inner, 'language_model', None) or getattr(inner, 'llm', None) or inner
    layers = text_model.layers
    assert len(layers) == N_LAYERS, f'expected {N_LAYERS} layers, got {len(layers)}'
    cfg = text_model.config
    assert cfg.loop_layer_index_start == LOOP_START and cfg.loop_layer_index_end == LOOP_END
    assert cfg.loop_num_passes == NUM_PASSES

    first_dev = next(model.parameters()).device

    def make_patch():
        bank = SidecarBank(d_k=args.d_k, wrank=args.wrank).to(first_dev).float()
        patch = LoomSidecarPatch(text_model, bank, pass_policy=args.m_pass_policy)
        return bank, patch

    if args.selftest:
        ok = selftest(model, first_dev, make_patch)
        sys.exit(0 if ok else 1)

    trainable = []
    patch = None
    bank = None
    if args.arm in ('sidecar', 'sidecar-static'):
        bank, patch = make_patch()
        trainable = list(bank.parameters())
        if args.arm == 'sidecar-static':
            bank.read_port.requires_grad_(False)
        log(f'sidecar params: {bank.num_params()/1e6:.2f}M (d_k={args.d_k} wrank={args.wrank})')
    elif args.arm == 'lora':
        n_sc = SidecarBank(d_k=args.d_k, wrank=args.wrank).num_params()
        rank = max(4, int(n_sc / (NUM_LOOP * 3 * 2 * D_HID)))
        log(f'lora control rank={rank} (param-matched to sidecar)')
        loras = []
        for ll in range(NUM_LOOP):
            layer = layers[LOOP_START + ll]
            for kind, lin in _find_attn_projections(layer):
                din, dout = lin.in_features, lin.out_features
                A = nn.Parameter(torch.randn(din, rank, device=first_dev) * 0.02)
                B = nn.Parameter(torch.zeros(rank, dout, device=first_dev))
                loras += [A, B]
                orig_forward = lin.forward

                def make_lora(orig_forward=orig_forward, A=A, B=B):
                    def fwd(x):
                        return orig_forward(x) + (x.float() @ A @ B).to(x.dtype)
                    return fwd
                lin.forward = make_lora()
        if not loras:
            log('FATAL: no attention q/k/v projections discovered — LoRA control cannot be built')
            sys.exit(2)
        trainable = loras
        log(f'lora params: {sum(p.numel() for p in loras)/1e6:.2f}M on {len(loras)//2} projections')
    else:
        log('arm=base: no patch, loss anchor only')

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0) if trainable else None

    texts = []
    with open(args.data) as f:
        for line in f:
            try:
                texts.append(json.loads(line)['text'])
            except Exception:
                texts.append(line.strip())
    log(f'{len(texts)} texts')

    from transformers import AutoTokenizer, DynamicCache
    inkt = AutoTokenizer.from_pretrained(args.checkpoint)
    samples = []
    for t in texts:
        ids = inkt(t, add_special_tokens=False)['input_ids'][:args.seq_len + 1]
        if len(ids) > 33:
            samples.append(ids)
        if len(samples) >= args.batchsize * 200:
            break
    log(f'{len(samples)} samples')

    rng = np.random.default_rng(0)
    tlosses = []
    log('training...')
    for step in range(args.steps):
        bi = rng.integers(0, len(samples), args.batchsize)
        maxlen = max(len(samples[i]) for i in bi)
        ids = torch.full((args.batchsize, maxlen),
                         int(inkt.eos_token_id or 0), dtype=torch.long)
        for j, i in enumerate(bi):
            ids[j, :len(samples[i])] = torch.tensor(samples[i])
        ids = ids.to(first_dev)
        inp, gold = ids[:, :-1], ids[:, 1:]

        if patch is not None:
            patch.reset()
        cache = DynamicCache(config=model.config)
        out = model(input_ids=inp, past_key_values=cache, use_cache=True)
        logits = out.logits.float()
        loss = F.cross_entropy(
            logits.view(-1, logits.shape[-1]), gold.reshape(-1),
            ignore_index=int(inkt.eos_token_id or 0))
        if opt is not None:
            loss.backward()
            opt.step(); opt.zero_grad()
        tlosses.append(loss.item())
        if step % args.eval_every == 0:
            recent = tlosses[-args.eval_every:]
            extra = ''
            if bank is not None:
                extra = f' |g_r|max {bank.gate_read.abs().max().item():.4f}'
            log(f'step {step}: loss {np.mean(recent):.4f}{extra}')

    if patch is not None:
        patch.close()
    if bank is not None:
        torch.save({'sidecar': bank.state_dict(),
                    'config': {'loop_start': LOOP_START, 'loop_end': LOOP_END,
                               'num_passes': NUM_PASSES, 'd_k': args.d_k,
                               'wrank': args.wrank, 'pass_policy': args.m_pass_policy,
                               'arm': args.arm}},
                   args.out)
        log(f'saved {args.out}; wall {(time.time()-t0)/60:.0f} min')
    else:
        log(f'arm={args.arm} done; wall {(time.time()-t0)/60:.0f} min')


if __name__ == '__main__':
    main()
