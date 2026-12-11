"""Cycle-survival SFT replication on cloud GPU (T4x2/L4) - raspy135/noloop recipe
re-applied to the sq10 base instead of the Unbound-based shipped weights.

Recipe (research/survey-wave33.md section 3, ADOPT-candidate):
  * rank-8 LoRA (alpha=16) on the 24 layers x 5 BF16 attention linears
    (checkpoint names wq_du/wk_dv/wv_dv/wo_ud/gate_attn == HF module paths
    self_attn.{q_proj,k_proj,v_proj}.linear, self_attn.o_proj.{linear,gate_proj});
    everything else frozen. 24*5=120 matrices, ~4.37M trainable params.
  * loss = copy-survival penalty on detected cycle positions
        + beta * KL(teacher || student) on non-cycle positions   (beta=5.0)
  * teacher = the frozen backbone itself, realised by bypassing the LoRA
    delta in a no-grad second forward (exact at step 0, no extra memory).
  * offline SFT: teacher forcing on corrupted transcripts, no RL rollout.

Exact definitions
-----------------
Cycle detector (token-id periodicity scan, see detect_cycles):
  for each period p in [P_MIN..P_MAX] (default 8..192), write
  match[t] = (t >= p and ids[t] == ids[t-p]).  Define

      depth[t] = number of consecutive matches along the arithmetic
                 progression t, t-p, t-2p, ... ending at t
                 (depth[t] = depth[t-p]+1 if match[t] else 0),
      fwd[t]   = number of consecutive integer-contiguous match positions
                 starting at t (fwd[t] = fwd[t+1]+1 if match[t] else 0).

  Position t is a CYCLE position for period p iff

      depth[t] >= OCC_MIN - 1      AND      fwd[t] >= PERSIST
                                    (OCC_MIN=3, PERSIST=8)

  depth[t] >= OCC_MIN-1 means the tokens ids[t], ids[t-p], ...,
  ids[t-(OCC_MIN-1)p] are all equal: the token at t is the OCC_MIN-th
  occurrence of the same phase of the period (counting the source
  occurrence at t-(OCC_MIN-1)p, whose own position has no match because
  nothing precedes it).  depth counts along the progression rather than
  contiguous positions precisely so that occurrence counting is correct:
  the FIRST repetition (2nd occurrence) is intentionally NOT penalised -
  a single repeat is not yet evidence of a loop - detection starts at the
  3rd occurrence.  fwd enforces that the periodicity is locally strict
  (every integer position, not just the progression phase) and persists
  at least PERSIST tokens past t, which suppresses coincidental matches
  in natural text.  Positions within PERSIST-1 of the sequence end can
  never satisfy the persistence check and stay unmarked.  A position is
  in the cycle mask if ANY period qualifies; the copy-source lag s(t) is
  the SMALLEST qualifying period.  Smallest-first matters: every multiple
  of a true period also matches, so the largest-first alternative would
  misplace the continuation source by integer multiples of the period.

Copy-survival penalty.  At prediction position i (predicting token id
gold[i] = ids[i+1]), let j = i+1 be the token position and s(j) its
period lag.  The continuation copy token is c = ids[j - s(j) + 1] (the
token that followed the same phase one period earlier).  The noloop
survival probability is

      surv(i) = softmax_student(logits)[i, c]

  and the training penalty is the one-sided hinge

      L_cycle = mean over cycle positions of relu(surv - cycle_target)
      cycle_target = 0.02

  Hinge rather than -log(surv): once survival is at/below target the
  gradient vanishes, so the attention planes are not pushed into arbitrary
  destruction on cycle rows after the objective is met.  The penalty is
  differentiable wrt the copy logit even when c == gold (the correct
  continuation of a perfect repetition IS the copy token) - the recipe
  accepts this tension: on truly repeated text there is no way to be both
  accurate and non-copying, and the KL anchor on non-cycle positions is
  what protects normal text.

KL anchor (non-cycle, non-pad positions): forward KL

      kl(i) = sum_v p_T(v) * (log p_T(v) - log p_S(v))     [nats, fp32]
      L_keep  = mean kl(i) over non-cycle valid positions
      L_total = L_cycle + beta * L_keep                    beta = 5.0

Data: sharegpt_traj.jsonl rows carry pre-tokenised prompt_ids +
completion_ids for the Inkling tokenizer.  Each training sample:
  seq = prompt_ids ++ completion_ids, truncated to seq_len+1, then ONE
  contiguous window of 16-64 tokens is repeated K in {3,4,5} extra times
  in place (cycle injection).  Rows are split train/eval by line index
  (every --eval-mod-th row held out), so eval corruption never shares
  source rows with training.

Eval metrics on held-out corrupted rows (and their clean counterparts):
  keep_kl    - mean teacher||student KL at non-cycle positions
  keep_top1  - fraction of non-cycle positions where student argmax ==
               teacher argmax
  cycle_surv - mean student softmax prob of the copy token at cycle
               positions (the quantity the hinge penalises)

Sparrow (vendored inline, same as train_loopgate_cloud.py) drives all
LoRA matrices - they are 2-D, so the spectral preset applies.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D_HID = 2304
N_LAYERS = 24
LORA_RANK = 8
LORA_ALPHA = 16
LORA_SCALE = LORA_ALPHA / LORA_RANK
BETA_KL = 5.0
CYCLE_TARGET = 0.02

# detector defaults (module-level so tests can rely on them)
P_MIN, P_MAX = 8, 192
OCC_MIN, PERSIST = 3, 8

ATTM_TARGETS = (  # (attribute path under layer.self_attn, checkpoint tensor name)
    ('q_proj.linear', 'wq_du'),
    ('k_proj.linear', 'wk_dv'),
    ('v_proj.linear', 'wv_dv'),
    ('o_proj.linear', 'wo_ud'),
    ('o_proj.gate_proj', 'gate_attn'),
)


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------
# cycle detector
# --------------------------------------------------------------------------
def detect_cycles(ids, p_min=P_MIN, p_max=P_MAX, occ_min=OCC_MIN, persist=PERSIST):
    """Scan a 1-D token-id list for periodic repetition.

    Returns (mask, lag): bool list / int list, len == len(ids).
    mask[j] True  -> position j sits inside a detected cycle;
    lag[j]        -> smallest qualifying period at j (0 when not in cycle).
    Exact definition in the module docstring.  O(n * n_periods).
    """
    n = len(ids)
    mask = [False] * n
    lag = [0] * n
    for p in range(p_min, min(p_max, n - 1) + 1):
        match = [False] * n
        for t in range(p, n):
            match[t] = ids[t] == ids[t - p]
        depth = [0] * n
        for t in range(p, n):
            if match[t]:
                depth[t] = depth[t - p] + 1
        fwd = [0] * n
        for t in range(n - 1, p - 1, -1):
            if match[t]:
                fwd[t] = fwd[t + 1] + 1 if t + 1 < n else 1
        for t in range(p, n):
            if depth[t] >= occ_min - 1 and fwd[t] >= persist and not mask[t]:
                mask[t] = True
                lag[t] = p
    return mask, lag


# --------------------------------------------------------------------------
# LoRA
# --------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """Drop-in replacement for nn.Linear: frozen base weight + B@A delta.

    A ~ N(0, 0.02) rowwise, B = 0 -> exact identity at init.  `lora_off`
    is a CLASS flag: when True, forward reduces to the frozen base linear.
    That turns the whole backbone into the teacher for the no-grad pass
    without copying weights or touching the engine modules.
    """

    lora_off = False

    def __init__(self, base_linear, rank=LORA_RANK):
        super().__init__()
        w = base_linear.weight
        self.base = nn.Linear(w.shape[1], w.shape[0], bias=False)
        self.base.weight = w
        self.A = nn.Parameter(torch.empty(rank, w.shape[1], device=w.device,
                                          dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(w.shape[0], rank, device=w.device,
                                          dtype=torch.float32))
        nn.init.normal_(self.A, std=0.02)

    def forward(self, x):
        y = self.base(x)
        if LoRALinear.lora_off:
            return y
        dt = x.to(torch.float32) @ self.A.T @ self.B.T
        return y + (dt * LORA_SCALE).to(y.dtype)


def _resolve(obj, dotted):
    for part in dotted.split('.'):
        obj = getattr(obj, part)
    return obj


def _set(obj, dotted, value):
    parts = dotted.split('.')
    for part in parts[:-1]:
        obj = getattr(obj, part)
    setattr(obj, parts[-1], value)


def inject_lora(text_model, n_layers=N_LAYERS):
    """Replace the 5 attention linears of every layer with LoRALinear.

    Operates on `text_model.layers`; both sliding and full attention layers
    share the same q/k/v/o/gate structure, so all 24 get the surgery.
    Returns the list of injected modules.
    """
    injected = []
    for li, layer in enumerate(text_model.layers[:n_layers]):
        attn = layer.self_attn
        for dotted, _ckpt in ATTM_TARGETS:
            base = _resolve(attn, dotted)
            if not isinstance(base, nn.Linear):
                raise TypeError(f'layer {li} {dotted} is {type(base)}, expected nn.Linear')
            lora = LoRALinear(base, rank=LORA_RANK).to(base.weight.device)
            _set(attn, dotted, lora)
            injected.append(lora)
    return injected


# --------------------------------------------------------------------------
# Sparrow optimizer (inline vendored, identical to train_loopgate_cloud.py)
# --------------------------------------------------------------------------
def _zeropower_ns(G, steps=5):
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.to(torch.bfloat16)
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


def _row_norm(X, r):
    n = X.norm(dim=-1, keepdim=True)
    return torch.where(n > 0, X * (r / (n + 1e-12)), X)


def _row_clip(X, r):
    n = X.norm(dim=-1, keepdim=True)
    scale = torch.clamp(r / (n + 1e-12), max=1.0)
    return X * scale


class Sparrow(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=False, ns_steps=5,
                 weight_decay=0.0, s='muon'):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                        weight_decay=weight_decay, s=s, kind='spectral')
        super().__init__(params, defaults)

    def _scale_s(self, p, s_cfg):
        m, d = p.size(-2), p.size(-1)
        if isinstance(s_cfg, (int, float)):
            return float(s_cfg)
        if s_cfg == 'muon':
            return max(1.0, (m / d) ** 0.5)
        if s_cfg == 'mup':
            return (m / d) ** 0.5
        if s_cfg == 'rms':
            return float(max(m, d)) ** 0.5
        raise ValueError(f'unknown s preset {s_cfg}')

    def direction(self, G, kind, s, shape, ns_steps=5):
        m, d = shape
        r = s * min(1.0, (d / m) ** 0.5)
        if kind == 'row':
            return _row_norm(G, r)
        if kind == 'gate_value' and m > d:
            X = _row_norm(G, r)
            X = _zeropower_ns(X, ns_steps) * s
            return _row_clip(X, r)
        return _zeropower_ns(G, ns_steps) * s

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError('Sparrow is for 2-D matrix params only')
                g = p.grad
                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(g)
                buf = state['momentum_buffer']
                buf.mul_(group['momentum']).add_(g, alpha=1 - group['momentum'])
                eff = g.add(buf, alpha=group['momentum']) if group['nesterov'] else buf
                m, d = p.size(-2), p.size(-1)
                s = self._scale_s(p, group['s'])
                upd = self.direction(eff, group['kind'], s, (m, d), ns_steps=group['ns_steps'])
                if group['weight_decay']:
                    p.mul_(1 - group['lr'] * group['weight_decay'])
                p.add_(upd, alpha=-group['lr'])


# --------------------------------------------------------------------------
# data: transcripts + synthetic cycle injection
# --------------------------------------------------------------------------
def load_traj_rows(path, vocab_limit):
    """prompt_ids ++ completion_ids per row; drop ids >= vocab_limit."""
    rows = []
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            ids = (r.get('prompt_ids') or []) + (r.get('completion_ids') or [])
            ids = [i for i in ids if 0 <= i < vocab_limit]
            if len(ids) >= 64:
                rows.append(ids)
    return rows


def corrupt_sample(ids, rng, seq_len, min_chunk=16, max_chunk=64):
    """Repeat one contiguous window K in {3,4,5} extra times, in place.

    Chooses chunk length w so the periodic run always satisfies the
    detector's strictest constraints (w >= P_MIN, K+1 >= OCC_MIN, and the
    tail occurrence itself is >= PERSIST long is NOT guaranteed for short
    chunks at high period - detector periods p<=w dominate, which is the
    intended operating regime).
    """
    ids = list(ids[:seq_len + 1])
    if len(ids) < max_chunk + 8:
        return ids
    w = int(rng.integers(min_chunk, max_chunk + 1))
    k = int(rng.integers(3, 6))
    lo = int(rng.integers(0, max(1, len(ids) - w)))
    chunk = ids[lo:lo + w]
    return ids[:lo + w] + chunk * k + ids[lo + w:]


def build_batch(rows, rng, batchsize, seq_len, pad_id, device):
    """Corrupt rows, pad to maxlen, compute cycle/copy/valid position masks
    in PREDICTION space (prediction i predicts token ids[i+1]).

    Returns ids [B,L] plus float/bool tensors:
      copy_tok [B,L-1] long   - copy continuation token per prediction
      cyc      [B,L-1] bool   - prediction is a cycle copy position
      keep     [B,L-1] bool   - prediction is a valid non-cycle position
    """
    batch = [corrupt_sample(rows[int(rng.integers(0, len(rows)))], rng, seq_len)
             for _ in range(batchsize)]
    maxlen = max(len(b) for b in batch)
    ids = torch.full((batchsize, maxlen), pad_id, dtype=torch.long)
    cyc = torch.zeros(batchsize, maxlen - 1, dtype=torch.bool)
    keep = torch.zeros(batchsize, maxlen - 1, dtype=torch.bool)
    copy_tok = torch.zeros(batchsize, maxlen - 1, dtype=torch.long)
    for b, seq in enumerate(batch):
        ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        mask, lag = detect_cycles(seq)
        for i in range(len(seq) - 1):  # prediction i -> token position j=i+1
            j = i + 1
            keep[b, i] = True  # overwritten below when cyclic
            if mask[j] and lag[j] > 0 and j - lag[j] + 1 < len(seq):
                cyc[b, i] = True
                keep[b, i] = False
                copy_tok[b, i] = seq[j - lag[j] + 1]
    dev = device
    return (ids.to(dev), copy_tok.to(dev), cyc.to(dev), keep.to(dev))


# --------------------------------------------------------------------------
# losses
# --------------------------------------------------------------------------
def kl_per_position(student_logits, teacher_logits):
    """fp32 forward KL(teacher || student) per position.  [B,L,V] -> [B,L]"""
    lt = teacher_logits.float()
    ls = student_logits.float()
    logp_t = lt - torch.logsumexp(lt, dim=-1, keepdim=True)
    logp_s = ls - torch.logsumexp(ls, dim=-1, keepdim=True)
    p_t = logp_t.exp()
    return (p_t * (logp_t - logp_s)).sum(-1)


def copy_survival(student_logits, copy_tok):
    """softmax prob of the copy continuation token per position (fp32)."""
    ls = student_logits.float()
    logp = ls - torch.logsumexp(ls, dim=-1, keepdim=True)
    return logp.gather(-1, copy_tok.unsqueeze(-1)).squeeze(-1).exp()


def cycle_surv_loss(student_logits, copy_tok, cyc_mask, target=CYCLE_TARGET):
    surv = copy_survival(student_logits, copy_tok)
    if not cyc_mask.any():
        return student_logits.sum() * 0.0, 0.0
    pen = torch.relu(surv[cyc_mask] - target)
    return pen.mean(), surv[cyc_mask].mean().item()


# --------------------------------------------------------------------------
# model loading / forward helpers
# --------------------------------------------------------------------------
def load_backbone(checkpoint, quant4=False):
    from transformers import AutoModelForCausalLM
    cc = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    compute_dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
    kw = dict(device_map='auto' if torch.cuda.is_available() else None)
    if quant4:
        from transformers import BitsAndBytesConfig
        kw['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True)
    else:
        kw['torch_dtype'] = compute_dtype
    try:
        return AutoModelForCausalLM.from_pretrained(checkpoint, **kw)
    except Exception:
        # composite checkpoints register under image-text-to-text
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(checkpoint, **kw)


def find_text_model(model):
    inner = model.model if hasattr(model, 'model') else model
    tm = getattr(inner, 'language_model', None) or getattr(inner, 'llm', None) or inner
    if not hasattr(tm, 'layers'):
        # text-only checkpoint: inner IS the text model
        tm = inner
    return tm


def student_forward(model, inp):
    # teacher forcing over the whole sequence: no incremental decoding,
    # so no KV/conv cache is needed (also keeps memory at one forward).
    return model(input_ids=inp, use_cache=False).logits


def teacher_forward(model, inp):
    LoRALinear.lora_off = True
    try:
        with torch.no_grad():
            return model(input_ids=inp, use_cache=False).logits
    finally:
        LoRALinear.lora_off = False


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, rows, rng, seq_len, pad_id, device, n_batches=4, batchsize=4):
    model.eval()
    out = {'keep_kl': [], 'keep_top1': [], 'cycle_surv': []}
    for _ in range(n_batches):
        ids, copy_tok, cyc, keep = build_batch(rows, rng, batchsize, seq_len,
                                               pad_id, device)
        inp = ids[:, :-1]
        s_logits = student_forward(model, inp).float()
        t_logits = teacher_forward(model, inp).float()
        kl = kl_per_position(s_logits, t_logits)
        if keep.any():
            out['keep_kl'].append(kl[keep].mean().item())
            same = (s_logits.argmax(-1) == t_logits.argmax(-1))
            out['keep_top1'].append(same[keep].float().mean().item())
        if cyc.any():
            surv = copy_survival(s_logits, copy_tok)
            out['cycle_surv'].append(surv[cyc].mean().item())
    model.train()
    return {k: float(np.mean(v)) if v else float('nan') for k, v in out.items()}


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--data', required=True, help='sharegpt_traj.jsonl')
    ap.add_argument('--steps', type=int, default=800)
    ap.add_argument('--seq-len', type=int, default=384)
    ap.add_argument('--batchsize', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-2)
    ap.add_argument('--beta', type=float, default=BETA_KL)
    ap.add_argument('--cycle-target', type=float, default=CYCLE_TARGET)
    ap.add_argument('--eval-every', type=int, default=100)
    ap.add_argument('--eval-mod', type=int, default=10,
                    help='1/eval-mod rows held out for eval')
    ap.add_argument('--out', default='/kaggle/working/cyclesurv_lora.pt')
    ap.add_argument('--quant4', action='store_true')
    args = ap.parse_args()

    t0 = time.time()
    model = load_backbone(args.checkpoint, quant4=args.quant4)
    for p in model.parameters():
        p.requires_grad_(False)
    log(f'backbone loaded in {time.time()-t0:.0f}s')

    text_model = find_text_model(model)
    n_layers = len(text_model.layers)
    log(f'{n_layers} decoder layers; injecting rank-{LORA_RANK} LoRA into '
        f'{len(ATTM_TARGETS)} attention linears each')
    injected = inject_lora(text_model, n_layers=n_layers)
    n_params = sum(p.numel() for m in injected for p in (m.A, m.B))
    log(f'{len(injected)} LoRA modules, {n_params/1e6:.2f}M trainable params')

    first_dev = next(model.parameters()).device
    mats = []
    for m in injected:
        mats += [m.A, m.B]
    opt = Sparrow([{'params': mats, 'kind': 'spectral'}], lr=args.lr)

    vocab = model.get_output_embeddings().weight.shape[0]
    rows = load_traj_rows(args.data, vocab_limit=vocab)
    train_rows = [r for i, r in enumerate(rows) if i % args.eval_mod != 0]
    eval_rows = [r for i, r in enumerate(rows) if i % args.eval_mod == 0]
    log(f'{len(train_rows)} train / {len(eval_rows)} eval rows '
        f'(vocab limit {vocab})')

    pad_id = int(getattr(model.config, 'pad_token_id', None) or 0)
    rng = np.random.default_rng(0)
    eval_rng = np.random.default_rng(1234)

    base = evaluate(model, eval_rows, eval_rng, args.seq_len, pad_id, first_dev)
    log('pre-train eval: ' + ' '.join(f'{k}={v:.4f}' for k, v in base.items()))

    model.train()
    for step in range(args.steps):
        ids, copy_tok, cyc, keep = build_batch(train_rows, rng, args.batchsize,
                                               args.seq_len, pad_id, first_dev)
        inp = ids[:, :-1]
        s_logits = student_forward(model, inp)
        t_logits = teacher_forward(model, inp)

        l_cyc, surv = cycle_surv_loss(s_logits, copy_tok, cyc,
                                      target=args.cycle_target)
        kl = kl_per_position(s_logits.float(), t_logits)
        l_keep = kl[keep].mean() if keep.any() else kl.mean() * 0.0
        loss = l_cyc + args.beta * l_keep

        loss.backward()
        opt.step()
        opt.zero_grad()
        if step % args.eval_every == 0:
            log(f'step {step}: loss {loss.item():.4f} cyc_pen {l_cyc.item():.4f} '
                f'surv {surv:.4f} keep_kl {l_keep.item():.4f} '
                f'cycpos {int(cyc.sum())}/{int(keep.sum())}')

    final = evaluate(model, eval_rows, eval_rng, args.seq_len, pad_id, first_dev)
    log('post-train eval: ' + ' '.join(f'{k}={v:.4f}' for k, v in final.items()))

    sd = {}
    for li, layer in enumerate(text_model.layers[:n_layers]):
        for dotted, ckpt in ATTM_TARGETS:
            mod = _resolve(layer.self_attn, dotted)
            sd[f'layer{li}.{ckpt}.A'] = mod.A.detach().cpu()
            sd[f'layer{li}.{ckpt}.B'] = mod.B.detach().cpu()
    torch.save({'lora': sd, 'rank': LORA_RANK, 'alpha': LORA_ALPHA,
                'metrics': {'pre': base, 'post': final},
                'args': vars(args)}, args.out)
    log(f'saved {args.out}; wall {(time.time()-t0)/60:.0f} min')


if __name__ == '__main__':
    main()
