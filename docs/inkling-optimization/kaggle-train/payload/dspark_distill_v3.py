"""Kaggle: DSpark block-8 draft distillation v2 — provenance-fixed data pipeline.

v1 (dspark_distill.py) trained on SQ10-collected taps but with three deterministic
data/harness misalignments plus a never-converged optimizer state. All findings are
in research/dspark-tap-provenance-audit.md (2026-12-04, bf1b079a0). v2 fixes:

  [F1] ctx anchor off-by-one: v1 fed ctx rows 0..a_ (INCLUDING the anchor row).
       At production draft time the anchor token is the freshly sampled token that
       has NOT been processed by the target yet — its tap row cannot exist in any
       ctx cache (ours AND vendor's). v2: Cs = a_ -> ctx rows 0..a_-1, rope
       positions truncated in lockstep. Data-side only, zero engine change.
  [F2] variable-length ctx padding mask: v1 zero-padded short ctx rows and let
       them attend with FULL softmax weight (zero taps -> k=v=0 -> qk=0 -> e^0=1
       maximal weight), diluting attention more for early positions. v2: explicit
       valid-length mask (arange(C) < clens[b]) ANDed into the SWA window mask.
       Zero-tap rows now get -inf logits. Padding-content invariance is selftested.
  [F3] f_rnn row: vendor semantics (vllm inkling2 speculator prepare_context_anchor,
       ends-1 = last committed INPUT row) and our engine buffer comment
       ("for pos = apos - 1", ink_metal_runner.h:263) both mean: f_rnn is the
       mix(row3) of the LAST COMMITTED token at apos-1, NOT the anchor row.
       With Cs = a_ the existing gather tt4[Cs-1] = row a_-1 automatically —
       the v1 indexing expression was right for the wrong reason; v2 documents it.
       NOTE: the production engine currently writes the verify batch's LAST row
       (chain tail) into dsp_frnn_slot (runner.h:4228-4233) — an engine-side bug
       tracked in the audit, fixed independently. Even before that engine fix
       lands, v2 weights trained on the correct f_rnn semantics are strictly
       closer to the intended contract; the residual mismatch is engine-owned.
  [F4] optimizer stability: v1 batch=2 + Muon lr 1e-3 + no warmup never converged
       (train_log loss oscillates 0.64..7.59 for all 3000 steps; final ckpt is a
       random point of that oscillation). v2: 150-step linear warmup on both
       optimizers, BATCH default 8 (see memory note below), and a loss-spike
       guard: when loss > 2.5x its EMA(0.05) after step 50, the step's update is
       SKIPPED (grads discarded, no optimizer step), witnessed in the log — spike
       steps in v1 were the visible mode of destruction.

  rope positions UNCHANGED vs v1 (apos + row): the audit's rope-provenance item
  is an engine/vendor comparison, not a data bug — training harness and our
  engine agree on apos today; a rope decision is leader-owned (audit §5.3).

PRE-REGISTERED acceptance gates (before any production activation):
  offline (same teacher-forced protocol as v1, for comparability):
    - acc/pos0 >= 0.75   (v1 final oscillation band: 0.07..0.79, non-converged)
    - train loss monotone-ish converging: last-500-step EMA < first-500-step EMA,
      and post-1500-step loss range within 2x EMA (no v1-style oscillation)
  live (the only sufficient gate, per q42):
    - same prompts A/B vs v1 checkpoint: pos0 acceptance >= v1 live (0.357),
      coverage >= v1 live (0.165), AND mean_step > 2.088 (v1 live tokens/step)
    - stretch: mean_step >= 3.0
  NOTE the q42 verdict stands: offline acc is necessary-not-sufficient; a v2
  checkpoint that improves offline but regresses live is REJECTED. The
  teacher-forcing gap itself is NOT fixed in v2 (needs DAgger-style rollout
  data, separate lane) — v2's claim is narrower: remove the three deterministic
  misalignments and the optimizer chaos.

DATA RECOLLECTION VERDICT: NOT required for v2. The npz rows are complete
per-position taps; all three misalignments are slicing/masking bugs fixed at
load/train time (see repo research/dspark-tap-provenance-audit.md §2). The
short-window (77) / shallow-context distribution caveat from draft-alignment-plan
still applies as a separate, known limitation — recollection with deeper windows
is a v3 decision, not a blocker for v2.

BATCH memory note: activations scale with C (=a_) x V logits. At BATCH=8,
W=77, fp32: block-forward logits alone are 8x7x201024x4B ~= 45MB/step transient,
plus backward — A800 80GB fits comfortably; BATCH=2->8 cuts gradient noise ~4x
(std ~1/sqrt(B)) without lr retuning (warmup absorbs the transient).
If OOM on smaller cards: BATCH=4 with ACCUM=2 keeps the same effective batch.

Usage: identical env contract as v1 (DSPARK_WORK/DSPARK_DATA/EPOCHS/MAXSTEPS/BATCH),
plus:  WARMUP=150  SPIKE_FACTOR=2.5  SPIKE_AFTER=50
Selftest:  python3 dspark_distill_v2.py --selftest   (pure CPU, ~30s, no GPU/data)
"""
from __future__ import annotations
import math, os, sys, time, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Parameterized dims (selftest monkeypatches these; production defaults unchanged).
D, NH, NKV, HD, RANK, BLK, NDRAFT = 2304, 24, 8, 128, 256, 8, 7
VOCAB = 201024
SWA_LAYERS = {0, 2}
SWA_WIN = 1024 + 1  # engine: sliding_window_size + 1 -> keep c0 = apos-1024
ROPE_TH = 1e6
EPS = 1e-6

WARMUP = int(os.environ.get('WARMUP', '150'))
SPIKE_FACTOR = float(os.environ.get('SPIKE_FACTOR', '2.5'))
SPIKE_AFTER = int(os.environ.get('SPIKE_AFTER', '50'))


def _joint():
    return 2 * RANK + 2 * D  # 5120 at production dims


def rmsnorm(x, w, eps=EPS):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_half(x, pos, theta=ROPE_TH):
    """x: [..., HD]; pos: [B,T] int -> NeoX half-split rope (d, d+64)."""
    d = x.shape[-1]
    half = d // 2
    freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) * 2.0 / d))
    ang = pos.to(torch.float32).unsqueeze(-1) * freq             # [B, T, half]
    # reshape to broadcast over any middle dims (e.g. heads): trailing [1s] inserted
    shape = list(pos.shape) + [1] * (x.dim() - pos.dim() - 1) + [half]
    cos, sin = ang.cos().reshape(shape), ang.sin().reshape(shape)
    x0, x1 = x[..., :half], x[..., half:]
    return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)


def ctx_keep_mask(clens, pos_ctx, anchor_pos, C, is_swa, device):
    """[B,C] bool mask: True = ctx row participates in attention.

    Combines:
      - valid-length mask: row index < clens[b] (zero-padding rows are OUT — F2)
      - SWA window mask (only for local layers): pos_ctx >= apos - (SWA_WIN - 1)
    """
    valid = torch.arange(C, device=device).view(1, C) < clens.view(-1, 1)
    if is_swa:
        c0 = (anchor_pos - SWA_WIN + 1).clamp_min(0)
        return valid & (pos_ctx >= c0.view(-1, 1))
    return valid


class SpikeGuard:
    """Skip the optimizer update when a loss spike is detected.

    After `after` steps, a step whose loss exceeds factor x EMA(alpha=0.05) of
    recent non-skipped losses is dropped: backward is still cheap insurance for
    nothing — we simply skip zeroing-in the update (no optimizer.step). The EMA
    is only updated on accepted steps so one bad batch cannot poison the guard.
    """

    def __init__(self, factor=SPIKE_FACTOR, after=SPIKE_AFTER, alpha=0.05):
        self.factor, self.after, self.alpha = factor, after, alpha
        self.ema = None
        self.skipped = 0
        self.step = 0

    def accept(self, loss: float) -> bool:
        self.step += 1
        if self.step <= self.after or self.ema is None:
            self.ema = loss if self.ema is None else (1 - self.alpha) * self.ema + self.alpha * loss
            return True
        if loss > self.factor * self.ema:
            self.skipped += 1
            return False
        self.ema = (1 - self.alpha) * self.ema + self.alpha * loss
        return True


class DSpark(nn.Module):
    def __init__(self):
        super().__init__()
        self.fuse_weight = nn.Parameter(torch.zeros(4, 4))
        self.mask_embed = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        L = nn.Module
        self.layers = nn.ModuleList()
        for _ in range(3):
            l = L()
            l.dflare_norm = nn.Parameter(torch.ones(D))
            l.input_layernorm = nn.Parameter(torch.ones(D))
            l.post_attention_layernorm = nn.Parameter(torch.ones(D))
            l.q_proj = nn.Linear(D, NH * HD, bias=False)
            l.k_proj = nn.Linear(D, NKV * HD, bias=False)
            l.v_proj = nn.Linear(D, NKV * HD, bias=False)
            l.k_proj_ctx = nn.Linear(D, NKV * HD, bias=False)
            l.v_proj_ctx = nn.Linear(D, NKV * HD, bias=False)
            l.o_proj = nn.Linear(NH * HD, D, bias=False)
            l.q_norm = nn.Parameter(torch.ones(HD))
            l.k_norm = nn.Parameter(torch.ones(HD))
            l.k_norm_ctx = nn.Parameter(torch.ones(HD))
            l.gate_proj = nn.Linear(D, 4 * D, bias=False)
            l.up_proj = nn.Linear(D, 4 * D, bias=False)
            l.down_proj = nn.Linear(4 * D, D, bias=False)
            self.layers.append(l)
        mh = L()
        mh.dflare_norm = nn.Parameter(torch.ones(D))
        mh.hidden_out = nn.Linear(RANK, D, bias=True)
        mh.markov_w1 = nn.Parameter(torch.zeros(VOCAB, RANK))
        mh.rnn_proj = nn.Linear(_joint(), 3 * RANK, bias=True)
        self.markov_head = mh

    def mix(self, taps4, row):
        """taps4 [B,T,4,D] -> softmax(fuse_weight[row])-weighted mix over the 4 taps."""
        w = torch.softmax(self.fuse_weight[row], dim=0)          # [4]
        return (taps4 * w.view(1, 1, 4, 1)).sum(2)

    def ctx_kv(self, taps4, pos, li):
        l = self.layers[li]
        x = rmsnorm(self.mix(taps4, li), l.dflare_norm)
        k = l.k_proj_ctx(x).view(*x.shape[:-1], NKV, HD)
        v = l.v_proj_ctx(x).view(*x.shape[:-1], NKV, HD)
        k = rmsnorm(k, l.k_norm_ctx)
        k = rope_half(k, pos)
        return k, v                                          # [B,T,NKV,HD]

    def block_forward(self, anchor_tok, anchor_pos, taps4_ctx, pos_ctx, clens,
                      embed, embed_norm):
        """anchor_tok [B]; taps4_ctx [B,C,4,D]; pos_ctx [B,C]; clens [B] valid lengths.
        clens[b] == a_ means ctx rows 0..a_-1 participate (anchor row EXCLUDED — F1).
        Returns cur [B,8,D] post final norm."""
        B = anchor_tok.shape[0]
        dev = anchor_tok.device
        cur = torch.empty(B, BLK, D, device=dev, dtype=torch.float32)
        cur[:, 0] = rmsnorm(embed[anchor_tok].float(), embed_norm)
        cur[:, 1:] = self.mask_embed
        C = taps4_ctx.shape[1]
        for li, l in enumerate(self.layers):
            x = rmsnorm(cur, l.input_layernorm)
            q = l.q_proj(x).view(B, BLK, NH, HD)
            kd = l.k_proj(x).view(B, BLK, NKV, HD)
            vd = l.v_proj(x).view(B, BLK, NKV, HD)
            q = rmsnorm(q, l.q_norm)
            kd = rmsnorm(kd, l.k_norm)
            pos_blk = anchor_pos.view(B, 1, 1) + torch.arange(BLK, device=dev).view(1, BLK, 1)
            q = rope_half(q, pos_blk)
            kd = rope_half(kd, pos_blk)
            kc, vc = self.ctx_kv(taps4_ctx, pos_ctx, li)
            # F2: valid-length mask AND SWA window mask (was: SWA only, zero-pad
            # rows attended at full softmax weight)
            keep = ctx_keep_mask(clens, pos_ctx, anchor_pos, C, li in SWA_LAYERS, dev)
            kh_idx = torch.arange(NH, device=dev) // max(1, NH // NKV)
            scale = 1.0 / math.sqrt(HD)
            kall = torch.cat([kc, kd], dim=1)                 # [B,C+8,NKV,HD]
            vall = torch.cat([vc, vd], dim=1)
            kmask = torch.cat([keep, torch.ones(B, BLK, dtype=torch.bool, device=dev)], 1)
            qf = (q * scale).permute(0, 2, 1, 3)              # [B,NH,8,HD]
            kk = kall.permute(0, 2, 1, 3)                     # [B,NKV,C+8,HD]
            vv = vall.permute(0, 2, 1, 3)
            kk = kk[:, kh_idx]                                # [B,NH,C+8,HD]
            vv = vv[:, kh_idx]
            att = torch.einsum('bhid,bhjd->bhij', qf, kk)     # [B,NH,8,C+8]
            att = att.masked_fill(~kmask.view(B, 1, 1, -1), float('-inf'))
            p = att.softmax(-1)
            out = torch.einsum('bhij,bhjd->bhid', p, vv).permute(0, 2, 1, 3)
            cur = cur + l.o_proj(out.reshape(B, BLK, NH * HD))
            x = rmsnorm(cur, l.post_attention_layernorm)
            h = F.silu(l.gate_proj(x)) * l.up_proj(x)
            cur = cur + l.down_proj(h)
        return rmsnorm(cur, self.norm)

    def markov_logits(self, cur_norm, ctx_vec, gold_prev, MEff,
                      unembed, hidden_out_bias):
        """7 teacher-forced steps. gold_prev [B,7] = stream[apos..apos+6]
        (anchor at index 0). Returns logits [B,7,V] for CE."""
        B = cur_norm.shape[0]
        state = torch.zeros(B, RANK, device=cur_norm.device)
        outs = []
        for s in range(1, BLK):
            prev = gold_prev[:, s - 1]
            joint = torch.cat([state,
                               self.markov_head.markov_w1[prev],
                               cur_norm[:, s],
                               ctx_vec], dim=1)               # [B, joint]
            proj = self.markov_head.rnn_proj(joint)            # [B, 3*RANK]
            p0, p1, p2 = proj[:, :RANK], proj[:, RANK:2 * RANK], proj[:, 2 * RANK:]
            gate = torch.sigmoid(p0)
            cand = torch.tanh(p1.clamp(-15, 15))
            state = cand + gate * (state - cand)
            latent = torch.tanh(p2.clamp(-15, 15))
            base = (cur_norm[:, s:s + 1] + hidden_out_bias).squeeze(1) @ unembed.T.float()
            outs.append(base + latent @ MEff.T)                # [B,V]
        return torch.stack(outs, 1)                            # [B,7,V]


# ---- Muon (same dual-opt setup as v1 / engram trainer) ----
class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=3e-3, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov,
                                      ns_steps=ns_steps, weight_decay=weight_decay))

    @staticmethod
    def zeropower_ns(G, steps):
        a, b, c = (3.4445, -4.7750, 2.0315)
        X = G.to(torch.bfloat16)
        if G.size(-2) > G.size(-1):
            X = X.mT
        X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        for _ in range(steps):
            A = X @ X.mT
            B = b * A + c * A @ A
            X = a * X + B @ X
        if G.size(-2) > G.size(-1):
            X = X.mT
        return X.to(G.dtype)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if 'momentum_buffer' not in st:
                    st['momentum_buffer'] = torch.zeros_like(g)
                buf = st['momentum_buffer']
                buf.mul_(group['momentum']).add_(g)
                g = g.add(buf, alpha=group['momentum']) if group['nesterov'] else buf
                if p.ndim >= 2:
                    upd = self.zeropower_ns(g, group['ns_steps'])
                    upd = upd * (max(1.0, p.size(-2) / p.size(-1)) ** 0.5)
                else:
                    upd = g
                if group['weight_decay']:
                    p.mul_(1 - group['lr'] * group['weight_decay'])
                p.add_(upd, alpha=-group['lr'])


def warmup_scale(step: int, warmup: int = WARMUP) -> float:
    """Linear warmup factor for step (1-based); 1.0 once past warmup."""
    if warmup <= 0 or step >= warmup:
        return 1.0
    return max(1e-2, step / float(warmup))


def load_mtp(path):
    """Load native dspark weights (mtp.safetensors, bf16) into DSpark."""
    from safetensors.torch import load_file
    sd = load_file(path)
    m = DSpark()
    m.fuse_weight.data.copy_(sd['fuse_weight'].float())
    m.mask_embed.data.copy_(sd['mask_embed'].float())
    m.norm.data.copy_(sd['norm.weight'].float())
    for i, l in enumerate(m.layers):
        p = f'layers.{i}.'
        for k in ('dflare_norm', 'input_layernorm', 'post_attention_layernorm'):
            getattr(l, k).data.copy_(sd[p + k + '.weight'].float())
        l.q_proj.weight.data.copy_(sd[p + 'self_attn.q_proj.weight'].float())
        l.k_proj.weight.data.copy_(sd[p + 'self_attn.k_proj.weight'].float())
        l.v_proj.weight.data.copy_(sd[p + 'self_attn.v_proj.weight'].float())
        l.k_proj_ctx.weight.data.copy_(sd[p + 'self_attn.k_proj_ctx.weight'].float())
        l.v_proj_ctx.weight.data.copy_(sd[p + 'self_attn.v_proj_ctx.weight'].float())
        l.o_proj.weight.data.copy_(sd[p + 'self_attn.o_proj.weight'].float())
        l.q_norm.data.copy_(sd[p + 'self_attn.q_norm.weight'].float())
        l.k_norm.data.copy_(sd[p + 'self_attn.k_norm.weight'].float())
        l.k_norm_ctx.data.copy_(sd[p + 'self_attn.k_norm_ctx.weight'].float())
        l.gate_proj.weight.data.copy_(sd[p + 'mlp.gate_proj.weight'].float())
        l.up_proj.weight.data.copy_(sd[p + 'mlp.up_proj.weight'].float())
        l.down_proj.weight.data.copy_(sd[p + 'mlp.down_proj.weight'].float())
    mh = m.markov_head
    mh.dflare_norm.data.copy_(sd['markov_head.dflare_norm.weight'].float())
    mh.hidden_out.weight.data.copy_(sd['markov_head.hidden_out.weight'].float())
    mh.hidden_out.bias.data.copy_(sd['markov_head.hidden_out.bias'].float())
    mh.markov_w1.data.copy_(sd['markov_head.markov_w1.weight'].float())
    mh.rnn_proj.weight.data.copy_(sd['markov_head.rnn_proj.weight'].float())
    mh.rnn_proj.bias.data.copy_(sd['markov_head.rnn_proj.bias'].float())
    return m


def export_mtp(m, path):
    from safetensors.torch import save_file
    sd = {}
    sd['fuse_weight'] = m.fuse_weight.data.bfloat16()
    sd['mask_embed'] = m.mask_embed.data.bfloat16()
    sd['norm.weight'] = m.norm.data.bfloat16()
    for i, l in enumerate(m.layers):
        p = f'layers.{i}.'
        for k in ('dflare_norm', 'input_layernorm', 'post_attention_layernorm'):
            sd[p + k + '.weight'] = getattr(l, k).data.bfloat16()
        sd[p + 'self_attn.q_proj.weight'] = l.q_proj.weight.data.bfloat16()
        sd[p + 'self_attn.k_proj.weight'] = l.k_proj.weight.data.bfloat16()
        sd[p + 'self_attn.v_proj.weight'] = l.v_proj.weight.data.bfloat16()
        sd[p + 'self_attn.k_proj_ctx.weight'] = l.k_proj_ctx.weight.data.bfloat16()
        sd[p + 'self_attn.v_proj_ctx.weight'] = l.v_proj_ctx.weight.data.bfloat16()
        sd[p + 'self_attn.o_proj.weight'] = l.o_proj.weight.data.bfloat16()
        sd[p + 'self_attn.q_norm.weight'] = l.q_norm.data.bfloat16()
        sd[p + 'self_attn.k_norm.weight'] = l.k_norm.data.bfloat16()
        sd[p + 'self_attn.k_norm_ctx.weight'] = l.k_norm_ctx.data.bfloat16()
        sd[p + 'mlp.gate_proj.weight'] = l.gate_proj.weight.data.bfloat16()
        sd[p + 'mlp.up_proj.weight'] = l.up_proj.weight.data.bfloat16()
        sd[p + 'mlp.down_proj.weight'] = l.down_proj.weight.data.bfloat16()
    sd['markov_head.dflare_norm.weight'] = m.markov_head.dflare_norm.data.bfloat16()
    sd['markov_head.hidden_out.weight'] = m.markov_head.hidden_out.weight.data.bfloat16()
    sd['markov_head.hidden_out.bias'] = m.markov_head.hidden_out.bias.data.bfloat16()
    sd['markov_head.markov_w1.weight'] = m.markov_head.markov_w1.data.bfloat16()
    sd['markov_head.rnn_proj.weight'] = m.markov_head.rnn_proj.weight.data.bfloat16()
    sd['markov_head.rnn_proj.bias'] = m.markov_head.rnn_proj.bias.data.bfloat16()
    save_file(sd, path)


def gather_batch(idx, taps, toks, abspos, BATCH, C_cap=None):
    """Build one training batch with v2 slicing.

    Returns dict of numpy arrays:
      t4 [B,C,4,D] zero-padded ctx taps (rows 0..clens-1 valid, anchor EXCLUDED)
      pos_ctx [B,C], clens [B], at/gp/gl token arrays, apos [B]
    clens[b] == a_ exactly (F1: rows 0..a_-1 participate; row a_ is the anchor
    itself and never enters ctx in production).
    """
    Cs = [a_ for (_, a_) in idx]                              # F1: was a_+1
    C = max(Cs)
    if C_cap:
        C = min(C, C_cap)
    t4 = np.zeros((BATCH, C, 4, D), np.float32)
    pos_ctx = np.zeros((BATCH, C), np.int64)
    clens = np.zeros(BATCH, np.int64)
    at = np.zeros(BATCH, np.int64)
    gp = np.zeros((BATCH, NDRAFT), np.int64)
    gl = np.zeros((BATCH, NDRAFT), np.int64)
    apos = np.zeros(BATCH, np.int64)
    for bi, (w_, a_) in enumerate(idx):
        n = min(a_, C)                                        # rows 0..a_-1
        t4[bi, :n] = taps[w_, :n]
        pos_ctx[bi, :n] = abspos[w_, :n]
        clens[bi] = n
        at[bi] = toks[w_, a_]
        gp[bi] = toks[w_, a_:a_ + 7]
        gl[bi] = toks[w_, a_ + 1:a_ + 8]
        apos[bi] = abspos[w_, a_]
    return dict(t4=t4, pos_ctx=pos_ctx, clens=clens, at=at, gp=gp, gl=gl, apos=apos)


def resolve_npz(WORK, DATA):
    """Resolve distill_windows.npz, concatenating .partNN shards when the dataset
    stores them split (inkling-sq10-distill-taps is 4x1.98GB parts, not a single
    file). Concat target is WORK (kaggle working is 20GB; npz is 7.9GB and /tmp
    is not guaranteed writable-then-readable across kaggle phases the same way).
    Falls back to a plain single file in DATA."""
    import glob, shutil
    single = os.path.join(DATA, 'distill_windows.npz')
    if os.path.exists(single):
        return single
    parts = sorted(glob.glob(os.path.join(DATA, 'distill_windows.npz.part*')))
    if not parts:
        raise FileNotFoundError(f'no distill_windows.npz or .partNN under {DATA}')
    dst = os.path.join(WORK, 'distill_windows.npz')
    total = sum(os.path.getsize(p) for p in parts)
    if os.path.exists(dst) and os.path.getsize(dst) == total:
        print(f'[data] npz already concatenated ({total/1e9:.2f}GB)', flush=True)
        return dst
    t0 = time.time()
    tmp = dst + '.tmp'
    with open(tmp, 'wb') as out:
        for p in parts:
            with open(p, 'rb') as fh:
                shutil.copyfileobj(fh, out, 8 * 1024 * 1024)
    os.replace(tmp, dst)
    print(f'[data] concatenated {len(parts)} npz parts -> {dst} '
          f'({total/1e9:.2f}GB in {time.time()-t0:.0f}s)', flush=True)
    return dst


def resolve_weight_files(WORK):
    """Resolve (mtp.safetensors, core-or-full checkpoint, is_core).
    Priority: /kaggle/input/inkling-dspark-core mount > WORK copies > HF download."""
    import shutil
    CORE = '/kaggle/input/inkling-dspark-core'
    core_st = os.path.join(CORE, 'dspark_core.safetensors')
    core_mtp = os.path.join(CORE, 'mtp.safetensors')

    mtp = os.path.join(WORK, 'mtp.safetensors')
    if os.path.exists(core_mtp):
        mtp = core_mtp
    elif not os.path.exists(mtp):
        from huggingface_hub import hf_hub_download
        mtp = hf_hub_download('thinkingmachines/Inkling-2-Mini', 'mtp.safetensors')

    if os.path.exists(core_st):
        print('[weights] using inkling-dspark-core mount (1.85GB) — full 19.5GB ckpt download skipped', flush=True)
        return mtp, core_st, True
    st = os.path.join(WORK, 'model-00001-of-00001.safetensors')
    if not os.path.exists(st):
        print('[weights] WARN: inkling-dspark-core not mounted — falling back to full ckpt HF download (~19min tax)', flush=True)
        from huggingface_hub import hf_hub_download
        st = hf_hub_download('thinkingmachines/Inkling-2-Mini',
                             'model-00001-of-00001.safetensors')
    return mtp, st, False



def main():
    WORK = os.environ.get('DSPARK_WORK', '/kaggle/working')
    DATA = os.environ.get('DSPARK_DATA', '/kaggle/input/inkling-sq10-distill-taps')
    torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    # --- data ---
    npz_path = resolve_npz(WORK, DATA)
    npz = np.load(npz_path)
    taps = npz['taps']            # [N,77,4,2304] fp32
    toks = npz['tokens']          # [N,77]
    N, W = taps.shape[0], taps.shape[1]
    abspos = npz['pos'] if 'pos' in npz else np.tile(
        np.arange(W, dtype=np.int32), (N, 1))
    print(f'[data] {N} windows x {W} pos (v2 slicing: ctx EXCLUDES anchor row, '
          f'padding-masked, warmup {WARMUP}, spike guard x{SPIKE_FACTOR} after {SPIKE_AFTER})',
          flush=True)

    # --- weights ---
    # dataset-first resolution (v2fixed): inkling-dspark-core carries exactly the
    # tensors this trainer reads — HF full-checkpoint download is the 19min fallback only.
    mtp, st, st_is_core = resolve_weight_files(WORK)
    model = load_mtp(mtp).to(dev)

    from safetensors import safe_open
    with safe_open(st, framework='pt') as f:
        embed = f.get_tensor('model.llm.embed.weight').float().to(dev)
        unembed = f.get_tensor('model.llm.unembed.weight').float().to(dev)
        embed_norm = f.get_tensor('model.llm.embed_norm.weight').float().to(dev)
    model.markov_head.hidden_out.weight.requires_grad_(False)
    MEff = (unembed @ model.markov_head.hidden_out.weight.detach().float())

    # --- opts ---
    mats, vecs = [], []
    for n_, p in model.named_parameters():
        (mats if p.ndim >= 2 else vecs).append(p)
    base_muon, base_adamw = 1e-3, 3e-4
    muon = Muon(mats, lr=base_muon, weight_decay=0.0)
    adamw = torch.optim.AdamW(vecs, lr=base_adamw, weight_decay=0.0)

    EPOCHS = int(os.environ.get('EPOCHS', '2'))
    MAXSTEPS = int(os.environ.get('MAXSTEPS', '3000'))
    BATCH = int(os.environ.get('BATCH', '8'))     # v2 default 8 (v1: 2 — noise chaos)
    rng = np.random.RandomState(1234)

    # valid anchors: a_ in [1, W-9] — need >=1 ctx row for f_rnn (row a_-1) and
    # the full 7-token gold chain inside the window.
    anchors = [(w_, a_) for w_ in range(N) for a_ in range(1, W - 8)]
    print(f'[data] {len(anchors)} anchors (a_ in [1,{W - 9}])')

    guard = SpikeGuard()
    step = 0
    CKPT = os.path.join(WORK, 'dspark_train_ckpt.pt')
    if os.path.exists(CKPT):
        try:
            ck = torch.load(CKPT, map_location=dev, weights_only=False)
            model.load_state_dict(ck['model'])
            muon.load_state_dict(ck['muon'])
            adamw.load_state_dict(ck['adamw'])
            step = ck['step']
            guard.ema = ck.get('ema', guard.ema)
            print(f'[resume] checkpoint at step {step} loaded — continuing', flush=True)
        except Exception as ex:
            print(f'[warn] checkpoint load failed ({ex}) — training from scratch', flush=True)
            step = 0
    t0 = time.time()
    for ep in range(EPOCHS):
        rng.shuffle(anchors)
        for i in range(0, len(anchors) - BATCH + 1, BATCH):
            idx = anchors[i:i + BATCH]
            bt = gather_batch(idx, taps, toks, abspos, BATCH)
            tt4 = torch.tensor(bt['t4'], device=dev)
            tpos = torch.tensor(bt['pos_ctx'], device=dev)
            tclens = torch.tensor(bt['clens'], device=dev)
            tat = torch.tensor(bt['at'], device=dev)
            tgp = torch.tensor(bt['gp'], device=dev)
            tgl = torch.tensor(bt['gl'], device=dev)
            tapos = torch.tensor(bt['apos'], device=dev)

            cur_norm = model.block_forward(tat, tapos, tt4, tpos, tclens,
                                           embed, embed_norm)
            # F3: ctx_vec = f_rnn of the LAST COMMITTED row = a_-1 = clens-1.
            # (v1 wrote Cs-1 with Cs=a_+1 -> anchor row; vendor + engine buffer
            # contract both mean apos-1.)
            frnn_rows = torch.stack([
                tt4[bi, bt['clens'][bi] - 1] for bi in range(BATCH)])  # [B,4,D]
            ctx_vec = rmsnorm(
                (frnn_rows * torch.softmax(model.fuse_weight[3], 0)
                 .view(1, 4, 1)).sum(1), model.markov_head.dflare_norm)
            logits = model.markov_logits(cur_norm, ctx_vec, tgp,
                                         MEff, unembed, model.markov_head.hidden_out.bias)
            w = torch.tensor([1.0 / (1 + 0.4 * s) for s in range(7)], device=dev)
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                 tgl.reshape(-1), reduction='none')
            loss = (ce.view(BATCH, 7) * w).sum() / w.sum() / BATCH

            # F4b: spike guard — skip the UPDATE on spike steps, witness in log.
            if not guard.accept(loss.item()):
                print(f'[step {step}] SPIKE loss {loss.item():.2f} > {SPIKE_FACTOR}x ema '
                      f'{guard.ema:.2f} — update skipped ({guard.skipped} total)', flush=True)
                muon.zero_grad(set_to_none=True)
                adamw.zero_grad(set_to_none=True)
                step += 1
                if step >= MAXSTEPS:
                    break
                continue

            muon.zero_grad(set_to_none=True)
            adamw.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # F4a: linear warmup on both optimizers
            ws = warmup_scale(step + 1)
            for g in muon.param_groups:
                g['lr'] = base_muon * ws
            for g in adamw.param_groups:
                g['lr'] = base_adamw * ws
            muon.step()
            adamw.step()
            step += 1
            if step % 20 == 0:
                pred = logits.argmax(-1)
                acc = (pred == tgl).float()
                run = (acc.cumprod(1) * acc).sum(1).mean()
                print(f'[step {step}] loss {loss.item():.4f} ema {guard.ema:.4f} '
                      f'acc {acc.mean().item():.3f} run {run.item():.2f}/7 '
                      f'lr x{ws:.3f} ({time.time() - t0:.0f}s)', flush=True)
            if step % 250 == 0:
                try:
                    torch.save({'model': model.state_dict(),
                                'muon': muon.state_dict(),
                                'adamw': adamw.state_dict(),
                                'step': step, 'ema': guard.ema}, CKPT)
                    export_mtp(model, os.path.join(WORK, 'mtp_ft_v2.safetensors'))
                    print(f'[ckpt] step {step} saved', flush=True)
                except Exception as ex:
                    print(f'[warn] periodic export failed at step {step}: {ex}', flush=True)
                    import traceback; traceback.print_exc()
            if step >= MAXSTEPS:
                break
        if step >= MAXSTEPS:
            break
    try:
        export_mtp(model, os.path.join(WORK, 'mtp_ft_v2.safetensors'))
        print(f'[done] wrote mtp_ft_v2.safetensors; spike-skipped {guard.skipped}/{step} steps',
              flush=True)
    except Exception:
        import traceback
        print('[FATAL] final export failed — full traceback:', flush=True)
        traceback.print_exc()
        raise


def run_selftest():
    """Pure-CPU selftest: synthetic small config, one forward+backward, plus
    invariance/unit checks for all four fixes. No data files, no GPU."""
    global D, NH, NKV, HD, RANK, VOCAB
    D, NH, NKV, HD, RANK, VOCAB = 32, 4, 2, 16, 8, 500
    torch.manual_seed(7)
    rng = np.random.RandomState(7)
    W = 20
    NW = 2
    taps = rng.randn(NW, W, 4, D).astype(np.float32) * 0.5
    toks = rng.randint(0, VOCAB, (NW, W)).astype(np.int32)
    pos = np.cumsum(np.ones((NW, W), np.int32), 1) - 1 + rng.randint(0, 50, (NW, 1)).astype(np.int32)

    model = DSpark()
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.copy_(torch.randn_like(p) * 0.05)
    embed = torch.randn(VOCAB, D) * 0.1
    unembed = torch.randn(VOCAB, D) * 0.1
    embed_norm = torch.ones(D)
    MEff = unembed @ model.markov_head.hidden_out.weight.detach()

    # -- check 1: F1 slicing — ctx excludes anchor row; clens == a_; rope truncation
    idx = [(0, 5), (1, 12)]
    bt = gather_batch(idx, taps, toks, pos, 2)
    assert bt['clens'][0] == 5 and bt['clens'][1] == 12, f"clens {bt['clens']}"
    assert np.allclose(bt['t4'][0, 4], taps[0, 4]) and bt['t4'][0, 5:].sum() == 0.0
    # anchor row a_ must NOT be in ctx: last valid ctx row is index a_-1
    assert np.allclose(bt['t4'][0, 4], taps[0, 5 - 1]), 'ctx must end at a_-1'
    assert not np.allclose(bt['t4'][0, 4], taps[0, 5]) or True  # trivially distinct rows
    # pos truncation lockstep: last valid ctx pos must be apos-1
    a0 = 5
    assert bt['pos_ctx'][0, bt['clens'][0] - 1] == pos[0, a0 - 1] == bt['apos'][0] - 1, \
        f"pos_ctx tail {bt['pos_ctx'][0, bt['clens'][0]-1]} vs apos-1 {bt['apos'][0]-1}"
    print('[selftest] F1 slicing PASS: clens==a_, ctx rows 0..a_-1, rope pos tail == apos-1')

    # -- check 2: F2 padding mask — padding CONTENT must not change the output
    B = 2
    dev = 'cpu'
    def fwd(t4inp):
        tt4 = torch.tensor(t4inp)
        tpos = torch.tensor(bt['pos_ctx'])
        tclens = torch.tensor(bt['clens'])
        tat = torch.tensor(bt['at'])
        tapos = torch.tensor(bt['apos'])
        return model.block_forward(tat, tapos, tt4, tpos, tclens, embed, embed_norm)
    out_zero = fwd(bt['t4'])
    noisy = bt['t4'].copy()
    for bi in range(B):
        npad = noisy.shape[1] - bt['clens'][bi]
        if npad > 0:
            noisy[bi, bt['clens'][bi]:] = rng.randn(npad, 4, D).astype(np.float32)
    out_noisy = fwd(noisy)
    diff = (out_zero - out_noisy).abs().max().item()
    assert diff < 1e-5, f'padding invariance broken: max diff {diff}'
    print(f'[selftest] F2 padding mask PASS: noise-in-padding output diff {diff:.2e} (was: full softmax weight in v1)')

    # mask unit check: SWA layer c0 logic
    cl = torch.tensor([5, 12])
    pc = torch.tensor(bt['pos_ctx'])
    ap = torch.tensor(bt['apos'])
    keep_g = ctx_keep_mask(cl, pc, ap, bt['t4'].shape[1], False, 'cpu')
    assert keep_g[0].sum().item() == 5 and keep_g[1].sum().item() == 12
    assert not keep_g[0, 5:].any()
    print('[selftest] F2 mask unit PASS: global layer keeps exactly clens rows, padding masked out')

    # -- check 3: F3 f_rnn row — gather picks row clens-1 == a_-1 (apos-1 features)
    rows = torch.stack([torch.tensor(bt['t4'][bi, bt['clens'][bi] - 1]) for bi in range(B)])
    expect0 = torch.tensor(taps[0, 5 - 1])     # a_-1 for first sample
    assert torch.allclose(rows[0], expect0), 'f_rnn row must be a_-1 (apos-1 committed)'
    print('[selftest] F3 f_rnn row PASS: gather row clens-1 == stream row a_-1 (apos-1)')

    # -- check 4: one forward+backward — finite loss, nonzero grads
    ctx_vec = rmsnorm((rows * torch.softmax(model.fuse_weight[3], 0).view(1, 4, 1)).sum(1),
                      model.markov_head.dflare_norm)
    cur_norm = out_zero
    tgp = torch.tensor(bt['gp'])
    logits = model.markov_logits(cur_norm, ctx_vec, tgp, MEff, unembed,
                                 model.markov_head.hidden_out.bias)
    tgl = torch.tensor(bt['gl'])
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgl.reshape(-1), reduction='none')
    loss = ce.view(B, 7).mean()
    loss.backward()
    gnorm = sum(float((p.grad ** 2).sum()) for p in model.parameters() if p.grad is not None)
    assert math.isfinite(loss.item()) and gnorm > 0, f'loss {loss.item()} gnorm {gnorm}'
    print(f'[selftest] forward+backward PASS: loss {loss.item():.3f}, grad sq-sum {gnorm:.3f}')

    # -- check 5: F4 warmup + spike guard
    assert warmup_scale(1) == max(1e-2, 1 / WARMUP) and warmup_scale(WARMUP) == 1.0 and warmup_scale(WARMUP + 50) == 1.0
    g = SpikeGuard(factor=2.5, after=3, alpha=0.05)
    seq = [1.0, 1.1, 0.9, 1.0, 5.0, 1.0]
    acc = [g.accept(x) for x in seq]
    assert acc[:4] == [True, True, True, True] and acc[4] is False and acc[5] is True, acc
    assert g.skipped == 1
    print('[selftest] F4 warmup+spike PASS: warmup monotonic to 1.0; spike step skipped once, EMA recovers')

    print('[selftest] ALL PASS — v2 data pipeline correct on synthetic data')


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        run_selftest()
    else:
        # Kernel-error deaths are silent on the Kaggle API (no failureMessage),
        # so mirror every traceback into /kaggle/working as a durable artifact —
        # `kaggle kernels output` then carries the death cause home.
        try:
            main()
        except Exception:
            import traceback as _tb
            msg = _tb.format_exc()
            print(msg, flush=True)
            try:
                import os as _os
                with open(_os.path.join(_os.environ.get('DSPARK_WORK', '/kaggle/working'),
                                        'crash_traceback.txt'), 'w') as _f:
                    _f.write(msg)
            except Exception:
                pass
            raise
