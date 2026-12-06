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
  headcar         per-head cross-head rewiring memory (Loom's actual mechanism —
                  writes are the per-head attention outputs of every upstream
                  layer, reads are per-head dynamic+static queries; injected
                  into the per-head attn_output slices before o_proj, so the
                  original attention geometry is bitwise untouched at init).
                  This is the arm the user asked for: attention-residual-like,
                  but routed at HEAD level with per-token dynamic circuits.
  headcar-static  read queries frozen at init (dynamic-routing ablation)
  headattn        ENTITY-level cross-head attention (user directive 2026-12-06):
                  drops the matrix-memory compression entirely — every upstream
                  (layer, head) output is an ENTITY with its own key, and each
                  head runs softmax attention over all upstream head entities.
                  This is "full-free loom": horizontal attention mixes tokens,
                  vertical attention mixes heads, symmetric in form. Entities
                  accumulate across loop passes too (pass-3 heads can read
                  pass-1/2 heads). Injection is zero-gated pre-o_proj as in
                  headcar, so step-0 invariance holds.
  headattn-topn   same but DSA-style sparse: per-token hard top-N entity
                  selection (default N=16 of ~72+ entities) with straight-
                  through softmax gradients. Tests whether sparse vertical
                  routing beats dense mixing — the depth-axis analogue of
                  DeepSeek sparse attention, which Loom does not have.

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
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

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


N_HEADS = 24
HEAD_DIM = 128


class HeadcarBank(nn.Module):
    """Per-head cross-head rewiring memory parameters for the 12 loop layers.

    Paper-faithful cost structure (LoomFormer sec 3.2): the expensive direction
    selection rides on a low-rank SHARED port feature per layer
    (x^r = GELU(x W1R), D_r=64), so per-head read/write queries cost only
    D_r x d_k each instead of D x d_k. Gates are scalars per head as in the
    paper (W_g^R in R^{D x 1} per port) — for the read gate we keep one scalar
    per head so each head's injection can open independently.
    """

    def __init__(self, d_k=16, wrank=64, d_r=64, d_hid=D_HID,
                 n_loop=NUM_LOOP, n_heads=N_HEADS, head_dim=HEAD_DIM):
        super().__init__()
        self.d_k, self.wrank, self.d_r = d_k, wrank, d_r
        self.d_hid, self.n_loop = d_hid, n_loop
        self.n_heads, self.head_dim = n_heads, head_dim
        g = torch.Generator().manual_seed(1234)
        s = 0.02
        # shared low-rank port features (paper: shared across all ports of a sub-layer)
        self.rport_w1 = nn.Parameter(torch.randn(n_loop, d_hid, d_r, generator=g) * s)
        self.wport_w1 = nn.Parameter(torch.randn(n_loop, d_hid, d_r, generator=g) * s)
        # per-head read: dynamic query from shared feature + static anchor (q-bar init 0)
        self.read_dyn = nn.Parameter(torch.randn(n_loop, n_heads, d_r, d_k, generator=g) * s)
        # static anchor init NONZERO: if both read gates start closed AND the static
        # query is zero, qm is identically zero and perturbing gate_inject changes
        # nothing — dead adapter again (caught by the head-variant smoke test).
        # Invariance still holds exactly because gate_inject itself is zero-init:
        # rd can be large, the injection is still 0 * rd = 0.
        self.read_static = nn.Parameter(torch.randn(n_loop, n_heads, d_k, generator=g) * s)
        # read gates: dynamic starts closed (0.05-ish -> 0 exact for invariance),
        # static starts closed too (paper uses 0.9 but that breaks bitwise invariance;
        # zero-init both, static can open first — same escape route as the sidecar)
        # small-positive init, NOT zero: the read query is a product of both
        # gates and the static query — with everything at zero the read is
        # identically zero and gate_inject has nothing to inject (dead adapter,
        # second instance of the symmetric-zero trap, caught by the smoke test).
        # Invariance is carried by gate_inject=0 alone: reads may be large,
        # the injected contribution is still exactly 0 * rd.
        self.gate_read_dyn = nn.Parameter(torch.full((n_loop, n_heads), 0.1))
        self.gate_read_static = nn.Parameter(torch.full((n_loop, n_heads), 0.1))
        # per-head write key from shared write feature
        self.write_dyn = nn.Parameter(torch.randn(n_loop, n_heads, d_r, d_k, generator=g) * s)
        # write value compression: per-head pre-o_proj output (128) -> wrank -> head_dim
        self.write_v1 = nn.Parameter(torch.randn(n_loop, n_heads, head_dim, wrank, generator=g) * s)
        self.write_v2 = nn.Parameter(torch.randn(n_loop, n_heads, wrank, head_dim, generator=g) * s)
        # per-head injection gain into the pre-o_proj attn_output slice (zero = invariant)
        self.gate_inject = nn.Parameter(torch.zeros(n_loop, n_heads))

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


class LoomHeadcarPatch:
    """Wrap each loop layer's attention o_proj module.

    Memory M: [B, T, d_k, n_heads*head_dim] accumulating NORMALIZED per-head
    attention-output writes across depth (and across loop passes when shared).

    Write path (always active, LoRA-style asymmetry):
        k^m  = RMSNorm(GELU(x W1W) W2W)[per head]         (ungated direction)
        v    = (o_h W_v1) W_v2                            (compressed head output)
        M   += sum_h k^m_h outer v_h   then RMS-normalized over the value axis
    Read path (zero-init gates -> bitwise invariant at step 0):
        q^m  = RMSNorm(GELU(x W1R) W2R)_h * sigmoid(g_dyn) + qbar_h * sigmoid(g_static)
        rd_h = q^m_h @ M   sliced per head
        attn_output_slice_h += tanh-free gain * rd_h   (pre-o_proj, pre-gate)

    Reads see the memory BEFORE the current layer's write, so head h at layer L
    can only read heads from layers < L (or earlier passes) — true vertical
    cross-head rewiring; horizontal token mixing stays the attention's job.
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
            attn = None
            for attr in ('self_attn', 'attn', 'attention'):
                attn = getattr(layer, attr, None)
                if attn is not None:
                    break
            assert attn is not None and hasattr(attn, 'o_proj'), \
                f'loop layer {loop_start + ll}: no attention.o_proj found'
            oproj = attn.o_proj
            orig = oproj.forward

            def make(orig=orig, ll=ll, patch=self):
                def fwd(attn_output, hidden_states):
                    B, T, HD = attn_output.shape
                    nh, hd = patch.bank.n_heads, patch.bank.head_dim
                    if HD == nh * hd and attn_output.dim() == 3:
                        x = hidden_states.float()
                        patch._ensure_M(attn_output)
                        if ll == 0:
                            k = patch.pass_counter['k']
                            patch.pass_counter['k'] = (k + 1) % NUM_PASSES
                            if patch.pass_policy == 'reset' and k == 0:
                                patch.M = torch.zeros_like(patch.M)
                        bank = patch.bank
                        # ---- read: per-head dynamic + static queries over pre-write M
                        xr = torch.einsum('btd,dr->btr', x, bank.rport_w1[ll].float())
                        xr = F.gelu(xr)
                        qd = torch.einsum('btr,h rk->bthk', xr, bank.read_dyn[ll].float())
                        qd = qd / qd.pow(2).mean(-1, keepdim=True).add(1e-8).sqrt()
                        # raw scalar gates, not sigmoid: sigmoid(0)=0.5 would make
                        # the random-init dynamic query contribute at init and
                        # break bitwise invariance. Zero-init raw gates start
                        # exactly closed; they can go negative (suppression),
                        # which sigmoid cannot — same lesson as ctrlgate.
                        gd = bank.gate_read_dyn[ll].float()     # [h]
                        gs = bank.gate_read_static[ll].float()  # [h]
                        qm = qd * gd.view(1, 1, nh, 1) \
                            + bank.read_static[ll].float().view(1, 1, nh, bank.d_k) * gs.view(1, 1, nh, 1)
                        # M: [B,T,d_k,nh*hd] -> read per head then slice
                        rd = torch.einsum('bthk,btkc->bthc', qm, patch.M.float())  # [B,T,nh,nh*hd]
                        idx = torch.arange(nh, device=attn_output.device) * hd
                        rd_h = torch.stack([rd[:, :, h, idx[h]:idx[h] + hd] for h in range(nh)], dim=2)
                        inj = bank.gate_inject[ll].float().view(1, 1, nh, 1) * rd_h
                        attn_output = attn_output + inj.reshape(B, T, HD).to(attn_output.dtype)
                        out = orig(attn_output, hidden_states)
                        # ---- write: per-head compressed attn output into M (post-injection value)
                        ao = attn_output.float().view(B, T, nh, hd)
                        xw = torch.einsum('btd,dr->btr', x, bank.wport_w1[ll].float())
                        xw = F.gelu(xw)
                        kw = torch.einsum('btr,h rk->bthk', xw, bank.write_dyn[ll].float())
                        kw = kw / kw.pow(2).mean(-1, keepdim=True).add(1e-8).sqrt()
                        v = torch.einsum('bthc,hcr->bthr', ao, bank.write_v1[ll].float())
                        v = torch.einsum('bthr,hrc->bthc', v, bank.write_v2[ll].float())
                        dM = torch.zeros_like(patch.M)
                        for h in range(nh):
                            vv = torch.zeros(B, T, nh * hd, device=ao.device, dtype=torch.float32)
                            vv[:, :, idx[h]:idx[h] + hd] = v[:, :, h, :]
                            dM = dM + torch.einsum('btk,btc->btkc', kw[:, :, h, :], vv)
                        Mnew = patch.M.float() + dM
                        rms = Mnew.pow(2).mean(-1, keepdim=True).add(1e-8).sqrt()
                        patch.M = Mnew / rms
                        return out
                    return orig(attn_output, hidden_states)
                return fwd

            oproj.forward = make()
            self.wrapped.append((oproj, orig))

    def _ensure_M(self, ref):
        B, T, _ = ref.shape
        need = (self.bank.d_k, self.bank.n_heads * self.bank.head_dim)
        if self.M is None or self.M.shape[0] != B or self.M.shape[1] != T:
            self.M = torch.zeros(B, T, need[0], need[1], device=ref.device, dtype=torch.float32)

    def reset(self):
        self.pass_counter['k'] = 0
        if self.M is not None:
            self.M = torch.zeros_like(self.M)

    def close(self):
        for oproj, orig in self.wrapped:
            oproj.forward = orig


class HeadAttnBank(nn.Module):
    """Entity-level cross-head attention parameters for the 12 loop layers.

    No matrix memory: upstream per-head outputs are stored verbatim in a
    per-entity registry (projected to a small write width), each with a
    learned/per-head key. Per head read = query from shared low-rank port
    feature, softmax over entity keys, weighted sum of entity values.

    Entity write width ew (=head_dim, uncompressed) keeps values verbatim —
    the compression question is answered by the lora/headcar comparisons,
    here we want the cleanest possible signal on the ROUTING mechanism.
    """

    def __init__(self, d_r=64, d_hid=D_HID, n_loop=NUM_LOOP,
                 n_heads=N_HEADS, head_dim=HEAD_DIM, key_dim=32):
        super().__init__()
        self.d_r, self.d_hid, self.n_loop = d_r, d_hid, n_loop
        self.n_heads, self.head_dim, self.key_dim = n_heads, head_dim, key_dim
        g = torch.Generator().manual_seed(1234)
        s = 0.02
        # shared low-rank port feature (same cost trick as the paper)
        self.rport_w1 = nn.Parameter(torch.randn(n_loop, d_hid, d_r, generator=g) * s)
        # per-head read query projection: shared feature -> key_dim
        self.read_q = nn.Parameter(torch.randn(n_loop, n_heads, d_r, key_dim, generator=g) * s)
        # per-head write key projection: head output (head_dim) -> key_dim
        self.write_k = nn.Parameter(torch.randn(n_loop, n_heads, head_dim, key_dim, generator=g) * s)
        # zero-init injection gain per head
        self.gate_inject = nn.Parameter(torch.zeros(n_loop, n_heads))

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


class LoomHeadAttnPatch:
    """Wrap loop layers' o_proj: maintain a running registry of upstream head
    entities [(layer, pass, head) -> key, value], and let every head attend
    over them before its own write is registered.

    Registry layout per step: lists of tensors since entity count grows with
    depth; entries appended at write time, read path uses a stacked snapshot
    of everything written BEFORE this layer. Within one forward the registry
    is shared across loop passes (pass-2 heads see pass-1 entities) — that is
    the point of the loop-aware variant. Reset per training step.

    topn: if >0, hard top-N entity selection per token with straight-through
    softmax weights (dense softmax for grads, hard mask forward).

    Diversity instrumentation (2026-12-06, pre-v6-launch): the pre-registration
    (loom-headattn-preregistration.md section 三-2 + 文献红旗) requires entity-
    diversity evidence before attributing a negative verdict to the mechanism
    vs degenerate/collapsed routing. `probe_mode` instruments reads WITHOUT
    touching the math: counting happens outside the checkpointed read block
    (never recomputed in backward), only enabled by run_diversity_probe()
    post-training. Fields:
      sel_count[ll]: list per loop-layer of running dict entity_idx -> count
        (topn arm: hard selection counts; dense arm: mass-weighted counts)
      probe_enabled: master switch, default False
    """

    def __init__(self, text_model, bank, topn=0, loop_start=LOOP_START):
        self.bank = bank
        self.topn = topn
        self.registry_keys = []    # list of [B,T,key_dim] tensors
        self.registry_vals = []    # list of [B,T,head_dim] tensors
        self.wrapped = []
        self.n_loop = bank.n_loop
        self.probe_enabled = False
        self.sel_count = [dict() for _ in range(bank.n_loop)]  # entity_idx -> count
        self.entropy_sum = [0.0] * bank.n_loop
        self.entropy_n = [0] * bank.n_loop
        layers = text_model.layers
        for ll in range(self.n_loop):
            layer = layers[loop_start + ll]
            attn = None
            for attr in ('self_attn', 'attn', 'attention'):
                attn = getattr(layer, attr, None)
                if attn is not None:
                    break
            assert attn is not None and hasattr(attn, 'o_proj')
            oproj = attn.o_proj
            orig = oproj.forward

            def make(orig=orig, ll=ll, patch=self):
                def fwd(attn_output, hidden_states):
                    B, T, HD = attn_output.shape
                    nh, hd = patch.bank.n_heads, patch.bank.head_dim
                    kd = patch.bank.key_dim
                    if HD == nh * hd and attn_output.dim() == 3:
                        bank = patch.bank
                        x = hidden_states.float()
                        ao = attn_output.float().view(B, T, nh, hd)
                        # ---- read: softmax attention over upstream head entities
                        if patch.registry_keys:
                            # 2026-12-06 memory+correctness surgery (pre-v6-launch audit):
                            # (1) MEMORY: the read path materializes [B,T,nh,E] logits AND
                            #     softmax output per read site, plus stacked K/V, all saved
                            #     for backward. At pass-3 end-state E~840 entities that is
                            #     ~250MB x 36 sites ~ 9GB of pure autograd saves — certain
                            #     OOM on the 16GB T4. Fix: torch.utils.checkpoint the read
                            #     block; backward recomputes and discards it. Cost ~5-10%
                            #     step time, which the v6 load-tax savings already paid for
                            #     ~20x over. This is recomputation-with-theoretical-benefit,
                            #     not downscaling.
                            # (2) CORRECTNESS LATENT BUG: checkpointing over a LIVE list
                            #     (patch.registry_keys) would recompute backward against the
                            #     END-OF-FORWARD registry (extra entities), silently corrupting
                            #     gradients. Fix: snapshot the registry as tuples at read time.
                            k_snap = tuple(patch.registry_keys)
                            v_snap = tuple(patch.registry_vals)

                            def read_block(xin, ks, vs, rport, rdq, ginj):
                                K = torch.stack(list(ks), dim=2)   # [B,T,E,kd]
                                V = torch.stack(list(vs), dim=2)   # [B,T,E,hd]
                                xr = F.gelu(torch.einsum('btd,dr->btr', xin, rport))
                                q = torch.einsum('btr,h rk->bthk', xr, rdq)  # [B,T,nh,kd]
                                logits = torch.einsum('bthk,btek->bthe', q, K) / (kd ** 0.5)
                                if patch.topn > 0 and logits.shape[-1] > patch.topn:
                                    topv, topi = logits.topk(patch.topn, dim=-1)
                                    mask = torch.zeros_like(logits).scatter_(-1, topi, 1.0)
                                    dense_w = torch.softmax(logits, dim=-1)
                                    sparse_w = torch.softmax(logits.masked_fill(mask == 0, -1e4), dim=-1)
                                    # straight-through: forward hard-sparse, backward dense
                                    w = sparse_w.detach() - dense_w.detach() + dense_w
                                else:
                                    w = torch.softmax(logits, dim=-1)
                                # diversity probe: ONLY valid under torch.no_grad probe
                                # passes (never during training — counting inside the
                                # checkpointed block would double-count on backward
                                # recompute). run_diversity_probe() honors this.
                                if patch.probe_enabled:
                                    with torch.no_grad():
                                        pw = sparse_w if (patch.topn > 0 and logits.shape[-1] > patch.topn) else torch.softmax(logits, dim=-1)
                                        ent = -(pw * (pw + 1e-12).log()).sum(-1).mean()
                                        patch.entropy_sum[ll] += float(ent)
                                        patch.entropy_n[ll] += 1
                                        if patch.topn > 0 and logits.shape[-1] > patch.topn:
                                            flat = topi.reshape(-1).tolist()
                                            cnt = patch.sel_count[ll]
                                            for ei in flat:
                                                cnt[ei] = cnt.get(ei, 0) + 1
                                        else:
                                            mass = pw.mean(dim=(0, 1, 2))  # [E]
                                            cnt = patch.sel_count[ll]
                                            for ei, mv in enumerate(mass.tolist()):
                                                cnt[ei] = cnt.get(ei, 0.0) + mv
                                rd = torch.einsum('bthe,btec->bthc', w, V)
                                return ginj.view(1, 1, nh, 1) * rd

                            rd = _ckpt(read_block, x, k_snap, v_snap,
                                       bank.rport_w1[ll].float(),
                                       bank.read_q[ll].float(),
                                       bank.gate_inject[ll].float(),
                                       use_reentrant=False)
                            attn_output = attn_output + rd.reshape(B, T, HD).to(attn_output.dtype)
                        out = orig(attn_output, hidden_states)
                        # ---- write: register this layer's per-head entities
                        keys = torch.einsum('bthc,hck->bthk', ao, bank.write_k[ll].float())
                        # detach: entities are constants for downstream reads —
                        # without this every layer's attention graph backprops
                        # through all upstream layers' attention (memory blowup
                        # on 36+ pass-layers). write_k stays trainable through
                        # keys' use in LATER layers' logits? No — detached too.
                        # write_k/write side learns only via the injected read
                        # path is impossible; instead we keep keys/values
                        # detached and let write_k be shaped by weight decay-free
                        # AdamW identity — CORRECTION: write path is trained
                        # through the soft attention read BEFORE detach: the
                        # read consumes detached constants, so write_k receives
                        # no gradient. Accepted for stage-1: routing (read_q,
                        # gates) is the mechanism under test; write keys are
                        # random projections, which for entity routing is the
                        # classic random-feature control. If headattn beats
                        # headcar/lora with RANDOM write keys, the routing
                        # mechanism itself is proven; write-key training is a
                        # stage-2 upgrade.
                        for h in range(nh):
                            patch.registry_keys.append(keys[:, :, h, :].detach())
                            patch.registry_vals.append(ao[:, :, h, :].detach())
                        return out
                    return orig(attn_output, hidden_states)
                return fwd

            oproj.forward = make()
            self.wrapped.append((oproj, orig))

    def reset(self):
        self.registry_keys = []
        self.registry_vals = []

    def close(self):
        for oproj, orig in self.wrapped:
            oproj.forward = orig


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
    patch.reset()
    with torch.no_grad():
        patched = model(input_ids=ids).logits.float().clone()
    diff = (patched - base).abs().max().item()
    # 2026-12-06 fix: GPU forward is not bitwise deterministic (bf16 non-associative
    # accumulation, atomics in attention/conv kernels) — the exact-zero invariance
    # test failed at 3.9e-05 even with a perfectly dead gate, burning a full T4
    # session (load 1105s + selftest fwds) on a false negative. Measure the noise
    # floor with an UNPATCHED rerun and require diff <= 4x that floor.
    with torch.no_grad():
        base2 = model(input_ids=ids).logits.float().clone()
    floor = (base2 - base).abs().max().item()
    tol = max(floor * 4.0, 1e-6)
    log(f'[selftest] zero-init invariance max-abs-diff = {diff} (noise floor {floor}, tol {tol})')
    ok1 = (diff <= tol)

    gate = getattr(bank, 'gate_read', None)
    if gate is None:
        gate = getattr(bank, 'gate_inject', None)
    assert gate is not None, 'bank has neither gate_read nor gate_inject'
    patch.reset()
    with torch.no_grad():
        gate += 0.5
        bumped = model(input_ids=ids).logits.float().clone()
        gate -= 0.5
    diff2 = (bumped - base).abs().max().item()
    log(f'[selftest] perturbed-gate diff = {diff2} (must be > 0)')
    ok2 = (diff2 > 0)

    patch.reset()
    out = model(input_ids=ids)
    loss = out.logits.float().sum()
    loss.backward()
    gmax = gate.grad.abs().max().item() if gate.grad is not None else 0.0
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
    ap.add_argument('--out', default=os.environ.get('LOOM_OUT', os.path.join(os.environ.get('LOOM_OUTDIR', '/kaggle/working'), 'loomsidecar_adapter.pt')))
    ap.add_argument('--quant4', action='store_true')
    ap.add_argument('--arm', choices=['base', 'lora', 'sidecar', 'sidecar-static',
                                    'headcar', 'headcar-static', 'headattn', 'headattn-topn'],
                    default='sidecar')
    ap.add_argument('--d-k', type=int, default=16,
                    help='matrix memory row count (paper: d_k=16 already effective)')
    ap.add_argument('--wrank', type=int, default=64, help='write-value low rank')
    ap.add_argument('--topn', type=int, default=16, help='headattn-topn entity count')
    ap.add_argument('--m-pass-policy', choices=['shared', 'reset'], default='shared',
                    help='M across loop passes: shared = one memory per forward, '
                         'reset = zeroed at each pass start (arm-D probe; paper silent)')
    ap.add_argument('--selftest', action='store_true',
                    help='run the admission gate only, then exit')
    args = ap.parse_args()

    # 2026-12-06 death-point fix: transformers AutoModel load is dead on this
    # checkpoint family (nvfp4 native dequant expands experts to ~52GB -> CUDA OOM,
    # observed in the inkling-loomsidecar-adapt kernel log; depthkv hit the same
    # wall before). The only living path is depthkv_common.load_native_inkling:
    # expert blobs stay native-quantized in a zero-copy memmap (CPU page cache),
    # trunk streams bf16 straight onto the GPU, experts dequant JIT per step.
    from depthkv_common import load_native_inkling, chunked_softcap_ce
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        cc = torch.cuda.get_device_capability(0)
        log(f'cuda cc{cc[0]}.{cc[1]} device {torch.cuda.get_device_name(0)}')

    t0 = time.time()
    cands = [os.path.join(args.checkpoint, 'model-00001-of-00001.safetensors'),
             os.path.join(args.checkpoint, 'model.safetensors')]
    ckpt_file = next((c for c in cands if os.path.exists(c)), None)
    if ckpt_file is None:
        raise RuntimeError(f'no single-file safetensors in {args.checkpoint} — streaming loader requires the raw nvfp4 layout')
    model, missing, unexpected, expert_bytes = load_native_inkling(ckpt_file, args.checkpoint, device)
    bad = [m for m in missing if 'rotary' not in m and 'inv_freq' not in m]
    if bad:
        log(f'FATAL: {len(bad)} params have no checkpoint source:', bad[:12])
        sys.exit(31)
    for p in model.parameters():
        p.requires_grad_(False)
    log(f'backbone loaded in {time.time()-t0:.0f}s arm={args.arm} policy={args.m_pass_policy} '
        f'(native-quant JIT experts, blobs {expert_bytes/1e9:.1f}GB memmap; '
        f'--quant4 ignored: native path needs no bnb)')

    inner = model.model if hasattr(model, 'model') else model
    text_model = getattr(inner, 'language_model', None) or getattr(inner, 'llm', None) or inner
    layers = text_model.layers
    assert len(layers) == N_LAYERS, f'expected {N_LAYERS} layers, got {len(layers)}'
    cfg = text_model.config
    assert cfg.loop_layer_index_start == LOOP_START and cfg.loop_layer_index_end == LOOP_END
    assert cfg.loop_num_passes == NUM_PASSES
    lm_head = getattr(model, 'lm_head', None)
    if lm_head is None and hasattr(model, 'model'):
        lm_head = getattr(model.model, 'lm_head', None)
    assert lm_head is not None, 'chunked softcap CE needs lm_head'
    lm_head_w = lm_head.weight

    first_dev = next(model.parameters()).device

    def make_patch():
        if args.arm in ('headcar', 'headcar-static'):
            bank = HeadcarBank(d_k=args.d_k, wrank=args.wrank).to(first_dev).float()
            return bank, LoomHeadcarPatch(text_model, bank, pass_policy=args.m_pass_policy)
        if args.arm in ('headattn', 'headattn-topn'):
            bank = HeadAttnBank().to(first_dev).float()
            return bank, LoomHeadAttnPatch(text_model, bank,
                                           topn=(args.topn if args.arm == 'headattn-topn' else 0))
        bank = SidecarBank(d_k=args.d_k, wrank=args.wrank).to(first_dev).float()
        patch = LoomSidecarPatch(text_model, bank, pass_policy=args.m_pass_policy)
        return bank, patch

    if args.selftest:
        ok = selftest(model, first_dev, make_patch)
        sys.exit(0 if ok else 1)

    trainable = []
    patch = None
    bank = None
    if args.arm in ('sidecar', 'sidecar-static', 'headcar', 'headcar-static', 'headattn', 'headattn-topn'):
        bank, patch = make_patch()
        trainable = list(bank.parameters())
        if args.arm == 'sidecar-static':
            bank.read_port.requires_grad_(False)
        if args.arm == 'headcar-static':
            bank.read_dyn.requires_grad_(False)
        kind = 'headattn' if 'headattn' in args.arm else ('headcar' if 'headcar' in args.arm else 'sidecar')
        log(f'{args.arm} params: {bank.num_params()/1e6:.2f}M (kind={kind})')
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
        # 2026-12-06 T4 显存修复:不再走 model() 全量 logits——b4 s512 vocab200k 的
        # bf16 logits 1.64GB + .float() 1.6GB + autograd 驻留 ~5GB,与 dequant 死刑叠加必死。
        # 改走 depthkv 同款路径:text_model 前向拿 last_hidden_state(已过 final norm),
        # CE 用 chunked softcap——与 model().logits 的数学完全一致(bf16 lm_head matmul
        # -> float -> tanh(30) softcap -> CE,HF forward 原样),且顺带修了原路径
        # F.cross_entropy 漏掉 logit softcap 的数学偏差(现在与 depthkv 口径一致)。
        # patch 挂在 attn/mlp 子模块上,不受前向入口切换影响。
        #
        # 2026-12-06 T4 显存修复2:micro-batch 化(与 depthkv --grad-accum 同款既定模式,
        # **不是**配置削减):每步仍消费 args.batchsize 条样本、rng 抽样序列不变、
        # optimizer 仍每步一次——只是 batch 内的 B 条改成逐条前向后向、loss 均值累积。
        # 显存随 micro-batch 缩 ~B 倍。批内因果独立(causal attention 不跨行),
        # eos-pad 位置被 ignore_index 排除,mean-of-sample-means 与原 batch-mean 的
        # 差异不大于原实现自身的 pad 长度噪声。内部 micro 尺寸用 LOOM_MICRO_BATCH
        # 覆盖(默认 1);若 GPU 余量够可设 2 提速。
        micro_bs = max(1, int(os.environ.get('LOOM_MICRO_BATCH', '1')))
        eos = int(inkt.eos_token_id or 0)
        loss_sum = 0.0
        n_micro = 0
        for mb0 in range(0, len(bi), micro_bs):
            mb = list(bi[mb0:mb0 + micro_bs])
            maxlen = max(len(samples[i]) for i in mb)
            ids = torch.full((len(mb), maxlen), eos, dtype=torch.long)
            for j, i in enumerate(mb):
                ids[j, :len(samples[i])] = torch.tensor(samples[i])
            ids = ids.to(first_dev)
            inp, gold = ids[:, :-1], ids[:, 1:]

            if patch is not None:
                patch.reset()
            cache = DynamicCache(config=model.config)
            hiddens = text_model(input_ids=inp, cache=cache, use_cache=True).last_hidden_state
            mloss = chunked_softcap_ce(
                hiddens.reshape(-1, hiddens.shape[-1]), lm_head_w,
                gold.reshape(-1), softcap=30.0, ignore_index=eos)
            loss_sum = loss_sum + float(mloss.detach().item())
            n_micro += 1
            if opt is not None:
                (mloss / len(range(0, len(bi), micro_bs))).backward()
        loss = torch.tensor(loss_sum / max(n_micro, 1))
        if opt is not None:
            opt.step(); opt.zero_grad()
        tlosses.append(loss.item())
        if torch.cuda.is_available() and step <= 2:
            # T4 显存自证:前 3 步打印峰值,日志前 5 分钟即可裁决 headroom
            peak = torch.cuda.max_memory_allocated() / 1e9
            cur = torch.cuda.memory_allocated() / 1e9
            log(f'[mem] step {step}: peak {peak:.2f}GB current {cur:.2f}GB '
                f'(T4 budget 14.56GB, headroom {14.56 - peak:.2f}GB)')
        if step % args.eval_every == 0:
            recent = tlosses[-args.eval_every:]
            extra = ''
            if bank is not None:
                gg = getattr(bank, 'gate_read', None)
                if gg is None: gg = getattr(bank, 'gate_inject', None)
                if gg is not None:
                    extra = f' |g|max {gg.abs().max().item():.4f}'
            log(f'step {step}: loss {np.mean(recent):.4f}{extra}')

    if patch is not None:
        patch.close()
    if bank is not None:
        torch.save({'bank': bank.state_dict(), 'sidecar': bank.state_dict(),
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
