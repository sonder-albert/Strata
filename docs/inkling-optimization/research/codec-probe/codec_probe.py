"""LLA codec-fitting probe harness (2026-12-13). Fire-gated, do-not-run-locally:
requires the native Inkling checkpoint mount + GPU. Local CPU smoke covers
codec numerics only (codec_arms.py); this file is validated by import-check
and the v0 passthrough anti-vacuity gate on first fire.

Protocol (pre-registered in lla-codec-probe-design.md):
  phase A: per sequence, clean 3-pass forward, capture depth_store K/V per
           (pass, loop_layer); teacher-forced reference argmax stream.
  phase B: calibration seqs 0..31 feed DeltaCovCalib per (layer, pass>=1).
  phase C: eval seqs 32..63 re-run with compressed writer-side depth K/V
           injection per arm; metrics = first-128-token exact-match rate vs
           reference + teacher-forced NLL shift.
Anti-vacuity: v0 arm must reproduce reference 100% — else whole round vacuous.
"""
import json, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from codec_arms import ARMS, DeltaCovCalib, rowwise_cosine

LOOP_START, LOOP_END, NUM_LOOP = 6, 18, 12
NUM_PASSES = 3
RANK = 16
N_CALIB, N_EVAL = 32, 32
SEQ_LEN = 1024
EVAL_TOKENS = 128  # exact-match window (pre-registered)


class CodecPatch:
    """Writer-side depth-KV compression patch.

    Reuses the depthkv firing-count protocol (loop layers fire NUM_PASSES times
    per forward; firing k of layer ll belongs to pass k%NUM_PASSES). Differences
    from DepthKVPatch: we do NOT inject cross-pass depth attention — this probe
    measures compression of the pass-delta channel itself by substituting the
    writer-side k/v that pass>=1 attention reads. Implementation approach:
    capture-only forwards (phase A) give exact reference tensors; arm
    evaluation compresses captured tensors offline and measures both
    statistical fidelity (rel_err/cosine per tensor) and — for the system-level
    metric — re-runs with a hooked attention that reads codec-reconstructed
    depth keys instead of exact ones.

    NOTE on scope honesty: the full system-level rerun requires the merge_depth
    reader path from DepthKVPatch. The probe kernel assembles that wiring at
    kernel-build time from depthkv_common.py (same repo payload family); this
    module exposes the capture/compress/measure core shared by both phases.
    """

    def __init__(self, rank=RANK):
        self.rank = rank
        self.captured = {}   # (pass, ll) -> (k, v) fp32 cpu
        self.calib = {}      # (pass, ll) -> DeltaCovCalib (V channel only)
        self.ctx = {}        # (pass, ll) -> codec ctx after finalize
        self.rows = 0

    # ---- phase A: capture ----
    def capture(self, pass_idx, ll, k, v):
        key = (pass_idx, ll)
        self.captured[key] = (k.detach().float().cpu(), v.detach().float().cpu())
        if pass_idx >= 1:
            base = self.captured.get((0, ll))
            if base is not None and key not in self.calib:
                self.calib[key] = DeltaCovCalib(v.shape[-1])

    def feed_calib(self):
        """after capturing a calibration sequence: update covariances from deltas."""
        fed = 0
        for (p, ll), cal in self.calib.items():
            base = self.captured.get((0, ll))
            cur = self.captured.get((p, ll))
            if base is None or cur is None:
                continue
            # delta rows: mean over batch & kv-head dims -> [T, C] rows
            vb = base[1].mean(dim=(0, 1)) if base[1].dim() == 4 else base[1].squeeze(0).mean(0)
            vc = cur[1].mean(dim=(0, 1)) if cur[1].dim() == 4 else cur[1].squeeze(0).mean(0)
            cal.update((vc - vb).float())
            fed += 1
        self.rows += fed
        return fed

    def finalize_calib(self):
        out = {}
        for key, cal in self.calib.items():
            self.ctx[key] = cal.finalize(self.rank)
            out[str(key)] = {'explained': round(self.ctx[key]['explained'], 4),
                             'n_rows': self.ctx[key]['n_rows']}
        return out

    # ---- phase B/C: compression fidelity (statistical level) ----
    def measure_arm(self, arm_name, pass_idx, ll):
        """compress the captured (pass,ll) V-delta with arm codec; return fidelity stats."""
        fn, _ = ARMS[arm_name]
        base = self.captured[(0, ll)][1].float()
        cur = self.captured[(pass_idx, ll)][1].float()
        ctx = self.ctx.get((pass_idx, ll), {})
        # broadcast ctx tensors to capture shape expectations: codecs operate rowwise on
        # last dim, proj is [C, r]; mean over leading dims only for ctx construction.
        vhat = fn(base, cur, ctx)
        err = (vhat - cur)
        rel = float(err.norm() / cur.norm().clamp_min(1e-9))
        cos = rowwise_cosine(vhat.reshape(-1, vhat.shape[-1]), cur.reshape(-1, cur.shape[-1]))
        return {'rel_err': round(rel, 5), 'row_cos': round(cos, 5)}

    def sweep(self, arms=None, passes=(1, 2)):
        """statistical-level sweep over all captured (pass,ll): the cheap-first evidence.
        System-level token-match gate runs only for arms passing statistical screens."""
        arms = arms or list(ARMS)
        report = {}
        for arm in arms:
            rows = []
            for p in passes:
                for ll in range(NUM_LOOP):
                    if (p, ll) not in self.captured or (0, ll) not in self.captured:
                        continue
                    try:
                        rows.append({'pass': p, 'layer': ll, **self.measure_arm(arm, p, ll)})
                    except Exception as e:
                        rows.append({'pass': p, 'layer': ll, 'error': str(e)[:100]})
            if rows:
                rels = [r['rel_err'] for r in rows if 'rel_err' in r]
                coss = [r['row_cos'] for r in rows if 'row_cos' in r]
                report[arm] = {
                    'rel_err_mean': round(sum(rels) / len(rels), 5) if rels else None,
                    'row_cos_mean': round(sum(coss) / len(coss), 5) if coss else None,
                    'n_tensors': len(rows),
                    'per_tensor': rows,
                }
        return report


def statistical_verdict(report):
    """pre-registered screening ladder: which arms advance to system-level eval."""
    out = {}
    for arm, r in report.items():
        if arm == 'v0_passthrough':
            rel = r.get('rel_err_mean')
            ok = rel is not None and rel < 1e-6
            out[arm] = 'control-exact' if ok else 'VACUOUS-FAIL'
            continue
        cos = r.get('row_cos_mean') or 0
        rel = r.get('rel_err_mean') or 1
        if cos > 0.995 and rel < 0.05:
            out[arm] = 'ADVANCE (statistical free-win candidate)'
        elif cos > 0.95 and rel < 0.2:
            out[arm] = 'ADVANCE (trainable-zone candidate)'
        else:
            out[arm] = 'SCREEN-OUT'
    return out


# =====================================================================
# System-level hook injection (2026-12-13, closes the last pre-fire gap
# named in this module's docstring: the pass-conditional KV substitution
# wiring at the attention assembly point).
# =====================================================================

def prepare_ctx(ctx, device):
    """move codec ctx tensors (proj/mean_delta, fp32 cpu from calibration)
    onto the forward device once. Codecs upcast rows to fp32 internally,
    so fp32 proj on-device is the correct pairing."""
    if not ctx:
        return ctx
    out = dict(ctx)
    for k in ('proj', 'mean_delta'):
        if k in out and torch.is_tensor(out[k]):
            out[k] = out[k].to(device)
    return out


class CodecSystemPatch:
    """Writer-side pass-delta V-codec injection, forward-only.

    Injection point: v_proj output of the 12 loop layers, BEFORE cache.update
    and before attention reads it — chosen over DepthKVPatch's full attention
    rewrite because the codec only substitutes tensors, never changes the
    attention math. Wrapping v_proj means:

      - pass 0 (pass_idx==0): capture exact v (detached) as the codec base,
        return output bitwise-unmodified -> entire pass-1 behavior is the
        HF-native path. K channel is never touched (V-first arm ladder per
        lla-codec-probe-design.md; K investment deferred until V verdicts).
      - pass 1/2: v_hat = codec(v_base, v_cur, ctx) replaces the projection
        output. With the v0 passthrough arm v_hat IS v_cur (same tensor
        object returned), so the control arm is bitwise-exact by construction,
        which is what the anti-vacuity gate measures end-to-end.

    Firing protocol identical to DepthKVPatch: loop layers fire NUM_PASSES
    times per forward, firing k of layer ll belongs to pass k % NUM_PASSES.
    CALLER MUST reset() before every independent forward (sequence) — same
    firing-counter discipline as ctrlgate/depthkv (known footgun).

    Modes:
      active=False  -> pure capture (phase A/B): pass 1/2 v captured raw,
                       no codec substitution. Baseline reference runs AND
                       calibration material come from this mode.
      active=True   -> injection (phase C): pass 1/2 v replaced by arm codec.

    Memory discipline: captures are small per-sequence transients
    ([B,KV,T,C] fp32 cpu per layer-pass ~4MB at seq1024 bs1); they are
    dropped on reset(). Nothing accumulates across sequences except the
    streaming covariance calibrators.
    """

    def __init__(self, text_model, arm='v0_passthrough', active=False, ctx_map=None):
        self.arm = arm
        self.active = active
        self.fn = ARMS[arm][0]
        self.ctx_map = ctx_map or {}          # (pass, ll) -> ctx dict (prepared on device lazily)
        self.wrapped = []                     # (v_proj_module_owner, attn, orig_vproj, counter)
        self.base_store = {}                  # ll -> v pass-0 capture [B,KV,T,C] cpu fp32
        self.raw_store = {}                   # (pass, ll) -> raw v capture (active=False mode)
        self.fidelity = {}                    # (pass, ll) -> {'rel_err','row_cos'} injection fidelity
        self._ctx_dev = {}

        layers = text_model.layers
        assert len(layers) >= LOOP_END, f'expected >= {LOOP_END} layers, got {len(layers)}'
        for ll in range(NUM_LOOP):
            attn = layers[LOOP_START + ll].self_attn
            orig_vproj = attn.v_proj
            counter = {'k': 0}

            def make(attn=attn, orig=orig_vproj, counter=counter, ll=ll):
                patch = self

                def wrapped_vproj(*args, **kwargs):
                    v = orig(*args, **kwargs)
                    pass_idx = counter['k'] % NUM_PASSES
                    counter['k'] += 1
                    if pass_idx == 0:
                        # anchor capture, never compress pass 1
                        patch.base_store[ll] = v.detach().float().cpu()
                        return v
                    if not patch.active:
                        patch.raw_store[(pass_idx, ll)] = v.detach().float().cpu()
                        return v
                    base = patch.base_store.get(ll)
                    if base is None:
                        # firing misalignment guard: better crash loud than silent passthrough
                        raise RuntimeError(f'codec injection without pass-0 base at ll={ll}')
                    key = (pass_idx, ll)
                    ctx = patch._ctx_dev.get(key)
                    if ctx is None and key in patch.ctx_map:
                        ctx = prepare_ctx(patch.ctx_map[key], v.device)
                        patch._ctx_dev[key] = ctx
                    vhat = patch.fn(base.to(v.device), v, ctx or {})
                    # injection fidelity witness (cheap: both tensors already materialized)
                    err = (vhat.float() - v.float())
                    rel = float(err.norm() / v.float().norm().clamp_min(1e-9))
                    cos = rowwise_cosine(vhat.reshape(-1, vhat.shape[-1]).float(),
                                         v.reshape(-1, v.shape[-1]).float())
                    patch.fidelity[key] = {'rel_err': round(rel, 5), 'row_cos': round(cos, 5)}
                    return vhat.to(v.dtype)

                return wrapped_vproj

            attn.v_proj = make()
            self.wrapped.append((attn, orig_vproj, counter))

    def reset(self):
        """per-sequence: zero firing counters, drop transient captures.
        fidelity records accumulate across the round (they are tiny scalars)
        and are harvested at the end; ctx cache persists (device-fixed)."""
        for _, _, c in self.wrapped:
            c['k'] = 0
        self.base_store = {}
        self.raw_store = {}

    def close(self):
        for attn, orig, _ in self.wrapped:
            attn.v_proj = orig

    # ---- calibration bridge: feed DeltaCovCalib from raw_store captures ----
    def feed_calib(self, calib):
        """calib: dict[(pass,ll)] -> DeltaCovCalib (created externally per key).
        Updates covariances from this sequence's raw captures. Returns rows fed."""
        fed = 0
        for (p, ll), vc in list(self.raw_store.items()):
            base = self.base_store.get(ll)  # NOTE: base_store is dropped per-reset;
            # callers must feed BEFORE reset() — documented kernel-side contract.
            if base is None:
                continue
            vb = base.float()
            vcc = vc.float()
            delta = (vcc - vb)
            # rows over token positions: mean over batch & kv-head dims -> [T, C]
            if delta.dim() == 4:
                rows = delta.mean(dim=(0, 1))
            else:
                rows = delta.squeeze(0).mean(0)
            calib[(p, ll)].update(rows)
            fed += rows.shape[0]
        return fed


def codec_system_selftest():
    """CPU synthetic selftest — validates the injection mechanics without a GPU
    or the real checkpoint. Anti-vacuity logic, not model numerics:
      1. v0 control arm must be bitwise-identical to the unpatched path;
      2. compressing arms (v1 int8) must actually change the output (non-vacuous)
         while staying close (rel_err small);
      3. firing counters align passes correctly across reset();
      4. pass-0 output is NEVER modified regardless of arm.
    """
    torch.manual_seed(0)
    B, KV, T, C = 1, 2, 16, 64
    # NOTE: each firing gets its OWN input — in the real loop the hidden states
    # differ per pass, which is exactly what makes pass-delta nonzero. Feeding
    # the same input to all firings would make delta identically zero and every
    # codec vacuously lossless (selftest vacuity caught on first run).
    xs = [torch.randn(B, KV, T, C) for _ in range(NUM_PASSES)]

    class FakeVProj(torch.nn.Module):
        def __init__(self, seed):
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self.w = torch.randn(C, C, generator=g)
        def forward(self, x, **kw):
            return x @ self.w

    class FakeAttn:
        def __init__(self, seed):
            self.v_proj = FakeVProj(seed)

    class FakeLayer:
        def __init__(self, seed):
            self.self_attn = FakeAttn(seed)

    class FakeText:
        def __init__(self):
            # LOOP_START..LOOP_END must exist; fill non-loop layers with dummies
            self.layers = [FakeLayer(1000 + i) for i in range(LOOP_END)]

    text = FakeText()
    x = torch.randn(B, KV, T, C)

    # --- unpatched reference: 3 firings per layer ---
    ref = {}
    for ll in range(NUM_LOOP):
        vp = text.layers[LOOP_START + ll].self_attn.v_proj
        ref[ll] = [vp(xs[f]) for f in range(NUM_PASSES)]

    # --- v0 control arm ---
    patch = CodecSystemPatch(text, arm='v0_passthrough', active=True)
    patch.reset()
    for ll in range(NUM_LOOP):
        attn = text.layers[LOOP_START + ll].self_attn
        outs = [attn.v_proj(xs[f]) for f in range(NUM_PASSES)]
        assert torch.equal(outs[0], ref[ll][0]), f'pass-0 modified at ll={ll}'
        assert torch.equal(outs[1], ref[ll][1]), f'v0 pass-1 not bitwise at ll={ll}'
        assert torch.equal(outs[2], ref[ll][2]), f'v0 pass-2 not bitwise at ll={ll}'
    patch.close()

    # --- v1 int8 arm: must deviate but stay close ---
    patch = CodecSystemPatch(text, arm='v1_delta_int8', active=True)
    patch.reset()
    deviated, close = 0, 0
    for ll in range(NUM_LOOP):
        attn = text.layers[LOOP_START + ll].self_attn
        outs = [attn.v_proj(xs[f]) for f in range(NUM_PASSES)]
        assert torch.equal(outs[0], ref[ll][0]), 'pass-0 anchor violated'
        for p in (1, 2):
            if not torch.equal(outs[p], ref[ll][p]):
                deviated += 1
            rel = float((outs[p].float() - ref[ll][p].float()).norm()
                        / ref[ll][p].float().norm().clamp_min(1e-9))
            if rel < 0.05:
                close += 1
    patch.close()
    assert deviated > 0, 'v1 injection vacuous: no output changed'
    assert close == deviated, f'int8 fidelity worse than expected ({close}/{deviated})'

    # --- reset() realigns firing counters ---
    patch = CodecSystemPatch(text, arm='v0_passthrough', active=True)
    for seq in range(2):
        patch.reset()
        attn = text.layers[LOOP_START].self_attn
        outs = [attn.v_proj(xs[f]) for f in range(NUM_PASSES)]
        assert torch.equal(outs[1], ref[0][1]), f'reset misaligned at seq {seq}'
    patch.close()
    print('codec_system_selftest: PASS (v0 bitwise, v1 non-vacuous+close, reset aligned)')
    return True
