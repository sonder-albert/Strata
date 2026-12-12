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
