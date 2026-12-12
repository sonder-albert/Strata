"""LLA codec-fitting probe: arm implementations (2026-12-13).
Design doc: strata-fork docs/inkling-optimization/research/lla-codec-probe-design.md

Pass-delta KV compression codecs, V-first. All codecs follow:
    compress(v_base, v_cur) -> payload (whatever the codec stores)
    reconstruct(v_base, payload) -> v_hat
Deployment realism rule: anything stored at fp16/bf16 resolution counts
against the compression ratio; only quantized or low-rank payloads are 'cheap'.
"""
import torch


# ---------- scalar quantizers (rowwise over last dim, per-row scale) ----------

def quant_int8(x):
    """x: [..., C] -> (q uint8 [..., C], scale fp16 [..., 1]). symmetric per-row."""
    amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = amax / 127.0
    q = torch.round(x / scale).clamp(-127, 127).to(torch.int8)
    return q, scale.to(torch.float16)


def dequant_int8(q, scale):
    return q.to(torch.float32) * scale.to(torch.float32)


def quant_int4(x, group=32):
    """x: [..., C] -> (q int8-packed-as-int4-in-uint8 [..., C//2], scale fp16 [..., C//group]).
    For probe fidelity we store q unpacked in int8 (one nibble per byte); the byte-packing
    is a constant-factor detail that does not change numerics, and the compression-ratio
    accounting is done analytically, not by tensor size."""
    C = x.shape[-1]
    assert C % group == 0, f'C={C} not divisible by group={group}'
    xg = x.reshape(*x.shape[:-1], C // group, group)
    amax = xg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)   # [..., C/g, 1]
    scale = amax / 7.0
    q = torch.round(xg / scale).clamp(-7, 7).to(torch.int8)
    return q.reshape(*x.shape[:-1], C), scale.squeeze(-1).to(torch.float16)  # unpacked q, scales [..., C/g]


def dequant_int4(q, scale, group=32):
    C = q.shape[-1]
    qg = q.reshape(*q.shape[:-1], C // group, group).to(torch.float32)
    return (qg * scale.to(torch.float32).unsqueeze(-1)).reshape(*q.shape[:-1], C)


# ---------- codec arms ----------
# interface: fn(v_base, v_cur, ctx) -> v_hat ; ctx carries per-(layer,pass) calibration

def codec_v0(v_base, v_cur, ctx):
    """pass-through control — must reproduce token stream exactly (anti-vacuity gate)."""
    return v_cur


def codec_v1(v_base, v_cur, ctx):
    """delta int8 rowwise."""
    d = v_cur.to(torch.float32) - v_base.to(torch.float32)
    q, s = quant_int8(d)
    return v_base.to(torch.float32) + dequant_int8(q, s)


def codec_v2(v_base, v_cur, ctx):
    """delta int4 groupwise g=32."""
    d = v_cur.to(torch.float32) - v_base.to(torch.float32)
    q, s = quant_int4(d, group=32)
    return v_base.to(torch.float32) + dequant_int4(q, s, group=32)


def codec_v3(v_base, v_cur, ctx):
    """delta rank-r projection. ctx['proj'] is [C, r] orthonormal-ish (from calib SVD).
    payload = delta @ proj  (r floats per row) ; reconstruct = payload @ proj.T"""
    proj = ctx['proj']                        # [C, r] fp32
    d = v_cur.to(torch.float32) - v_base.to(torch.float32)
    coef = d @ proj                           # [..., r]
    return v_base.to(torch.float32) + coef @ proj.transpose(-1, -2)


def codec_v3q(v_base, v_cur, ctx):
    """rank-r projection with the r coefficients int8-quantized (deployment-realistic
    composite: cheap payload, no fp16 residual)."""
    proj = ctx['proj']
    d = v_cur.to(torch.float32) - v_base.to(torch.float32)
    coef = d @ proj
    q, s = quant_int8(coef)
    coef_hat = dequant_int8(q, s)
    return v_base.to(torch.float32) + coef_hat @ proj.transpose(-1, -2)


def codec_v5(v_base, v_cur, ctx):
    """TALA-lite reference (untrained): base is NOT pass-1 but the token-embedding-projection
    shared base. For the probe we approximate 'embedding-constructed base' by the cross-sequence
    mean delta direction — honest label: UPPER-BOUND-ISH reference, not deployment codec.
    Implemented as rank-r on (v_cur - mean_v_base) where mean comes from calibration."""
    proj = ctx['proj']
    mean_d = ctx['mean_delta']                # [C] or broadcastable
    d = v_cur.to(torch.float32) - mean_d.to(torch.float32)
    coef = d @ proj
    return mean_d.to(torch.float32) + coef @ proj.transpose(-1, -2)


ARMS = {
    'v0_passthrough': (codec_v0, 1.0),
    'v1_delta_int8': (codec_v1, 2.0),
    'v2_delta_int4g32': (codec_v2, 4.0),
    'v3_delta_rank16_fp32coef': (codec_v3, None),   # ratio computed analytically
    'v3q_delta_rank16_int8coef': (codec_v3q, None),
    'v5_talalite_ref': (codec_v5, None),
}


# ---------- calibration: streaming covariance over delta rows ----------

class DeltaCovCalib:
    """Accumulates sum_t (d - mu)(d - mu)^T per (layer, pass) over calibration sequences.
    Two-pass would need storing deltas; we use one-pass with running mean (numerically
    fine for fp32 accumulate at T~1024 x 32 seqs scale), then eigendecompose at the end."""

    def __init__(self, C):
        self.C = C
        self.reset()

    def reset(self):
        self.n = 0
        self.mean = torch.zeros(self.C, dtype=torch.float64)
        self.M2 = torch.zeros(self.C, self.C, dtype=torch.float64)

    def update(self, delta):
        """delta: [T, C] fp32 rows for one (layer, pass) of one sequence."""
        x = delta.detach().to(torch.float64).cpu()
        for t in range(x.shape[0]):
            self.n += 1
            row = x[t]
            diff = row - self.mean
            self.mean += diff / self.n
            self.M2 += torch.outer(diff, row - self.mean)

    def finalize(self, rank):
        """-> {'proj': [C, rank] fp32, 'mean_delta': [C], 'explained': float}"""
        if self.n < 2:
            raise RuntimeError('calib empty')
        cov = self.M2 / (self.n - 1)
        evals, evecs = torch.linalg.eigh(cov)
        idx = torch.argsort(evals, descending=True)
        proj = evecs[:, idx[:rank]].to(torch.float32)
        frac = float(evals[idx[:rank]].sum() / evals.sum().clamp_min(1e-12))
        return {'proj': proj, 'mean_delta': self.mean.to(torch.float32), 'explained': frac,
                'n_rows': self.n}


def rowwise_cosine(a, b):
    """mean cosine similarity over rows: [T, C] x [T, C] -> scalar"""
    an = torch.nn.functional.normalize(a.float(), dim=-1)
    bn = torch.nn.functional.normalize(b.float(), dim=-1)
    return float((an * bn).sum(-1).mean())
