#!/usr/bin/env python3
"""DFlash2 IPC helper for the strata Metal engine (INK_DFLASH_FD channel).

Protocol (engine side: ink_metal_backend.mm dspark_spec_step_greedy):
  request  : 6 int32  [start, kept, anchor_tok, npropose, slot, reset]
  features : for layer in 0..3: kept rows x fp32[2304]  (positions start..start+kept-1)
             layer 0/1/2 = post-residual hidden at target visits 5/23/41,
             layer 3     = final-norm output (tap 48) — matches target_layer_ids [5,23,41,48]
  reply    : npropose int32 token ids (the drafted path)

Semantics (reference: z-lab/dflash model_mlx.py, upstream strata dflash2_ref.py):
  inputs   = [anchor, mask_token x 7]; context KV comes ONLY from positions
             whose features the target committed — rejected proposal rows never
             enter the cache because block-local keys are computed fresh per
             block and discarded.  Therefore NO rollback logic is needed: the
             rotating cache holds only correct, committed-token context.

Feasibility note: draft runs in MLX on the same GPU as the target engine.
bf16 weights, hidden 2304, 5 layers — ~60-80MB of matmul per block.
"""
import json
import os
import struct
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

HELPER_LOG = os.environ.get('DFLASH_HELPER_LOG', '/tmp/dflash2_helper.log')


def log(*a):
    line = time.strftime('[%H:%M:%S]') + ' ' + ' '.join(str(x) for x in a)
    print(line, flush=True)
    try:
        with open(HELPER_LOG, 'a') as f:
            f.write(line + '\n')
    except Exception:
        pass


def rms_norm(x, w, eps):
    v = mx.mean(x * x, axis=-1, keepdims=True)
    return (x * mx.rsqrt(v + eps)) * w


def rotate_half(x):
    h = x.shape[-1] // 2
    return mx.concatenate([-x[..., h:], x[..., :h]], axis=-1)


class Drafter:
    """Plain-MLX port of the z-lab DFlash2DraftModel forward, single-block path.

    Mirrors upstream dflash2_ref.py (torch/CPU) math 1:1, in bf16 where the
    checkpoint is bf16. Selector path greedy only (the engine only enables the
    IPC channel for greedy requests: ink_serve.h line 2073).
    """

    def __init__(self, draft_dir, target_safetensors):
        ddir = Path(draft_dir)
        cfg = json.loads((ddir / 'config.json').read_text())
        dc = cfg['dflash_config']
        self.H = cfg['hidden_size']
        self.L = cfg['num_hidden_layers']
        self.NH = cfg['num_attention_heads']
        self.NKV = cfg['num_key_value_heads']
        self.HD = cfg['head_dim']
        self.win = cfg['sliding_window']
        self.theta = cfg['rope_parameters']['rope_theta']
        self.eps = cfg['rms_norm_eps']
        self.gs = dc['conv_group_size']
        self.ks = dc['conv_kernel_size']
        self.mask_id = dc['mask_token_id']
        self.top_k = dc['selector_top_k']
        self.block = dc['block_size']
        self.softcap = dc.get('final_logit_softcapping') or 0.0
        self.softcap_mode = dc.get('selector_softcap_mode', 'after_correction')
        self.taps = dc['target_layer_ids']
        assert self.taps == [5, 23, 41, 48], f'unexpected taps {self.taps}'
        # ---- weights
        self.w = {}
        raw = mx.load(str(ddir / 'model.safetensors'))
        for k, v in raw.items():
            key = k
            if k.startswith('candidate_selector.') and k.endswith('codebook'):
                key = k + '.weight'  # match mlx Embedding naming
            self.w[key] = v
        # rope tables precomputed for the full window+block
        half = self.HD // 2
        inv = 1.0 / (self.theta ** (mx.arange(0, self.HD, 2, dtype=mx.float32) / self.HD))
        posn = mx.arange(self.win + self.block + 64, dtype=mx.float32)
        fr = posn[:, None] * inv[None, :]
        emb = mx.concatenate([fr, fr], axis=-1)
        self.cos_tab = mx.cos(emb)
        self.sin_tab = mx.sin(emb)
        # ---- target embedding + head, extracted once into a compact cache file
        cache_path = ddir / 'target_embed_head.safetensors'
        if cache_path.exists():
            th = mx.load(str(cache_path))
        else:
            log('extracting target embed/head (one-time)...')
            th = {}
            src = mx.load(target_safetensors)
            th['embed'] = src['model.llm.embed.weight']
            th['head'] = src['model.llm.unembed.weight']
            mx.save_safetensors(str(cache_path), th)
        self.embed = th['embed']
        self.head = th['head']
        mx.eval(self.embed, self.head)
        # rotating context cache: per-layer K/V of the sliding window, [NKV, n, HD]
        self.Kc = None
        self.Vc = None
        self.cached_pos0 = 0   # absolute position of Kc column 0
        self.cached_n = 0
        log(f'drafter ready: L={self.L} H={self.H} win={self.win} block={self.block} topk={self.top_k}')

    def rope_apply(self, x, positions):
        # x: [n, heads, HD]; positions: int array of length n
        posarr = mx.array(np.asarray(positions, dtype=np.int32))
        cos = self.cos_tab[posarr][:, None, :]
        sin = self.sin_tab[posarr][:, None, :]
        return x * cos + rotate_half(x) * sin

    def conv(self, x, dyn, base):
        # x: [b, H]; dyn: [b, ks, groups]; base: [ks, H]
        b, H = x.shape
        groups = H // self.gs
        blocks = x.reshape(b, groups, self.gs)
        out = mx.zeros_like(blocks)
        for o in range(base.shape[0]):
            if o == 0:
                vals = blocks
            else:
                pad = mx.zeros((o, groups, self.gs), dtype=blocks.dtype)
                vals = mx.concatenate([pad, blocks[:-o]], axis=0)
            kern = base[o].reshape(1, groups, self.gs)
            out = out + kern * vals
            out = out + dyn[:, o, :, None] * vals
        return out.reshape(b, H)

    def prepare_conv(self, x, pfx):
        w = self.w
        groups = self.H // self.gs
        dyn = (x @ w[pfx + 'kernel_projection.weight'].T).reshape(x.shape[0], 2, self.ks, groups)
        return self.conv(x, dyn[:, 0], w[pfx + 'base_kernel'][0]), dyn[:, 1]

    def set_context(self, feats, start, kept):
        """feats: np float32 [4, kept, H] as received over the wire (layer-major).

        The engine streams only NEW rows: positions start..start+kept-1 are a
        contiguous extension of what we already cached (or a reset). K/V are
        computed from fc(hidden_norm)-transformed features per layer, with rope
        at absolute positions, then appended to the rotating window cache.
        """
        w = self.w
        x = mx.array(feats)                      # [4, kept, H]
        x = x.transpose(1, 0, 2).reshape(kept, 4 * self.H)   # concat taps per position
        h = rms_norm(x @ w['fc.weight'].T, w['hidden_norm.weight'], self.eps)  # [kept, H]
        positions = np.arange(start, start + kept)
        if self.Kc is None:
            self.Kc, self.Vc = [], []
            for l in range(self.L):
                self.Kc.append(mx.zeros((self.NKV, 0, self.HD), dtype=h.dtype))
                self.Vc.append(mx.zeros((self.NKV, 0, self.HD), dtype=h.dtype))
            self.cached_pos0 = start
            self.cached_n = 0
        else:
            # positions must extend exactly at cached_pos0 + cached_n
            expected = self.cached_pos0 + self.cached_n
            if start != expected:
                raise RuntimeError(f'context gap: cached ends at {expected}, got start={start}')
        for l in range(self.L):
            p = f'layers.{l}.self_attn.'
            k = (h @ w[p + 'k_proj.weight'].T).reshape(kept, self.NKV, self.HD)
            v = (h @ w[p + 'v_proj.weight'].T).reshape(kept, self.NKV, self.HD)
            k = rms_norm(k, w[p + 'k_norm.weight'], self.eps)
            k = self.rope_apply(k, positions)
            k = k.transpose(1, 0, 2)     # [NKV, kept, HD]
            v = v.transpose(1, 0, 2)
            self.Kc[l] = mx.concatenate([self.Kc[l], k], axis=1)
            self.Vc[l] = mx.concatenate([self.Vc[l], v], axis=1)
        self.cached_n += kept
        # rotate: drop everything older than win-1 positions back from the newest
        if self.cached_n > self.win - 1:
            drop = self.cached_n - (self.win - 1)
            for l in range(self.L):
                self.Kc[l] = self.Kc[l][:, drop:, :]
                self.Vc[l] = self.Vc[l][:, drop:, :]
            self.cached_pos0 += drop
            self.cached_n -= drop
        mx.eval(self.Kc, self.Vc)

    def reset_context(self):
        self.Kc = None
        self.Vc = None
        self.cached_n = 0

    def draft(self, s, anchor, npropose):
        """One block forward. s = absolute position of the anchor token
        (== kept-end == anchor_pos). Returns list of npropose token ids."""
        w = self.w
        b = npropose + 1                      # anchor row + proposal rows
        ids = mx.array([anchor] + [self.mask_id] * (b - 1))
        h = self.embed[ids]                   # [b, H]
        pos = np.arange(s, s + b)
        posmx = mx.array(pos, dtype=mx.int32)
        cos = self.cos_tab[posmx][:, None, :]
        sin = self.sin_tab[posmx][:, None, :]
        # window selection: context positions lo..s-1
        lo = max(self.cached_pos0, s - self.win + 1)
        coff = lo - self.cached_pos0          # column offset into cache
        cN = s - lo                           # context length
        rep = self.NH // self.NKV
        for l in range(self.L):
            p = f'layers.{l}.'
            r = h
            x = rms_norm(h, w[p + 'input_layernorm.weight'], self.eps)
            x, kdyn = self.prepare_conv(x, p + 'attention_conv.')
            q = (x @ w[p + 'self_attn.q_proj.weight'].T).reshape(b, self.NH, self.HD)
            q = rms_norm(q, w[p + 'self_attn.q_norm.weight'], self.eps)
            kn = (x @ w[p + 'self_attn.k_proj.weight'].T).reshape(b, self.NKV, self.HD)
            kn = rms_norm(kn, w[p + 'self_attn.k_norm.weight'], self.eps)
            vn = (x @ w[p + 'self_attn.v_proj.weight'].T).reshape(b, self.NKV, self.HD)
            q = q * cos + rotate_half(q) * sin
            kn = kn * cos + rotate_half(kn) * sin
            Kc = self.Kc[l][:, coff:coff + cN, :]
            Vc = self.Vc[l][:, coff:coff + cN, :]
            K = mx.concatenate([Kc, kn.transpose(1, 0, 2)], axis=1)   # [NKV, c+b, HD]
            V = mx.concatenate([Vc, vn.transpose(1, 0, 2)], axis=1)
            # visibility: |query_pos - key_pos| < win  (is_causal=false — bidirectional in-block)
            kpos = np.concatenate([np.arange(lo, s), pos])
            qpos = pos
            vis = (np.abs(qpos[:, None] - kpos[None, :]) < self.win)   # [b, c+b]
            Kx = mx.repeat(K, rep, axis=0) if rep > 1 else K
            Vx = mx.repeat(V, rep, axis=0) if rep > 1 else V
            sc = mx.einsum('bhd,hkd->hbk', q, Kx) * (self.HD ** -0.5)
            neg = mx.array(np.where(vis, 0.0, -1e30), dtype=sc.dtype)
            sc = sc + neg[None]
            att = mx.softmax(sc, axis=-1)
            o = mx.einsum('hbk,hkd->bhd', att, Vx).reshape(b, self.NH * self.HD)
            o = o @ w[p + 'self_attn.o_proj.weight'].T
            o = self.conv(o, kdyn, w[p + 'attention_conv.base_kernel'][1])
            h = r + o
            r = h
            x = rms_norm(h, w[p + 'post_attention_layernorm.weight'], self.eps)
            x, mdyn = self.prepare_conv(x, p + 'mlp_conv.')
            g = x @ w[p + 'mlp.gate_proj.weight'].T
            u = x @ w[p + 'mlp.up_proj.weight'].T
            m = (nn.silu(g) * u) @ w[p + 'mlp.down_proj.weight'].T
            m = self.conv(m, mdyn, w[p + 'mlp_conv.base_kernel'][1])
            h = r + m
        hfin = rms_norm(h, w['norm.weight'], self.eps)
        out = hfin[1:]                        # proposal rows only [npropose, H]
        logits = out @ self.head.T            # [npropose, V]
        if self.softcap and self.softcap_mode == 'before_correction':
            cap = self.softcap
            logits = mx.tanh(logits / cap) * cap
        unary, cand = mx.topk(-logits, self.top_k, axis=-1), None
        # mlx topk is ascending-max trick; do it in numpy-free torch style:
        idx = mx.argpartition(-logits, self.top_k - 1, axis=-1)[:, :self.top_k]
        unary = mx.take_along_axis(logits, idx, axis=-1)
        cand = idx
        self.last_unary = unary
        self.last_cand = cand
        self.last_logits_row0 = logits[0]
        hp = out @ w['candidate_selector.hidden_projection.weight'].T
        A = w['candidate_selector.predecessor_codebook.weight']
        B = w['candidate_selector.successor_codebook.weight']
        pred = anchor
        path = []
        cap = self.softcap if (self.softcap and self.softcap_mode == 'after_correction') else 0
        for i in range(npropose):
            edges = mx.sum(B[cand[i]].astype(mx.float32) * (A[pred].astype(mx.float32) * hp[i].astype(mx.float32)), axis=-1)
            sc = unary[i].astype(mx.float32) + edges
            if cap:
                sc = cap * mx.tanh(sc / cap)
            j = int(mx.argmax(sc).item())
            pred = int(cand[i][j].item())
            path.append(pred)
        return path


def transfer(fd, buf, sending):
    view = memoryview(buf)
    n_total = len(view)
    done = 0
    while done < n_total:
        n = (os.write if sending else os.read)(fd, view[done:] if sending else n_total - done) \
            if sending else os.read(fd, n_total - done)
        if sending:
            n = os.write(fd, view[done:])
        if n <= 0:
            return False
        done += n
    return True


def read_exact(fd, nbytes):
    out = bytearray()
    while len(out) < nbytes:
        chunk = os.read(fd, nbytes - len(out))
        if not chunk:
            return None
        out += chunk
    return bytes(out)


def write_all(fd, data):
    view = memoryview(data)
    while len(view):
        n = os.write(fd, view)
        if n <= 0:
            return False
        view = view[n:]
    return True


def main():
    fd = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get('DFLASH_FD', '0'))
    draft_dir = os.environ.get('DFLASH_DIR', os.path.expanduser('~/dageno-modelbench/dflash2-analysis'))
    target = os.environ.get('DFLASH_TARGET', os.path.expanduser('~/dageno-modelbench/hf-orig/model-00001-of-00001.safetensors'))
    log(f'helper starting fd={fd} draft={draft_dir}')
    drafter = Drafter(draft_dir, target)
    H = drafter.H
    nreq = 0
    while True:
        hdr = read_exact(fd, 24)
        if hdr is None:
            log('engine closed the channel — exiting')
            return
        start, kept, anchor, npropose, slot, reset = struct.unpack('<6i', hdr)
        feats = np.empty((4, kept, H), dtype=np.float32)
        ok = True
        for layer in range(4):
            chunk = read_exact(fd, kept * H * 4)
            if chunk is None:
                ok = False
                break
            feats[layer] = np.frombuffer(chunk, dtype=np.float32).reshape(kept, H)
        if not ok:
            log('feature stream truncated — exiting')
            return
        t0 = time.time()
        try:
            if reset:
                drafter.reset_context()
            drafter.set_context(feats, start, kept)
            # anchor sits at position start+kept (== anchor_pos)
            path = drafter.draft(start + kept, anchor, npropose)
        except Exception as e:
            log(f'draft error: {e!r} — answering with zero-width (engine continues plain)')
            path = [anchor] * npropose   # never right; verifier rejects pos 1 — worst case = plain decode
        reply = struct.pack(f'<{npropose}i', *path)
        if not write_all(fd, reply):
            log('reply write failed — exiting')
            return
        nreq += 1
        if nreq % 20 == 1 or nreq < 4:
            log(f'req#{nreq} slot={slot} start={start} kept={kept} propose={npropose} '
                f'path={path[:4]}.. {1000*(time.time()-t0):.0f}ms')


if __name__ == '__main__':
    main()
