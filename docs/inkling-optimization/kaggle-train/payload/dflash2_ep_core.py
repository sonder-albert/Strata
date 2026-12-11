#!/usr/bin/env python3
"""Offline E-P acceptance measurement of the official incoai DFlash2 draft
against real SQ-10 INK_TAPDUMP captures.  CPU-only torch fp32.  No GPU, no
engine processes touched.

Protocol (teacher-forced, mirrors production greedy verify):
  for each anchor row a (position s=pos[a]):
    context = committed feature rows at positions < s   (K/V shared-prefix,
              computed ONCE for the whole sequence and sliced per anchor)
    block   = [embed(tok[a]), embed(mask) x 7] at positions s..s+7
    forward 5-layer DFlash2 (dynamic convs, bidirectional-in-window attention)
    per proposal row i in 1..7: raw logits -> topk16 (valid-vocab cropped
    <200058 for the official path; uncropped kept for padding diagnostics)
    selector path: scores = unary + <A[pred]*hp_i, B[cand]> then
    30*tanh(scores/30) (after_correction, per incoai patch + config)
    hit[i]  = path token == gold tok at row a+1+i
  acc_per_pos[i] = mean hit over anchors (unconditional per-position)
  prefix_run     = mean length of the matching prefix chain (what greedy
                   verify actually accepts)

Usage: python dflash2_offline_ep_eval.py [--anchors N] [--out JSON]
"""
import argparse
import json
import time

import numpy as np
import torch

torch.set_num_threads(4)
torch.manual_seed(0)

D = 2304
ROW_BYTES = 8 + 4 * D * 4
VALID_VOCAB = 200058      # unpadded_vocab_size from hf-orig text_config
PAD_VOCAB = 201024

import os
DRAFT_DIR = os.environ.get('DFLASH2_DIR', '/kaggle/input/dflash2-weights')
DUMP = os.environ.get('TAPDUMP', '/tmp/tapdump.bin')


def rms_norm(x, w, eps):
    v = (x * x).mean(-1, keepdim=True)
    return x * torch.rsqrt(v + eps) * w


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def grouped_conv(x, dyn, base, gs):
    """x [n,H]; dyn [n,ks,groups]; base [ks,H].  Causal shift along n."""
    n, H = x.shape
    groups = H // gs
    blocks = x.reshape(n, groups, gs)
    out = torch.zeros_like(blocks)
    for o in range(base.shape[0]):
        if o == 0:
            vals = blocks
        else:
            pad = torch.zeros(o, groups, gs, dtype=blocks.dtype)
            vals = torch.cat([pad, blocks[:-o]], dim=0)
        kern = base[o].reshape(1, groups, gs)
        out = out + kern * vals
        out = out + dyn[:, o, :, None] * vals
    return out.reshape(n, H)


class Drafter:
    def __init__(self, draft_dir):
        from safetensors import safe_open
        cfg = json.load(open(f'{draft_dir}/config.json'))
        dc = cfg['dflash_config']
        self.H = cfg['hidden_size']; self.L = cfg['num_hidden_layers']
        self.NH = cfg['num_attention_heads']; self.NKV = cfg['num_key_value_heads']
        self.HD = cfg['head_dim']; self.win = cfg['sliding_window']
        self.theta = cfg['rope_parameters']['rope_theta']; self.eps = cfg['rms_norm_eps']
        self.gs = dc['conv_group_size']; self.ks = dc['conv_kernel_size']
        self.mask_id = dc['mask_token_id']; self.top_k = dc['selector_top_k']
        self.block = dc['block_size']; self.softcap = dc['final_logit_softcapping']
        assert dc['selector_softcap_mode'] == 'after_correction'
        assert dc['target_layer_ids'] == [5, 23, 41, 48]
        t0 = time.time()
        self.w = {}
        with safe_open(f'{draft_dir}/model.safetensors', framework='pt', device='cpu') as f:
            for k in f.keys():
                self.w[k] = f.get_tensor(k).float()
        with safe_open(f'{draft_dir}/target_embed_head.safetensors', framework='pt', device='cpu') as f:
            self.embed = f.get_tensor('embed')   # keep bf16: rows gathered per-use
            self.head = f.get_tensor('head')     # chunked fp32 matmul at eval time
        # rope tables (standard qwen3/hf convention: freq pairs then concat-half)
        half = self.HD // 2
        inv = 1.0 / (self.theta ** (torch.arange(0, self.HD, 2, dtype=torch.float32) / self.HD))
        posn = torch.arange(4096, dtype=torch.float32)
        fr = posn[:, None] * inv[None, :]
        emb = torch.cat([fr, fr], dim=-1)
        self.cos_tab = torch.cos(emb); self.sin_tab = torch.sin(emb)
        print(f'[load] weights fp32 in {time.time()-t0:.1f}s', flush=True)

    def rope_apply(self, x, positions):
        # x [n, heads, HD]
        cos = self.cos_tab[positions][:, None, :]
        sin = self.sin_tab[positions][:, None, :]
        return x * cos + rotate_half(x) * sin

    def prepare_conv(self, x, pfx):
        groups = self.H // self.gs
        dyn = (x @ self.w[pfx + 'kernel_projection.weight'].T).reshape(x.shape[0], 2, self.ks, groups)
        return grouped_conv(x, dyn[:, 0], self.w[pfx + 'base_kernel'][0], self.gs), dyn[:, 1]

    def context_kv(self, feats, positions):
        """feats [n,4,H] fp32 (tap-major per row). Returns per-layer K/V [NKV,n,HD]
        computed once; positions absolutely roped.  Mirrors reference: fc ->
        hidden_norm -> per-layer k/v proj -> k_norm -> rope."""
        n = feats.shape[0]
        x = torch.from_numpy(feats).reshape(n, 4 * self.H)
        h = rms_norm(x @ self.w['fc.weight'].T, self.w['hidden_norm.weight'], self.eps)
        self.ctx_h = h  # keep for diagnostics
        Ks, Vs = [], []
        pos = torch.as_tensor(positions, dtype=torch.long)
        for l in range(self.L):
            p = f'layers.{l}.self_attn.'
            k = (h @ self.w[p + 'k_proj.weight'].T).reshape(n, self.NKV, self.HD)
            v = (h @ self.w[p + 'v_proj.weight'].T).reshape(n, self.NKV, self.HD)
            k = rms_norm(k, self.w[p + 'k_norm.weight'], self.eps)
            k = self.rope_apply(k, pos)
            Ks.append(k.transpose(0, 1).contiguous())   # [NKV,n,HD]
            Vs.append(v.transpose(0, 1).contiguous())
        return Ks, Vs

    def block_forward(self, Ks, Vs, ctx_pos, anchor_tok, s, npropose=7, collect=None):
        """One block forward.  Context = rows whose positions are in ctx_pos
        (contiguous prefix slice of the shared cache).  Returns per-proposal-row
        raw logits [npropose, V_chunked] indirectly via callback head_fn."""
        w = self.w
        b = npropose + 1
        ids = torch.tensor([anchor_tok] + [self.mask_id] * (b - 1), dtype=torch.long)
        h = self.embed[ids].float()                       # [b,H]
        pos = torch.arange(s, s + b, dtype=torch.long)
        cos = self.cos_tab[pos][:, None, :]; sin = self.sin_tab[pos][:, None, :]
        rep = self.NH // self.NKV
        cpos = torch.as_tensor(ctx_pos, dtype=torch.long)
        cN = len(ctx_pos)
        kpos = torch.cat([cpos, pos])
        vis = (pos[:, None] - kpos[None, :]).abs() < self.win     # [b, cN+b]
        neg = torch.where(vis, 0.0, -1e30)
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
            K = torch.cat([Ks[l][:, :cN], kn.transpose(0, 1)], dim=1)   # [NKV,cN+b,HD]
            V = torch.cat([Vs[l][:, :cN], vn.transpose(0, 1)], dim=1)
            Kx = K.repeat_interleave(rep, dim=0)
            Vx = V.repeat_interleave(rep, dim=0)
            sc = torch.einsum('bhd,hkd->hbk', q, Kx) * (self.HD ** -0.5)
            sc = sc + neg[None]
            att = torch.softmax(sc, dim=-1)
            o = torch.einsum('hbk,hkd->bhd', att, Vx).reshape(b, self.NH * self.HD)
            o = o @ w[p + 'self_attn.o_proj.weight'].T
            if collect is not None and l == 0:
                collect['attn_out_l0'] = o.detach().clone()
            o = grouped_conv(o, kdyn, w[p + 'attention_conv.base_kernel'][1], self.gs)
            h = r + o
            r = h
            x = rms_norm(h, w[p + 'post_attention_layernorm.weight'], self.eps)
            x, mdyn = self.prepare_conv(x, p + 'mlp_conv.')
            g = x @ w[p + 'mlp.gate_proj.weight'].T
            u = x @ w[p + 'mlp.up_proj.weight'].T
            m = (torch.nn.functional.silu(g) * u) @ w[p + 'mlp.down_proj.weight'].T
            m = grouped_conv(m, mdyn, w[p + 'mlp_conv.base_kernel'][1], self.gs)
            h = r + m
            if collect is not None:
                collect[f'h_after_l{l}'] = h.detach().clone()
        hfin = rms_norm(h, w['norm.weight'], self.eps)
        return hfin[1:]      # [npropose, H]

    def chunked_logits(self, rows, chunk=16384):
        """rows [n,H] fp32 vs head bf16 [V,H]. Returns fp32 logits [n,V]."""
        n = rows.shape[0]
        V = self.head.shape[0]
        out = torch.empty(n, V, dtype=torch.float32)
        for c0 in range(0, V, chunk):
            hc = self.head[c0:c0 + chunk].float()
            out[:, c0:c0 + chunk] = rows @ hc.T
        return out

    def select_path(self, hfin_rows, anchor_tok):
        """Official after_correction greedy selector. Returns dict with path,
        candidates (cropped), unary, plus diagnostics tensors."""
        logits = self.chunked_logits(hfin_rows)          # raw fp32 [n,V]
        # diagnostics on UNCROPPED topk
        unc_val, unc_idx = torch.topk(logits, self.top_k, dim=-1)
        # official: crop to valid vocab before candidate selection
        lg = logits[:, :VALID_VOCAB]
        unary, cand = torch.topk(lg, self.top_k, dim=-1)
        hp = hfin_rows @ self.w['candidate_selector.hidden_projection.weight'].T   # [n,rank]
        A = self.w['candidate_selector.predecessor_codebook']   # fp32 [V,rank]
        B = self.w['candidate_selector.successor_codebook']
        pred = anchor_tok
        path = []
        for i in range(hfin_rows.shape[0]):
            edges = (B[cand[i]] * (A[pred] * hp[i])).sum(-1)     # [k]
            sc = unary[i] + edges
            sc = self.softcap * torch.tanh(sc / self.softcap)
            j = int(torch.argmax(sc).item())
            pred = int(cand[i][j].item())
            path.append(pred)
        return {
            'path': path, 'cand': cand, 'unary': unary, 'logits': logits,
            'uncropped_idx': unc_idx, 'hp': hp,
        }


def load_rows(dump):
    data = np.fromfile(dump, dtype=np.uint8)
    rows = data.reshape(-1, ROW_BYTES)
    pos = rows[:, 0:4].view(np.int32)[:, 0].copy()
    tok = rows[:, 4:8].view(np.int32)[:, 0].copy()
    taps = rows[:, 8:].view(np.float32).reshape(-1, 4, D).copy()
    return pos, tok, taps


def eval_acceptance(dump=DUMP, draft_dir=DRAFT_DIR, out='/tmp/dflash2_ep_result.json', max_anchors=200):
    class args: pass
    args.min_anchor = 8; args.max_anchors = max_anchors; args.out = out
    pos, tok, taps = load_rows(dump)
    assert (np.diff(pos) == 1).all(), 'expect one contiguous sequence in this dump'
    n = len(pos)
    print(f'[data] {n} rows, pos {pos[0]}..{pos[-1]}', flush=True)

    dr = Drafter(draft_dir)
    # shared-prefix context K/V: compute once for ALL rows
    t0 = time.time()
    Ks, Vs = dr.context_kv(taps, pos)
    print(f'[ctx] K/V for {n} positions in {time.time()-t0:.1f}s', flush=True)

    # diagnostics on context construction
    fc_in = torch.from_numpy(taps.reshape(n, 4 * D))
    fc_out = fc_in @ dr.w['fc.weight'].T
    hn = rms_norm(fc_out, dr.w['hidden_norm.weight'], dr.eps)
    diag = {
        'fc_out_rms': float(fc_out.pow(2).mean().sqrt()),
        'fc_out_absmean': float(fc_out.abs().mean()),
        'hidden_norm_out_rms': float(hn.pow(2).mean().sqrt()),
    }
    print('[diag]', {k: round(v, 4) for k, v in diag.items()}, flush=True)

    anchors = [a for a in range(args.min_anchor, n - 7)][:args.max_anchors]
    print(f'[eval] {len(anchors)} anchors', flush=True)

    npropose = 7
    hits = np.zeros((len(anchors), npropose), dtype=bool)
    prefix = np.zeros(len(anchors), dtype=int)
    ent1, top1p, padfrac_rows, uni_entropies = [], [], [], []
    sanity = {}
    t0 = time.time()
    for ai, a in enumerate(anchors):
        s = int(pos[a])
        ctx_len = a                      # positions 0..a-1 are the committed context
        collect = {} if ai == 0 else None
        hfin = dr.block_forward(Ks, Vs, pos[:ctx_len], int(tok[a]), s, npropose, collect)
        sel = dr.select_path(hfin, int(tok[a]))
        gold = tok[a + 1:a + 1 + npropose]
        for i in range(npropose):
            hits[ai, i] = (sel['path'][i] == int(gold[i]))
        run = 0
        for i in range(npropose):
            if hits[ai, i]:
                run += 1
            else:
                break
        prefix[ai] = run
        # diagnostics at first proposal row
        lg0 = sel['logits'][0]
        pr = torch.softmax(lg0, dim=-1)
        ent = float(-(pr * torch.log(pr.clamp_min(1e-30))).sum())
        ent1.append(ent)
        top1p.append(float(pr.max()))
        padfrac_rows.append(float((sel['uncropped_idx'] >= VALID_VOCAB).float().mean()))
        uni_entropies.append(ent)
        if ai == 0:
            sanity['first_anchor'] = a
            sanity['path'] = sel['path']
            sanity['gold'] = [int(x) for x in gold]
            sanity['top1_ids_row0'] = [int(x) for x in torch.topk(sel['logits'][0], 5).indices]
            # layer-0 attention output cosine vs random-direction baseline
            ao = collect['attn_out_l0'].flatten().float()
            rnd = torch.randn_like(ao)
            sanity['attn_l0_cos_vs_random'] = float(torch.nn.functional.cosine_similarity(ao, rnd, dim=0))
            sanity['attn_l0_rms'] = float(ao.pow(2).mean().sqrt())
            sanity['hfin_rms'] = float(hfin.pow(2).mean().sqrt())
            sanity['h_embed_rms'] = float(dr.embed[[int(tok[a])]].float().pow(2).mean().sqrt())
        if (ai + 1) % 20 == 0:
            print(f'  [{ai+1}/{len(anchors)}] prefix so far mean {prefix[:ai+1].mean():.2f} '
                  f'({time.time()-t0:.0f}s)', flush=True)

    acc_per_pos = hits.mean(0).tolist()
    res = {
        'n_anchors': len(anchors),
        'anchors': [int(a) for a in anchors],
        'acc_per_pos': acc_per_pos,
        'prefix_run_mean': float(prefix.mean()),
        'prefix_run_hist': np.bincount(prefix, minlength=8).tolist(),
        'entropy_row0_mean': float(np.mean(ent1)),
        'entropy_row0_p10': float(np.quantile(ent1, 0.1)),
        'entropy_row0_p90': float(np.quantile(ent1, 0.9)),
        'top1_prob_row0_mean': float(np.mean(top1p)),
        'pad_candidate_frac_uncropped': float(np.mean(padfrac_rows)),
        'uniform_entropy_reference': float(np.log(PAD_VOCAB)),
        'ctx_diag': diag,
        'sanity': sanity,
        'elapsed_s': time.time() - t0,
    }
    json.dump(res, open(args.out, 'w'), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k not in ('anchors', 'sanity')}, indent=2), flush=True)
    print('[sanity]', json.dumps(sanity)[:600], flush=True)


if __name__ == '__main__':
    import argparse as _ap
    p = _ap.ArgumentParser()
    p.add_argument('--dump', default=DUMP)
    p.add_argument('--draft', default=DRAFT_DIR)
    p.add_argument('--out', default='/tmp/dflash2_ep_result.json')
    p.add_argument('--max-anchors', type=int, default=200)
    a = p.parse_args()
    eval_acceptance(dump=a.dump, draft_dir=a.draft, out=a.out, max_anchors=a.max_anchors)
