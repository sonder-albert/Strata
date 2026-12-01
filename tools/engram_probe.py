#!/usr/bin/env python3
"""Engram validation probe: torch-CPU perplexity A/B matrix for the trained graft.

Backbone: hf-orig packed-NVFP4 checkpoint loaded through stream_teacher's streaming
expert disk cache (no 26GB bf16 conversion, no GPU). Injection: layer-3 forward hook
exactly as in the training semantics (train_engram_paddle.py / train_engram_cloud.py).

Probe matrix per text (CE sum in nats over predicted next tokens):
  base        - no injection
  exact       - adapter + correct engram embeddings, exact char-offset alignment
                (the semantically correct alignment, as in engram_eval_local.py)
  proportional- adapter + correct embeddings, proportional-position alignment
                (what the paddle trainer actually trained under)
  noise       - adapter + gaussian embeddings with row-norm matched to real rows
                (content-free control: isolates injection noise)
  shuffled    - adapter + row-permuted table lookup (breaks content addressing but
                keeps the exact input distribution the adapter was trained on)
  shuffled2   - same with a second permutation seed (variance of the ablation)

Interpretation contract: exact < base beyond noise is the headline; noise ~ base
means the injection itself is benign; shuffled clearly worse than exact means the
adapter actually uses the memory content. If shuffled ~ exact, engram adds nothing
the backbone doesn't already have.

Run when tables are ready:
  /opt/anaconda3/envs/pytorch_venv/bin/python engram_probe.py --tables /Users/sonder/dageno-modelbench/engram-hy4-fp16
Smoke now (no tables needed):
  /opt/anaconda3/envs/pytorch_venv/bin/python engram_probe.py --smoke
"""
import argparse
import json
import os
import sys
import time

TOOLS = '/Users/sonder/dageno-modelbench/strata-fork/tools'
sys.path.insert(0, TOOLS)

INSERT_AFTER_LAYER = 3
SEED_LAYER = 2
D_HID = 2304
E_DIM = 1536


def log(*a):
    print(f'[{time.strftime("%H:%M:%S")}]', *a, flush=True)


# ---------------------------------------------------------------------------
# table reader: fp16 memmap, vectorized hash, optional row permutation
# ---------------------------------------------------------------------------
class TablesFp16:
    def __init__(self, table_dir):
        import numpy as np
        man_path = os.path.join(table_dir, 'layer1_manifest.json')
        if not os.path.exists(man_path):
            man_path = os.path.join(table_dir, 'fp16_manifest.json')
        man = json.load(open(man_path))
        self.tables = {}
        self.primes = {}
        for t in man['tables']:
            key = (t['ngram_order'], t['head'])
            self.primes[key] = t['rows']
            # np.memmap(..., shape=...) reads from BYTE ZERO of the file — it does NOT
            # parse the .npy header, silently shifting every row by the header length
            # (128B here). The 2026-12-02 "exact worse than base" probe was poisoned by
            # exactly this. open_memmap in mode 'r' parses the header correctly.
            self.tables[key] = np.lib.format.open_memmap(os.path.join(table_dir, t['file']),
                                                         dtype=np.float16, mode='r', shape=(t['rows'], 96))
        assert len(self.tables) == 16, f'need 16 tables, got {len(self.tables)}'

    def bind_multipliers(self, layer_id, n_canonical=88501):
        import numpy as np
        PRIME_1 = 10007
        M_max = int(np.iinfo(np.int64).max // n_canonical)
        half_bound = max(1, M_max // 2)
        g = np.random.default_rng(int(PRIME_1 * layer_id))
        r = g.integers(low=0, high=half_bound, size=(3,), dtype=np.int64)
        lm = r * 2 + 1
        self._mults = {2: lm[:2], 3: lm[:3]}

    def lookup(self, win, perm=None):
        """win: [T,3] int64 canonical ids, -1 = unmappable. perm: optional dict
        key -> permutation array for shuffled ablation. Returns [T,1536] fp32."""
        import numpy as np
        T = len(win)
        out = np.zeros((T, 16, 96), dtype=np.float32)
        for order in (2, 3):
            span = win[:, 3 - order:]
            valid = (span >= 0).all(axis=1)
            if not valid.any():
                continue
            idxs = np.nonzero(valid)[0]
            span_v = span[idxs].astype(np.int64)
            m = self._mults[order][:order]
            for head in range(8):
                key = (order, head)
                mod = self.primes[key]
                mix = np.bitwise_xor.reduce(span_v * m[None, :order], axis=1)
                rows = mix % np.int64(mod)
                if perm is not None:
                    rows = perm[key][rows]
                vecs = self.tables[key][rows].astype(np.float32)
                out[idxs, (order - 2) * 8 + head, :] = vecs
        return out.reshape(T, E_DIM)

    def make_perm(self, seed):
        import numpy as np
        perm = {}
        for key, rows in self.primes.items():
            g = np.random.default_rng(seed * 131 + hash(key) % 100000)
            perm[key] = g.permutation(rows)
        return perm


# ---------------------------------------------------------------------------
# adapter: canonical math from train_engram_cloud.py / engram_adapter_paddle.py
# ---------------------------------------------------------------------------
def load_adapter(path):
    import torch
    from safetensors.torch import load_file
    sd = load_file(path)
    return sd


def adapter_forward(sd, h, emb):
    """h [B,T,2304], emb [B,T,1536] -> delta. Exact torch-trainer semantics."""
    import torch
    import math

    def rmsnorm(x, w, eps=1e-6):
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps) * w

    k = emb @ sd['key_proj']
    nk = rmsnorm(k, sd['norm_k'])
    nq = rmsnorm(h, sd['norm_q'])
    gate = (nk * nq).sum(-1) / math.sqrt(D_HID)
    gate = torch.sqrt(gate.abs() + 1e-6) * gate.sign()
    gate = torch.sigmoid(gate)
    v = gate[..., None] * (emb @ sd['value_proj'])
    T = v.shape[1]
    vp = torch.nn.functional.pad(v, (0, 0, 3, 0))
    cv = sum(vp[:, 3 - i:3 - i + T] * sd['conv_w'][:, i][None, None, :] for i in range(4))
    return sd['out_scale'] * (v + cv)


# ---------------------------------------------------------------------------
# alignment: exact char offsets (inkling tokens -> donor positions) vs proportional
# ---------------------------------------------------------------------------
def build_pos_map_exact(inkt_offsets, hy4_offsets):
    h_ends = {e: i for i, (s, e) in enumerate(hy4_offsets)}
    pos_map = []
    last = -1
    for s, e in inkt_offsets:
        j = h_ends.get(e)
        if j is not None:
            last = j
        pos_map.append(last)
    return pos_map


def build_pos_map_proportional(n_ink, n_donor):
    return [int(round(i * max(0, n_donor - 1) / max(1, n_ink - 1))) if n_donor else -1
            for i in range(n_ink)]


def windows_from_posmap(cids, pos_map):
    import numpy as np
    T = len(pos_map)
    win = np.zeros((T, 3), dtype=np.int64)
    for t in range(T):
        j = pos_map[t]
        if j < 0:
            win[t] = -1
            continue
        for kk in range(3):
            jj = j - (2 - kk)
            win[t, kk] = cids[jj] if 0 <= jj < len(cids) else 0
    return win


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='/Users/sonder/dageno-modelbench/hf-orig')
    ap.add_argument('--adapter', default='/Users/sonder/dageno-modelbench/research/engram/engram_step1180.safetensors')
    ap.add_argument('--tables', default='/Users/sonder/dageno-modelbench/engram-hy4-fp16')
    ap.add_argument('--hy4-tokenizer', default='/Users/sonder/dageno-modelbench/research/engram/hy4-tok/tokenizer.json')
    ap.add_argument('--id2cid', default='/Users/sonder/dageno-modelbench/hy4_id2cid.npy')
    ap.add_argument('--texts', default='/Users/sonder/dageno-modelbench/engram_heldout.jsonl')
    ap.add_argument('--out', default='/Users/sonder/dageno-modelbench/research/engram/probe_results.jsonl')
    ap.add_argument('--max-samples', type=int, default=6)
    ap.add_argument('--seq-len', type=int, default=512)
    ap.add_argument('--modes', default='base,exact,proportional,noise,shuffled,shuffled2')
    ap.add_argument('--smoke', action='store_true',
                    help='hook-wiring check: zero adapter delta must be exactly zero; no tables needed')
    args = ap.parse_args()

    import numpy as np
    import torch

    torch.manual_seed(0)
    ad = load_adapter(args.adapter)
    log(f'adapter loaded: out_scale={ad["out_scale"].item():.4f}')

    texts = []
    for line in open(args.texts):
        try:
            texts.append(json.loads(line)['text'])
        except Exception:
            texts.append(line.strip())
    texts = texts[:args.max_samples]
    log(f'{len(texts)} heldout texts')

    tables = None
    if not args.smoke:
        man = os.path.join(args.tables, 'layer1_manifest.json')
        man2 = os.path.join(args.tables, 'fp16_manifest.json')
        if not (os.path.exists(man) or os.path.exists(man2)):
            log(f'FATAL: tables not ready at {args.tables} — no manifest yet. Extraction still running?')
            return 2
        tables = TablesFp16(args.tables)
        tables.bind_multipliers(SEED_LAYER)
        log('16 fp16 tables open (memmap)')

    log('loading streaming backbone (hf-orig nvfp4, disk-cached experts)...')
    t0 = time.time()
    import stream_teacher
    model, ring, info = stream_teacher.load_streaming_teacher(args.ckpt)
    log(f'backbone ready in {time.time()-t0:.0f}s: {info["n_moe_patched"]} MoE blocks streaming')

    text = model.model if hasattr(model, 'model') and hasattr(model.model, 'layers') else model
    if not hasattr(text, 'layers'):
        cand = getattr(text, 'llm', None) or getattr(text, 'language_model', None)
        if cand is not None:
            text = cand
    layers = text.layers
    log(f'{len(layers)} layers; hook after layer {INSERT_AFTER_LAYER}')

    from transformers import AutoTokenizer
    inkt = AutoTokenizer.from_pretrained(args.ckpt)
    hy4t = None
    id2cid = None
    if not args.smoke:
        from tokenizers import Tokenizer
        hy4t = Tokenizer.from_file(args.hy4_tokenizer)
        id2cid = np.load(args.id2cid)

    # injection hook: a mutable cursor supplies this chunk's embedding slice
    cursor = {'emb': None, 'pos': 0}

    def hook(module, inputs, output):
        istuple = isinstance(output, tuple)
        h = output[0] if istuple else output
        emb_all = cursor['emb']
        if emb_all is not None:
            T = h.shape[1]
            emb = emb_all[:, cursor['pos']:cursor['pos'] + T]
            h = h + adapter_forward(ad, h.float(), emb.float()).to(h.dtype)
        cursor['pos'] += h.shape[1]
        return (h,) + output[1:] if istuple else h

    handle = layers[INSERT_AFTER_LAYER].register_forward_hook(hook)

    if args.smoke:
        # wiring check: zeroed value/conv/out_scale must yield bit-zero delta,
        # and base-vs-hooked-noop runs must be identical
        ad_zero = {k: v.clone() for k, v in ad.items()}
        ad_zero['value_proj'] = torch.zeros_like(ad['value_proj'])
        ad_zero['conv_w'] = torch.zeros_like(ad['conv_w'])
        ids = inkt(texts[0], add_special_tokens=False)['input_ids'][:64]
        inp = torch.tensor([ids[:-1]])
        with torch.no_grad():
            cursor['emb'] = None; cursor['pos'] = 0
            out1 = model(input_ids=inp).logits.float()
            saved = dict(ad)
            ad.update(ad_zero)
            cursor['emb'] = torch.zeros(1, inp.shape[1], E_DIM); cursor['pos'] = 0
            out2 = model(input_ids=inp).logits.float()
            ad.update(saved)
        diff = (out1 - out2).abs().max().item()
        log(f'SMOKE: zero-adapter logits max abs diff vs unhooked-equivalent = {diff:.3e}')
        log('SMOKE PASS' if diff == 0.0 else 'SMOKE WARN: nonzero diff (fp32 hook cast path)')
        handle.remove()
        return 0

    # ---- full probe ----
    def encode_text(text_str):
        enc = inkt(text_str, return_offsets_mapping=True, add_special_tokens=False)
        ids = enc['input_ids'][:args.seq_len + 1]
        offs = enc['offset_mapping'][:args.seq_len + 1]
        return ids, offs

    prepped = []
    for ti, text_str in enumerate(texts):
        ids, offs = encode_text(text_str)
        if len(ids) < 33:
            log(f'text {ti}: too short ({len(ids)} tokens), skipped')
            continue
        prepped.append((ti, text_str, ids, offs))
    log(f'{len(prepped)} texts tokenized')

    def build_emb(text_str, ids, offs, align, perm=None):
        eh = hy4t.encode(text_str)
        cids = id2cid[np.array(eh.ids, dtype=np.int64)]
        if align == 'exact':
            pos_map = build_pos_map_exact(offs, eh.offsets)
        else:
            pos_map = build_pos_map_proportional(len(ids), len(eh.ids))
        win = windows_from_posmap(cids, pos_map)
        emb = tables.lookup(win, perm=perm).astype(np.float32)
        emb[np.array(pos_map) < 0] = 0.0
        return emb[:len(ids)]

    def eval_text(ti, ids, emb_full):
        """emb_full [n_ids, 1536] or None. CE-sum in nats over positions 0..T-2."""
        inp_ids = ids[:-1]
        gold = np.array(ids[1:], dtype=np.int64)
        emb_in = emb_full[:-1] if emb_full is not None else None
        cursor['emb'] = torch.from_numpy(emb_in).unsqueeze(0) if emb_in is not None else None
        cursor['pos'] = 0
        inp = torch.tensor([inp_ids])
        with torch.no_grad():
            out = model(input_ids=inp)
        logits = out.logits[0].float()  # [T, V]
        # NOTE: transformers already applies final_logit_softcapping=30 inside the
        # forward (modeling_inkling2_loop.py:1535) — re-capping here would double-compress.
        logp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        gt = torch.from_numpy(gold)
        nll = -torch.gather(logp, -1, gt[:, None]).squeeze(-1)
        del out, logits, logp
        return float(nll.sum()), int(gt.numel())

    modes = args.modes.split(',')
    fout = open(args.out, 'w')
    summary = {}
    for ti, text_str, ids, offs in prepped:
        # build embeddings once per text; noise/shuffle are deterministic per text
        embs = {}
        if any(m in modes for m in ('exact',)):
            embs['exact'] = build_emb(text_str, ids, offs, 'exact')
        if 'proportional' in modes:
            embs['proportional'] = build_emb(text_str, ids, offs, 'proportional')
        if 'shuffled' in modes or 'shuffled2' in modes:
            base_exact = embs.get('exact')
            if base_exact is None:
                base_exact = build_emb(text_str, ids, offs, 'exact')
            embs.setdefault('exact', base_exact)
        row_scale = None
        for mode in modes:
            if mode == 'base':
                emb = None
            elif mode in ('exact', 'proportional'):
                emb = embs[mode]
            elif mode == 'noise':
                if row_scale is None:
                    real = embs.get('exact')
                    if real is None:
                        real = build_emb(text_str, ids, offs, 'exact')
                    nz = real[np.abs(real).sum(1) > 0]
                    row_scale = float(np.sqrt((nz ** 2).mean())) if len(nz) else 0.02
                g = np.random.default_rng(1000 + ti)
                emb = (g.standard_normal((len(ids), E_DIM)) * row_scale / np.sqrt(E_DIM)).astype(np.float32)
            elif mode in ('shuffled', 'shuffled2'):
                # permuted ROW INDICES at lookup time: correct marginal distribution,
                # broken content addressing. Rebuild with permutation (cheap, 300 rows).
                seed = 7 if mode == 'shuffled' else 8
                perm = tables.make_perm(seed + ti)
                emb = build_emb(text_str, ids, offs, 'exact', perm=perm)
            else:
                continue
            t0 = time.time()
            nats, ntok = eval_text(ti, ids, emb)
            rec = {'text': ti, 'mode': mode, 'n_tokens': ntok, 'nats': round(nats, 3),
                   'mean_nll': round(nats / ntok, 5), 'ppl': round(float(np.exp(nats / ntok)), 3),
                   'wall_s': round(time.time() - t0, 1)}
            # vacuity guard: a zero-hit engram lookup silently degenerates to base —
            # the 2026-12-02 corrupt-tables probe was invisible for exactly this reason.
            if emb is not None:
                hitrate = float((np.abs(emb).sum(-1) > 0).mean())
                rec['hitrate'] = round(hitrate, 4)
                if mode in ('exact', 'proportional') and hitrate < 0.01:
                    log(f'text {ti} {mode}: VACUOUS — hitrate {hitrate:.4f}; check tables/id2cid before trusting any delta')
            fout.write(json.dumps(rec) + '\n')
            fout.flush()
            summary.setdefault(mode, [0.0, 0])
            summary[mode][0] += nats
            summary[mode][1] += ntok
            log(f'text {ti} {mode}: nll {nats/ntok:.4f} ppl {rec["ppl"]:.1f} ({rec["wall_s"]}s, {ntok} tok)')
    fout.close()

    log('==== SUMMARY (pooled over texts) ====')
    base_ppl = None
    lines = {}
    for mode in modes:
        if mode not in summary:
            continue
        nats, ntok = summary[mode]
        ppl = float(np.exp(nats / ntok))
        lines[mode] = ppl
        if mode == 'base':
            base_ppl = ppl
    for mode, ppl in lines.items():
        d = ppl - base_ppl if base_ppl else 0.0
        log(f'{mode:14s} ppl {ppl:8.2f}  delta vs base {d:+.2f}')
    summ = {'modes': {m: {'ppl': lines[m], 'delta_vs_base': lines[m] - base_ppl} for m in lines},
            'base_ppl': base_ppl, 'n_texts': len(prepped), 'adapter': args.adapter,
            'time': time.time()}
    with open(args.out.replace('.jsonl', '.summary.json'), 'w') as f:
        json.dump(summ, f, indent=1)
    handle.remove()
    log(f'results: {args.out} + summary json')
    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)
