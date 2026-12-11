#!/usr/bin/env python3
"""oneloop_ctx_probe.py — sequence-context probe for the one-loop adapter question.

Question (arXiv 2611.37142 adaptation for Inkling-2-Mini's fixed multi-pass loop):
can a causal, cross-token attention model predict the pass-2 exit hidden state
h_pass2_exit[t] from the pass-1 exit hidden states of the SAME generation up to
and including position t, h_pass1_exit[<=t]?  The within-token linear floor is
cos ~0.52 (ridge_baseline_v1.json) and a pointwise CPU MLP plateaus at ~0.6; the
paper claims the decisive variable is sequence context, so this script trains:

  ctx  — a small causal-masked transformer encoder over the pass-1 exit sequence,
         zero-init output head (starts at the per-feature mean predictor).
  mlp  — a pointwise MLP control of the same parameter magnitude, trained and
         evaluated on the identical sequence split.

Leakage control: the train/test split is by GENERATION (seq id), never by row —
rows of one sequence are highly correlated and a row-level split would inflate
every number here.  The split is stratified so both the short (~64-row) and the
long (~400-row) generations are represented in train and test.

Checkpoint selection uses validation sequences carved out of the TRAIN side
only; the test sequences are touched exactly once, for the final report.

Known dataset limitation (carried into every conclusion): v1 taps cover
positions ~11-89 for the short generations and only reach ~431 for three long
ones.  Nothing here measures long-context behavior.

Usage:
  oneloop_ctx_probe.py [--data oneloop_tap_v1.npz] [--epochs 200] [--device mps]
                       [--json-out ctx_probe_v1.json] [--md-out ctx-probe-v1.md]
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def load_sequences(path):
    """Return list of dicts {seq, x [T,2304], y [T,2304], pos [T]}, sorted by pos."""
    z = np.load(path)
    seqs = []
    for s in sorted(np.unique(z['seq']).tolist()):
        m = z['seq'] == s
        order = np.argsort(z['pos'][m])
        seqs.append({
            'seq': int(s),
            'x': z['h_pass1_exit'][m][order].astype(np.float32),
            'y': z['h_pass2_exit'][m][order].astype(np.float32),
            'pos': z['pos'][m][order].astype(np.int32),
        })
    return seqs


def split_sequences(seqs, seed=0, test_frac=0.20, n_val=3):
    """Stratified by-generation split.  Long generations (>=200 rows) dominate the
    row count, so they are stratified separately: exactly one lands in test.
    Validation sequences come out of the train shorts only (both train longs stay
    in train — with only two of them, val cannot represent them anyway; recorded
    in the report)."""
    rng = np.random.default_rng(seed)
    longs = [s for s in seqs if len(s['pos']) >= 200]
    shorts = [s for s in seqs if len(s['pos']) < 200]
    rng.shuffle(longs)
    rng.shuffle(shorts)

    test = longs[:1]
    n_test_short = max(1, round(len(shorts) * test_frac))
    test = test + shorts[:n_test_short]
    rest_short = shorts[n_test_short:]
    val = rest_short[:n_val]
    train = longs[1:] + rest_short[n_val:]
    names = lambda lst: sorted(int(s['seq']) for s in lst)
    return train, val, test, {
        'train_seqs': names(train), 'val_seqs': names(val), 'test_seqs': names(test),
        'train_rows': int(sum(len(s['pos']) for s in train)),
        'val_rows': int(sum(len(s['pos']) for s in val)),
        'test_rows': int(sum(len(s['pos']) for s in test)),
    }


def batchify(seqs, x_mean, x_std, y_mean, y_scale, device):
    """Pad a list of sequences into normed tensors.
    Returns x,y in normalized space plus y_raw and mask (True=valid)."""
    B = len(seqs)
    T = max(len(s['pos']) for s in seqs)
    H = seqs[0]['x'].shape[1]
    x = torch.zeros(B, T, H)
    y = torch.zeros(B, T, H)
    yr = torch.zeros(B, T, H)
    mask = torch.zeros(B, T, dtype=torch.bool)
    pos = torch.zeros(B, T, dtype=torch.long)
    for i, s in enumerate(seqs):
        L = len(s['pos'])
        xn = (torch.from_numpy(s['x']) - x_mean.cpu()) / x_std.cpu()
        yn = (torch.from_numpy(s['y']) - y_mean.cpu()) / y_scale
        x[i, :L] = xn
        y[i, :L] = yn
        yr[i, :L] = torch.from_numpy(s['y'])
        mask[i, :L] = True
        pos[i, :L] = torch.arange(L)
    return (x.to(device), y.to(device), yr.to(device),
            mask.to(device), pos.to(device))


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------

class CtxPredictor(nn.Module):
    """Causal transformer over the pass-1 exit sequence.
    in_proj -> +pos-emb -> L x pre-norm encoder layer (causal mask) -> LN ->
    zero-init linear back to hidden dim.  Zero-init means step 0 is the train-set
    mean predictor, a sane prior given persistence cos(h1,h3) ~ 0.11: copying the
    input is NOT a useful prior here, so there is deliberately no skip connection
    from input to output."""

    def __init__(self, hidden=2304, d_model=384, layers=4, nhead=8, ff=512, max_len=512):
        super().__init__()
        self.in_proj = nn.Linear(hidden, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff,
            dropout=0.1, activation='gelu', batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=layers)
        self.ln = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, hidden)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, positions):
        T = x.shape[1]
        z = self.in_proj(x) + self.pos_emb(positions)
        mask = torch.triu(torch.full((T, T), float('-inf'), device=x.device), diagonal=1)
        z = self.enc(z, mask=mask)
        return self.out(self.ln(z))


class MlpControl(nn.Module):
    """Pointwise control: same parameter magnitude, zero cross-token information.
    Any ctx-minus-mlp gap is then attributable to sequence context, not capacity."""

    def __init__(self, hidden=2304, width=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, width), nn.GELU(),
            nn.Linear(width, width), nn.GELU(),
        )
        self.out = nn.Linear(width, hidden)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, positions=None):
        return self.out(self.net(x))


def count_params(m):
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------------------
# train / eval
# ---------------------------------------------------------------------------

def evaluate(model, batches, y_mean, y_scale):
    """Mean per-token cosine in RAW hidden units (comparable to ridge_baseline_v1),
    plus relative residual.  Batches are pre-built (dataset is tiny)."""
    model.eval()
    cos_all, rr_all, pos_all = [], [], []
    with torch.no_grad():
        for x, y, yr, mask, pos, seqpos in batches:
            pred_n = model(x, pos)
            pred = pred_n * y_scale + y_mean
            num = (pred * yr).sum(-1)
            den = pred.norm(dim=-1) * yr.norm(dim=-1) + 1e-30
            cos = num / den
            rr = (pred - yr).norm(dim=-1) / (yr.norm(dim=-1) + 1e-30)
            cos_all.append(cos[mask].cpu())
            rr_all.append(rr[mask].cpu())
            pos_all.append(seqpos[mask].cpu())
    cos = torch.cat(cos_all).numpy()
    rr = torch.cat(rr_all).numpy()
    pos = torch.cat(pos_all).numpy()
    return cos, rr, pos


def train_model(model, train_batches, val_batches, y_mean, y_scale, device,
                epochs, lr, max_wall, log_every=10):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(0)
    hist = []
    best = {'val_cos': -1.0, 'epoch': -1, 'state': None}
    t0 = time.time()
    truncated = False
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(train_batches))
        tot_loss, tot_tok = 0.0, 0
        for bi in order:
            x, y, yr, mask, pos, _ = train_batches[bi]
            pred = model(x, pos)
            se = ((pred - y) ** 2).mean(-1)
            loss = (se * mask).sum() / mask.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.detach()) * int(mask.sum())
            tot_tok += int(mask.sum())
        sched.step()
        if (ep + 1) % log_every == 0 or ep == epochs - 1:
            vc, _, _ = evaluate(model, val_batches, y_mean, y_scale)
            vcos = float(vc.mean())
            hist.append({'epoch': ep + 1, 'train_loss': round(tot_loss / max(1, tot_tok), 5),
                         'val_cos': round(vcos, 4)})
            if vcos > best['val_cos']:
                best = {'val_cos': vcos, 'epoch': ep + 1,
                        'state': {k: v.detach().clone() for k, v in model.state_dict().items()}}
        if time.time() - t0 > max_wall * 60:
            truncated = True
            break
    if best['state'] is not None:
        model.load_state_dict(best['state'])
    return hist, best, truncated, time.time() - t0


def pos_decay(cos, pos, binwidth=16):
    """Mean cosine per position bin — the 'does prediction degrade deeper into the
    generation' curve."""
    out = []
    for lo in range(0, int(pos.max()) + binwidth, binwidth):
        m = (pos >= lo) & (pos < lo + binwidth)
        if m.sum() >= 3:
            out.append({'pos_lo': int(lo), 'pos_hi': int(lo + binwidth),
                        'n': int(m.sum()), 'cos_mean': round(float(cos[m].mean()), 4)})
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/Users/sonder/dageno-modelbench/research/oneloop/oneloop_tap_v1.npz')
    ap.add_argument('--json-out', default='/Users/sonder/dageno-modelbench/research/oneloop/ctx_probe_v1.json')
    ap.add_argument('--md-out', default='/Users/sonder/dageno-modelbench/research/oneloop/ctx-probe-v1.md')
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--d-model', type=int, default=384)
    ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--ff', type=int, default=512)
    ap.add_argument('--mlp-width', type=int, default=800)
    ap.add_argument('--batch-seqs', type=int, default=6)
    ap.add_argument('--device', default='mps')
    ap.add_argument('--max-wall-min', type=float, default=25.0)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # device: prefer MPS but verify with a real op — the host GPU is shared with a
    # long-running process and a wedged MPS must not kill the probe.
    device = 'cpu'
    if args.device == 'mps' and torch.backends.mps.is_available():
        try:
            (torch.ones(8, device='mps') * 2).cpu()
            device = 'mps'
        except Exception as e:  # noqa: BLE001 — any MPS failure demotes to CPU
            print('MPS smoke op failed (%s); falling back to CPU' % e)

    t_start = time.time()
    seqs = load_sequences(args.data)
    train_s, val_s, test_s, split_meta = split_sequences(seqs, seed=args.seed)

    # normalization stats from TRAIN rows only (no test statistics anywhere).
    xtr = np.concatenate([s['x'] for s in train_s])
    ytr = np.concatenate([s['y'] for s in train_s])
    x_mean = torch.from_numpy(xtr.mean(0)).float()
    x_std = torch.from_numpy(xtr.std(0) + 1e-6).float()
    y_mean = torch.from_numpy(ytr.mean(0)).float()
    y_scale = float(np.sqrt(((ytr - ytr.mean(0)) ** 2).mean()))
    x_mean, x_std, y_mean = x_mean.to(device), x_std.to(device), y_mean.to(device)

    def make_batches(lst):
        out = []
        for i in range(0, len(lst), args.batch_seqs):
            chunk = lst[i:i + args.batch_seqs]
            x, y, yr, mask, pos = batchify(chunk, x_mean, x_std, y_mean, y_scale, device)
            # absolute positions (for the decay curve), padded alongside
            B, T = mask.shape
            sp = torch.zeros(B, T, dtype=torch.long)
            for j, s in enumerate(chunk):
                sp[j, :len(s['pos'])] = torch.from_numpy(s['pos'].astype(np.int64))
            out.append((x, y, yr, mask, pos, sp.to(device)))
        return out

    train_b = make_batches(train_s)
    val_b = make_batches(val_s)
    test_b = make_batches(test_s)

    ctx = CtxPredictor(d_model=args.d_model, layers=args.layers, ff=args.ff).to(device)
    mlp = MlpControl(width=args.mlp_width).to(device)
    print('device=%s ctx_params=%d mlp_params=%d' % (device, count_params(ctx), count_params(mlp)), flush=True)

    results = {'device': device, 'split': split_meta,
               'ctx_params': count_params(ctx), 'mlp_params': count_params(mlp),
               'config': vars(args)}
    for name, model in (('ctx', ctx), ('mlp', mlp)):
        hist, best, trunc, secs = train_model(
            model, train_b, val_b, y_mean, y_scale, device,
            epochs=args.epochs, lr=args.lr, max_wall=args.max_wall_min)
        cos, rr, pos = evaluate(model, test_b, y_mean, y_scale)
        ctr, rtr, _ = evaluate(model, train_b, y_mean, y_scale)
        results[name] = {
            'test_cos_mean': round(float(cos.mean()), 4),
            'test_cos_p10': round(float(np.quantile(cos, 0.1)), 4),
            'test_cos_p90': round(float(np.quantile(cos, 0.9)), 4),
            'test_relresid_mean': round(float(rr.mean()), 4),
            'train_cos_mean': round(float(ctr.mean()), 4),
            'best_val_cos': round(best['val_cos'], 4),
            'best_val_epoch': best['epoch'],
            'truncated_by_wallclock': trunc,
            'train_seconds': round(secs, 1),
            'history': hist,
            'test_pos_decay': pos_decay(cos, pos),
        }
        print('%s: test_cos=%.4f train_cos=%.4f best_val=%.4f@%d (%.0fs%s)' % (
            name, results[name]['test_cos_mean'], results[name]['train_cos_mean'],
            best['val_cos'], best['epoch'], secs, ' TRUNCATED' if trunc else ''), flush=True)

    # reference floor measured on the same test rows: persistence h3 = h1
    yr = np.concatenate([b[2][b[3]].cpu().numpy() for b in test_b])
    xr = []
    for b in test_b:
        xraw = (b[0] * x_std + x_mean)  # un-normalize inputs
        xr.append(xraw[b[3]].cpu().numpy())
    xr = np.concatenate(xr)
    num = (xr * yr).sum(-1)
    pers = num / (np.linalg.norm(xr, axis=-1) * np.linalg.norm(yr, axis=-1) + 1e-30)
    results['persistence_test_cos_mean'] = round(float(pers.mean()), 4)
    results['ridge_floor_reference'] = 0.5231  # ridge_baseline_v1.json, row-shuffled split
    results['dataset_caveat'] = (
        'v1 taps: 20 generations cover only pos ~11-89 (64 rows each); 3 long '
        'generations reach pos ~431. Verdicts here are SHORT-SEQUENCE verdicts; '
        'long-context one-loop behavior needs the v2 long-sequence dataset.')
    results['wall_seconds_total'] = round(time.time() - t_start, 1)

    with open(args.json_out, 'w') as f:
        json.dump(results, f, indent=1)
    print('wrote', args.json_out)

    # markdown report — the decision document, kept next to the json.
    c, m = results['ctx'], results['mlp']
    lines = []
    lines.append('# One-loop context probe v1 — causal-attention pass1→pass2 prediction\n')
    lines.append('Question: can a causal cross-token attention model predict `h_pass2_exit[t]` '
                 'from `h_pass1_exit[<=t]` within the same generation? Floors: within-token ridge '
                 'cos 0.523 (row-shuffled), persistence cos %.3f on these test rows, prior pointwise '
                 'MLP probe ~0.6.\n' % results['persistence_test_cos_mean'])
    lines.append('## Split discipline\n')
    lines.append('- By **generation**, never by row: train seqs %s (%d rows), val seqs %s (%d rows, '
                 'checkpoint selection only), test seqs %s (%d rows, touched once).\n'
                 % (split_meta['train_seqs'], split_meta['train_rows'], split_meta['val_seqs'],
                    split_meta['val_rows'], split_meta['test_seqs'], split_meta['test_rows']))
    lines.append('- Stratified: the three ~400-row generations dominate rows, so exactly one is in '
                 'test, two in train.\n')
    lines.append('## Results (test, per-token cosine, raw hidden units)\n')
    lines.append('| model | params | test cos mean | p10 | p90 | relresid | train cos | best val cos @ epoch |')
    lines.append('|---|---|---|---|---|---|---|---|')
    for key, label in (('ctx', 'causal transformer'), ('mlp', 'pointwise MLP control')):
        r = results[key]
        lines.append('| %s | %.2fM | **%.4f** | %.4f | %.4f | %.4f | %.4f | %.4f @ %d |' % (
            label, results[key + '_params'] / 1e6, r['test_cos_mean'], r['test_cos_p10'],
            r['test_cos_p90'], r['test_relresid_mean'], r['train_cos_mean'],
            r['best_val_cos'], r['best_val_epoch']))
    lines.append('')
    lines.append('ctx − mlp = **%+.4f** — this gap is the isolated value of sequence context '
                 '(same split, same magnitude of capacity, same training recipe).\n'
                 % (c['test_cos_mean'] - m['test_cos_mean']))
    lines.append('## Per-position decay (test, ctx model, mean cos per 16-position bin)\n')
    lines.append('| pos bin | n | cos mean |')
    lines.append('|---|---|---|')
    for b in c['test_pos_decay']:
        lines.append('| %d-%d | %d | %.4f |' % (b['pos_lo'], b['pos_hi'], b['n'], b['cos_mean']))
    lines.append('')
    lines.append('## Caveat — this is a short-sequence verdict\n')
    lines.append(results['dataset_caveat'] + '\n')
    lines.append('## Repro\n')
    lines.append('`%s` — torch %s, device %s, %.0fs total wall. Config in ctx_probe_v1.json.\n'
                 % (__file__, torch.__version__, device, results['wall_seconds_total']))
    with open(args.md_out, 'w') as f:
        f.write('\n'.join(lines))
    print('wrote', args.md_out)


if __name__ == '__main__':
    main()
