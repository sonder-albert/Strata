"""EcoSpec token-identity ablation (2026-12-13) — the decisive corrected-join followup.

Motivation: arXiv 2612.13265 (verified real) reports ~90% next-token routing
predictability BUT 'the remainder depends on tokens not yet sampled' — and q33
established routing is token-identity-driven. Our latent-only predictor died
below random baseline. The mechanistic hypothesis: the 256-dim draft latent
loses token identity, and identity IS the signal. In speculative decoding the
draft token is self-produced, so conditioning on it is legitimate draft-time
information — no verify-time leakage.

Arms (same architecture, same split, same training):
  A  latent only                 (the dead baseline, re-measured)
  B  tok-embedding only          (is identity sufficient alone?)
  C  latent + tok-embedding      (the candidate resurrection)
Gates unchanged: recall@16 >= 0.7 AND rowhot Jaccard@16 >= 0.6 vs random
baseline 0.656/—. Verdict per arm. This is a clean falsifiable A/B.
"""
import json, os, time

import numpy as np
import torch
import torch.nn as nn

def unpack_multihot(Yh):
    n, nv, _ = Yh.shape
    out = np.zeros((n, nv, 128), dtype=np.float32)
    for b in range(16):
        bits = Yh[:, :, b]
        for k in range(8):
            out[:, :, b * 8 + k] = ((bits >> k) & 1).astype(np.float32)
    return out

class Predictor(nn.Module):
    def __init__(self, use_lat, use_tok, nv=48, ne=128, vocab=200064, tdim=128):
        super().__init__()
        self.use_lat, self.use_tok = use_lat, use_tok
        din = (256 if use_lat else 0) + (tdim if use_tok else 0)
        self.emb = nn.Embedding(vocab, tdim) if use_tok else None
        self.trunk = nn.Sequential(nn.Linear(din, 1024), nn.GELU(), nn.Linear(1024, 1024), nn.GELU())
        self.multi_hot = nn.Linear(1024, nv * ne)
        self.marginal = nn.Linear(1024, 1)
        self.nv, self.ne = nv, ne

    def forward(self, xlat, xtok):
        feats = []
        if self.use_lat:
            feats.append(xlat)
        if self.use_tok:
            feats.append(self.emb(xtok))
        h = self.trunk(torch.cat(feats, dim=-1))
        return self.multi_hot(h).view(-1, self.nv, self.ne), self.marginal(h).squeeze(-1)

def run_arm(nd, arm, use_lat, use_tok, Xtr, Xho, Ttr, Tho, Ytr, Yho, Mtr, Mho, mu, sd, dev):
    model = Predictor(use_lat, use_tok).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()
    mse = nn.MSELoss(reduction='none')
    Xtr_t = torch.tensor((Xtr - mu) / sd, device=dev)
    Xho_t = torch.tensor((Xho - mu) / sd, device=dev)
    Ttr_t = torch.tensor(Ttr, device=dev).long().clamp(0, 200063)
    Tho_t = torch.tensor(Tho, device=dev).long().clamp(0, 200063)
    Ytr_t = torch.tensor(Ytr, device=dev)
    Yho_t = torch.tensor(Yho, device=dev)
    mtr = torch.tensor(Mtr.sum(-1), device=dev)
    mho = torch.tensor(Mho.sum(-1), device=dev)
    bs = 512
    ntr = len(Xtr_t)
    t0 = time.time()
    for ep in range(120):
        perm = torch.randperm(ntr, device=dev)
        for i in range(0, ntr, bs):
            idx = perm[i:i + bs]
            logits, mhat = model(Xtr_t[idx], Ttr_t[idx])
            loss = bce(logits, Ytr_t[idx]) + 0.05 * mse(mhat, mtr[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        rec = {8: [], 16: [], 32: []}
        jacs16 = []
        for i in range(0, len(Xho_t), 1024):
            logits, mhat = model(Xho_t[i:i + 1024], Tho_t[i:i + 1024])
            true = Yho_t[i:i + 1024]
            true_bin = (true > 0.5)
            for kk in (8, 16, 32):
                topk = torch.topk(logits, kk, dim=-1).indices
                hit = torch.zeros_like(true)
                for j in range(kk):
                    hit.scatter_(-1, topk[:, :, j:j + 1], 1.0)
                covered = (hit * true_bin).sum(-1)
                total = true_bin.sum(-1).clamp(min=1)
                rec[kk].append((covered / total).mean().item())
            top16 = torch.topk(logits, 16, dim=-1).indices
            pred = torch.zeros_like(true)
            for j in range(16):
                pred.scatter_(-1, top16[:, :, j:j + 1], 1.0)
            inter = (pred * true_bin).sum(-1)
            union = ((pred + true_bin) > 0).float().sum(-1).clamp(min=1)
            jacs16.append((inter / union).mean().item())
    return {
        'arm': arm,
        'recall_at8': round(float(np.mean(rec[8])), 4),
        'recall_at16': round(float(np.mean(rec[16])), 4),
        'recall_at32': round(float(np.mean(rec[32])), 4),
        'rowhot_jaccard16': round(float(np.mean(jacs16)), 4),
        'train_seconds': round(time.time() - t0, 1),
    }

def main():
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print('device:', dev, flush=True)
    rep = {}
    for nd in (1, 3, 6):
        d = np.load(f'/tmp/ecospec_dataset.nd{nd}.npz')
        X = d['X'].astype(np.float32)
        T = d['Toks'].astype(np.int64)
        Y = unpack_multihot(d['Y_rowhot'])
        M = d['Y_marginal'].astype(np.float32)
        n = len(X)
        cut = int(n * 0.88)
        Xtr, Xho = X[:cut], X[cut:]
        Ttr, Tho = T[:cut], T[cut:]
        Ytr, Yho = Y[:cut], Y[cut:]
        Mtr, Mho = M[:cut], M[cut:]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        arms = {}
        for arm, ul, ut in (('A-latent-only', True, False),
                            ('B-token-only', False, True),
                            ('C-latent+token', True, True)):
            print(f'nd{nd} arm {arm}...', flush=True)
            arms[arm] = run_arm(nd, arm, ul, ut, Xtr, Xho, Ttr, Tho, Ytr, Yho, Mtr, Mho, mu, sd, dev)
            print(' ->', arms[arm], flush=True)
        rep[f'nd{nd}'] = arms
    json.dump(rep, open('/tmp/ecospec_tokabl_report.json', 'w'), indent=1)

if __name__ == '__main__':
    main()
