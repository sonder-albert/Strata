#!/usr/bin/env python3
"""Re-adjudication of the one-loop affine predictor (2611.37142) and floodgates gate-A
cross-token linear channel on CORRECTED pass-exit data (v2, tags 4/5/6 = true pass outputs).

v1 verdicts are voided: the v1 tap mislabeled prelude inputs as pass exits (identical by
construction). This probe answers the originally intended questions:
  Q-affine: pass-1-exit -> pass-2-exit affine map quality (same token, in-pass-axis prediction)
  Q-gateA : pass-1-exit(t) -> pass-1-exit(t+δ) linear predictability vs persistence
            (cross-token dynamics OF THE SHALLOW OUTPUT, the floodgates drafting channel)
Verdict keys (pre-registered, replacing the voided v1 verdicts):
  affine rel_l2 <= 0.35 and beats persistence by >= 0.15  => affine channel EXISTS, skip-pass worth engine test
  gateA ridge cos >= persistence cos + 0.15 at horizon 1  => cross-token channel exists in shallow output
"""
import numpy as np
import json, sys

path = '/Users/sonder/dageno-modelbench/research/oneloop/oneloop_tap_v2.npz'
try:
    z = np.load(path)
except Exception as e:
    print("v2 dataset missing:", e)
    sys.exit(1)
h1, h2, h3 = z['h_pass0_exit'], z['h_pass1_exit'], z['h_pass2_exit']
seq, pos = z['seq'], z['pos']
print(f"rows {len(h1)} distinct-check max|h1-h2| {np.abs(h1-h2).max():.3f} max|h2-h3| {np.abs(h2-h3).max():.3f}")

def cs(a, b):
    return float(((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)).mean())

def rel_l2(a, b):
    return float((np.linalg.norm(a - b, axis=1) / (np.linalg.norm(b, axis=1) + 1e-9)).mean())

def ridge_fit(X, Y, lam_frac=1e-3):
    Xm, Ym = X.mean(0, keepdims=True), Y.mean(0, keepdims=True)
    Xc, Yc = X - Xm, Y - Ym
    lam = lam_frac * np.trace(Xc.T @ Xc) / max(1, Xc.shape[1])
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(Xc.shape[1]), Xc.T @ Yc)
    return W, Xm, Ym

# seq-split
seqs = np.unique(seq)
rng = np.random.RandomState(0)
rng.shuffle(seqs)
ntr = int(len(seqs) * 0.7)
trset = set(seqs[:ntr].tolist())
tr = np.array([s in trset for s in seq])
te = ~tr

out = {'rows': int(len(h1)), 'train_rows': int(tr.sum()), 'test_rows': int(te.sum())}

# ---- Q-affine: pass1-exit -> pass2-exit (h2 -> h3) same-token ----
X_tr, Y_tr = h2[tr].astype(np.float64), h3[tr].astype(np.float64)
X_te, Y_te = h2[te].astype(np.float64), h3[te].astype(np.float64)
W, Xm, Ym = ridge_fit(X_tr, Y_tr)
pred = (X_te - Xm) @ W + Ym
out['affine'] = {'rel_l2': rel_l2(pred, Y_te), 'cos': cs(pred, Y_te),
                 'persistence_rel_l2': rel_l2(X_te, Y_te), 'persistence_cos': cs(X_te, Y_te),
                 'train_cos': cs((X_tr - Xm) @ W + Ym, Y_tr)}
print(f"AFFINE pass1->pass2: cos {out['affine']['cos']:.4f} rel_l2 {out['affine']['rel_l2']:.4f} | persistence cos {out['affine']['persistence_cos']:.4f} rel_l2 {out['affine']['persistence_rel_l2']:.4f} | train cos {out['affine']['train_cos']:.4f}")

# ---- Q-gateA: pass1-exit(t) -> pass1-exit(t+delta) cross-token ----
# build (seq,pos)-indexed rows of pass-1 exit
key = {}
for i in range(len(h2)):
    key[(int(seq[i]), int(pos[i]))] = h2[i]
rows = []
for (s, p), h in key.items():
    for delta in (1, 2, 4):
        if (s, p + delta) in key:
            rows.append((s, p, delta, h, key[(s, p + delta)]))
gatea = {}
for delta in (1, 2, 4):
    sub = [r for r in rows if r[2] == delta]
    if len(sub) < 100:
        continue
    Xall = np.stack([r[3] for r in sub]).astype(np.float64)
    Yall = np.stack([r[4] for r in sub]).astype(np.float64)
    sseq = np.array([r[0] for r in sub])
    trm = np.array([s in trset for s in sseq])
    tem = ~trm
    if trm.sum() < 100 or tem.sum() < 30:
        continue
    W2, Xm2, Ym2 = ridge_fit(Xall[trm], Yall[trm])
    pred2 = (Xall[tem] - Xm2) @ W2 + Ym2
    gatea[f't+{delta}'] = {'ridge_cos': cs(pred2, Yall[tem]),
                           'persistence_cos': cs(Xall[tem], Yall[tem]),
                           'n_test': int(tem.sum())}
    print(f"GATEA t+{delta}: ridge cos {gatea[f't+{delta}']['ridge_cos']:.4f} vs persistence {gatea[f't+{delta}']['persistence_cos']:.4f} (n={tem.sum()})")
out['gatea'] = gatea

# verdicts
v = []
a = out['affine']
if a['rel_l2'] <= 0.35 and (a['persistence_rel_l2'] - a['rel_l2']) >= 0.15:
    v.append('AFFINE CHANNEL EXISTS: skip-pass engine test justified')
elif a['rel_l2'] > 0.6 or (a['persistence_rel_l2'] - a['rel_l2']) < 0.05:
    v.append('AFFINE DEAD on correct pass-exit data')
else:
    v.append('AFFINE INCONCLUSIVE')
if gatea.get('t+1') and gatea['t+1']['ridge_cos'] >= gatea['t+1']['persistence_cos'] + 0.15:
    v.append('CROSS-TOKEN channel exists in shallow output (gate-A FLIPS positive)')
elif gatea.get('t+1') and gatea['t+1']['ridge_cos'] < gatea['t+1']['persistence_cos'] + 0.02:
    v.append('CROSS-TOKEN linear channel dead in shallow output (gate-A confirmed, now on correct data)')
else:
    v.append('GATE-A INCONCLUSIVE')
out['verdicts'] = v
for x in v:
    print('VERDICT:', x)
json.dump(out, open('/Users/sonder/dageno-modelbench/research/affine-pass-probe-v2.json', 'w'), indent=1)
print('saved research/affine-pass-probe-v2.json')
