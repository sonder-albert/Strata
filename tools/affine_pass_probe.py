#!/usr/bin/env python3
"""One-loop affine predictor probe (arxiv 2611.37142 replication, offline, no GPU).

Paper claim: a closed-form affine map from pass-1 exit hidden predicts pass-2 penultimate
state well enough that skipping the middle pass costs almost nothing (77->115/128 on
Inkling synthetic CoT). This is SAME-TOKEN cross-pass prediction — orthogonal to the
floodgates gate-A CROSS-TOKEN death verdict.

Measure on the v1 tap set (h_pass0/1/2_exit, seq-split train/test):
  1. ridge with bias (affine): h2 ~ W h1 + b, closed form
  2. baselines: persistence (h2 ~ h1), linear-no-bias (h2 ~ W h1), from-pass0 affine (h2 ~ W h0 + b)
  3. metrics: per-dim cosine, relative L2 error, top-direction alignment
Verdict key (pre-registered):
  affine rel-L2 <= 0.3 AND affine beats persistence by >= 0.15 rel-L2 reduction
    => predictor channel exists; engine-side skip-pass experiment justified (FP-Solve variant)
  affine rel-L2 > 0.6 or ~= persistence => affine probe dead on Inkling v1 tap; paper's
    synthetic-CoT regime doesn't transfer to natural greedy streams
"""
import numpy as np
import json

z = np.load('/Users/sonder/dageno-modelbench/research/oneloop/oneloop_tap_v1.npz')
h0, h1, h2 = z['h_pass0_exit'], z['h_pass1_exit'], z['h_pass2_exit']
seq = z['seq']
seqs = np.unique(seq)
rng = np.random.RandomState(0)
rng.shuffle(seqs)
n_tr = int(len(seqs) * 0.7)
tr_seq, te_seq = set(seqs[:n_tr].tolist()), set(seqs[n_tr:].tolist())
tr = np.array([s in tr_seq for s in seq])
te = ~tr
print(f"train rows {tr.sum()} test rows {te.sum()} seqs {len(seqs)} ({n_tr} train)")

def ridge_fit(X, Y, lam=1e-3, bias=True):
    if bias:
        Xm = X.mean(axis=0, keepdims=True)
        Ym = Y.mean(axis=0, keepdims=True)
        Xc, Yc = X - Xm, Y - Ym
    else:
        Xc, Yc, Xm, Ym = X, Y, 0.0, 0.0
    XtX = Xc.T @ Xc + lam * np.trace(Xc.T @ Xc) / Xc.shape[1] * np.eye(Xc.shape[1])
    W = np.linalg.solve(XtX, Xc.T @ Yc)  # [dx, dy]
    return W, Xm, Ym

def eval_pred(Yhat, Y):
    diff = Yhat - Y
    rel_l2 = float(np.linalg.norm(diff, axis=1).mean() / np.linalg.norm(Y, axis=1).mean())
    cos = float((Yhat * Y).sum(1) / (np.linalg.norm(Yhat, axis=1) * np.linalg.norm(Y, axis=1) + 1e-9)).mean() if False else float(((Yhat * Y).sum(1) / (np.linalg.norm(Yhat, axis=1) * np.linalg.norm(Y, axis=1) + 1e-9)).mean())
    return rel_l2, cos

out = {}
X_tr, X_te = h1[tr].astype(np.float64), h1[te].astype(np.float64)
Y_tr, Y_te = h2[tr].astype(np.float64), h2[te].astype(np.float64)

# affine h1 -> h2
W, Xm, Ym = ridge_fit(X_tr, Y_tr, bias=True)
pred = (X_te - Xm) @ W + Ym
out['affine_h1'] = eval_pred(pred, Y_te)
# linear no-bias
W2, _, _ = ridge_fit(X_tr, Y_tr, bias=False)
pred2 = X_te @ W2
out['linear_h1'] = eval_pred(pred2, Y_te)
# persistence
out['persistence_h1'] = eval_pred(X_te, Y_te)
# affine from pass0 (control: is pass1 even needed?)
X0_tr, X0_te = h0[tr].astype(np.float64), h0[te].astype(np.float64)
W0, X0m, Ym0 = ridge_fit(X0_tr, Y_tr, bias=True)
pred0 = (X0_te - X0m) @ W0 + Ym0
out['affine_h0'] = eval_pred(pred0, Y_te)
# persistence from pass0
out['persistence_h0'] = eval_pred(X0_te, Y_te)

# train-fit sanity (in-sample): if train error is also high, channel is absent not overfit
pred_tr = (X_tr - Xm) @ W + Ym
out['affine_h1_train'] = eval_pred(pred_tr, Y_tr)

for k, (rl, cs) in out.items():
    print(f"{k}: rel_l2={rl:.4f} cos={cs:.4f}")

verdict = []
al2 = out['affine_h1'][0]
pl2 = out['persistence_h1'][0]
if al2 <= 0.3 and (pl2 - al2) >= 0.15:
    verdict.append("PREDICTOR CHANNEL EXISTS: engine-side skip-pass experiment justified")
elif al2 > 0.6 or abs(pl2 - al2) < 0.05:
    verdict.append("AFFINE DEAD on v1 tap: synthetic-CoT regime does not transfer")
else:
    verdict.append("INCONCLUSIVE: partial channel, check per-position breakdown before investing")
out['verdict'] = verdict[0]
print()
print("VERDICT:", verdict[0])
json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in out.items()},
          open('/Users/sonder/dageno-modelbench/research/affine-pass-probe-v1.json', 'w'), indent=1)
print("saved research/affine-pass-probe-v1.json")
