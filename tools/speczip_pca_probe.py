#!/usr/bin/env python3
"""SpecZip pre-decision probe: cross-pass PCA structure of Inkling hidden taps.

wave87 SpecZip (2611.35534) risk item: is the pass dimension of Inkling hidden
states orthogonal enough that per-pass PCA bases are required (cache cost x3),
or do the passes share a dominant subspace (single basis suffices)?

Method: stream distill_windows.npz windows in chunks, accumulate per-pass
second moments XtX over generated-token positions only, eigensolve in float64,
then measure cross-pass subspace alignment by projecting pass-j data variance
onto pass-i top-k eigenspaces.

Decision rule (pre-registered in wave87):
  shared basis viable  <=>  mean off-diagonal retained-variance ratio at k covering 90% own variance >= 0.90
"""
import zipfile, json, sys
import numpy as np

NPZ = '/Users/sonder-modelbench/distill-windows-out/distill_windows.npz'
NPZ = '/Users/sonder/dageno-modelbench/distill-windows-out/distill_windows.npz'
OUT = '/tmp/speczip_pca_probe.json'

def main():
    z = zipfile.ZipFile(NPZ)
    # mmap-free streaming: numpy can read npy from zip only fully; instead use np.lib.format then copy chunk rows.
    # taps.npy is raw npy inside zip (stored, not compressed?) - check compression.
    info = z.getinfo('taps.npy')
    print('compress_type', info.compress_type, 'size', info.file_size / 1e9, 'GB', flush=True)
    # Load is_generated mask fully (tiny) and src for context
    gen = np.load(z.open('is_generated.npy'))  # (3000,77) bool
    print('generated frac', gen.mean(), flush=True)

    # stream taps: npy inside zip is one flat record; read in chunks of rows
    f = z.open('taps.npy')
    magic = f.read(6); ver = f.read(2)
    hlen = int.from_bytes(f.read(2), 'little')
    hdr = f.read(hlen)
    # shape (3000,77,4,2304) float32, C-order
    W, P, T, D = 3000, 77, 4, 2304
    row_bytes = P * T * D * 4  # one window
    chunk = 50  # windows per chunk -> 50*77*4*2304*4 = 141MB per chunk read
    XtX = np.zeros((T, D, D), dtype=np.float64)
    n_tot = np.zeros(T, dtype=np.int64)
    nw = 0
    while True:
        raw = f.read(chunk * row_bytes)
        if not raw:
            break
        nrows = len(raw) // row_bytes
        if nrows == 0:
            break
        arr = np.frombuffer(raw[:nrows*row_bytes], dtype=np.float32).reshape(nrows, P, T, D)
        mask = gen[nw:nw+nrows]  # (nrows,77)
        idx = np.nonzero(mask)
        sel = arr[idx[0], idx[1], :, :]  # (nsel, T, D) generated positions only
        for t in range(T):
            X = sel[:, t, :].astype(np.float64)
            XtX[t] += X.T @ X
            n_tot[t] += X.shape[0]
        nw += nrows
        if nw % 500 < chunk:
            print(f'windows {nw} sel_tot {n_tot}', flush=True)
        if nrows < chunk:
            break
    print('done accumulate', nw, 'windows', n_tot, flush=True)

    # eigensolve per pass
    eigvecs = []
    spectra = []
    for t in range(T):
        C = XtX[t] / max(n_tot[t], 1)
        w, V = np.linalg.eigh(C)  # ascending
        w = w[::-1]; V = V[:, ::-1]
        spectra.append(w)
        eigvecs.append(V)
    # subspace alignment: for pair (i,j), project pass-j raw second moment into pass-i topk space:
    # retained ratio r(i,j,k) = tr(Vi_k^T C_j Vi_k) / tr(C_j)
    Cn = [XtX[t] / max(n_tot[t], 1) for t in range(T)]
    totalvar = [float(np.trace(Cn[t])) for t in range(T)]
    ks = [32, 64, 128, 256]
    align = {}
    for i in range(T):
        for j in range(T):
            row = {}
            for k in ks:
                Vk = eigvecs[i][:, :k]
                num = float(np.trace(Vk.T @ Cn[j] @ Vk))
                row[f'k{k}'] = num / totalvar[j]
            align[f'{i}->{j}'] = row
    # effective rank per pass for 50/90/99%
    erank = {}
    for t in range(T):
        w = spectra[t]; tot = w.sum()
        cum = np.cumsum(w) / tot
        erank[f'pass{t}'] = {
            'k50': int(np.searchsorted(cum, 0.5)) + 1,
            'k90': int(np.searchsorted(cum, 0.9)) + 1,
            'k99': int(np.searchsorted(cum, 0.99)) + 1,
            'top32mass': float(cum[31]),
            'top128mass': float(cum[127]),
            'total_var': totalvar[t],
            'n': int(n_tot[t]),
        }
    out = {'align_ratio': align, 'spectra': erank,
           'pass_meaning': 'tap dim=4: prefill pass0 + decode passes 1..3 (ink_tap_collect protocol)'}
    json.dump(out, open(OUT, 'w'), indent=1)
    print(json.dumps(erank, indent=1), flush=True)
    print('cross-pass k128 row:', {kk: vv['k128'] for kk, vv in align.items()}, flush=True)
    print('WROTE', OUT, flush=True)

if __name__ == '__main__':
    main()
