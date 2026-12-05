#!/usr/bin/env python3
"""Pass-transition cosine analysis on tapdump activations (LoopDrive-motivated).
Measures per-position cosine between consecutive pass hidden states:
  layer0=pass1 exit (v5), layer1=pass2 exit (v23), layer2=pass3 exit (v41), layer3=final norm.
Key quantities:
  c12 = cos(h_pass1, h_pass2), c23 = cos(h_pass2, h_pass3), c3f = cos(h_pass3, h_final)
  delta12 = ||h2-h1||/||h1||, delta23 = ||h3-h2||/||h2||  (relative update magnitude)
LoopDrive heuristic: if delta23 << delta12, pass3 is refining little — varloop motivation.
"""
import numpy as np, json, sys

D=2304
ROW_BYTES = 8 + 4*D*4

def stream_rows(path, chunk=8192):
    raw = np.memmap(path, dtype=np.uint8, mode='r')
    n = len(raw)//ROW_BYTES
    for i in range(0, n, chunk):
        yield raw[i*ROW_BYTES:(min(i+chunk,n))*ROW_BYTES].reshape(-1, ROW_BYTES)

def stats(path, max_rows=300000):
    sums = np.zeros(6)  # c12 c23 c3f d12 d23 d3f accumulators
    sq = np.zeros(6)
    cnt = 0
    for blk in stream_rows(path):
        n=len(blk)
        body = blk[:, 8:].reshape(n,4,D*4)
        hs = np.empty((n,4,D), dtype=np.float32)
        for L in range(4):
            hs[:,L,:] = body[:,L,:].view(np.float32)
        h1,h2,h3,hf = hs[:,0],hs[:,1],hs[:,2],hs[:,3]
        def cos(a,b):
            return np.einsum('ij,ij->i',a,b)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-9)
        def rel(a,b):
            return np.linalg.norm(b-a,axis=1)/(np.linalg.norm(a,axis=1)+1e-9)
        vals = np.stack([cos(h1,h2),cos(h2,h3),cos(h3,hf),rel(h1,h2),rel(h2,h3),rel(h3,hf)],axis=1)
        m = np.isfinite(vals).all(1)
        vals = vals[m]
        sums += vals.sum(0); sq += (vals**2).sum(0); cnt += len(vals)
        if cnt >= max_rows: break
    mean = sums/cnt
    sd = np.sqrt(np.maximum(sq/cnt - mean**2, 0))
    names = ['c12','c23','c3f','delta12','delta23','delta3f']
    return {'n': int(cnt), **{names[i]: {'mean': float(mean[i]), 'sd': float(sd[i])} for i in range(6)}}

out={}
for tag,path in [('gsm8k','/tmp/tapdump_gsm8k_tagged.bin'),('math500','/tmp/tapdump_math500_tagged.bin')]:
    try:
        out[tag]=stats(path)
        print(tag, json.dumps(out[tag], indent=1), flush=True)
    except Exception as e:
        print(tag,'ERR',e, flush=True)
json.dump(out, open('/tmp/pass_cosine_probe.json','w'), indent=1)
print('written /tmp/pass_cosine_probe.json', flush=True)
