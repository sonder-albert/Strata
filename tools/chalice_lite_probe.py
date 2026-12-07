import sys, json, struct, time
import numpy as np
import zstandard as zstd
sys.path.insert(0, '/Users/sonder/dageno-modelbench/strata-fork/tools/squant')
from strata_format import MAGIC, PAGE_SIZE

E2M1_VALS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
E2M1_BOUNDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])

def e4m3_pos_encode(v):
    v = np.asarray(v, dtype=np.float64)
    out = np.zeros(v.shape, dtype=np.uint8)
    pos = v > 0
    hi = pos & (v >= 448.0); out[hi] = 0x7E
    sub = pos & (v < 1.0/64.0)
    out[sub] = np.clip(np.rint(v[sub]*512.0), 0, 7).astype(np.uint8)
    mid = pos & ~hi & ~sub
    if mid.any():
        frac, exp = np.frexp(v[mid])
        e_bits = (exp - 1) + 7
        m = np.rint((frac*2.0 - 1.0) * 8.0)
        over = m >= 8
        e_bits = e_bits + over.astype(np.int64)
        m = np.where(over, 0.0, m)
        sat = e_bits >= 15
        out[mid] = np.where(sat, 0x7E, (e_bits.astype(np.int64) << 3) | m.astype(np.int64)).astype(np.uint8)
    return out

def e4m3_pos_decode(b):
    b = np.asarray(b, dtype=np.int64) & 0x7F
    e = (b >> 3) & 0xF; m = b & 7
    return np.where(e == 0, m * (1.0/512.0), (1.0 + m*0.125) * np.exp2(e - 7))

def qdq(w, outer_mult=1.0, shift_steps=0.0):
    N, K = w.shape
    outer = float(np.abs(w).max() / 6.0) * outer_mult
    if outer <= 0: outer = 1.0
    blk = w.reshape(N, K//16, 16)
    am = np.abs(blk).max(axis=2)
    ideal = (am/6.0) / outer * (2.0 ** shift_steps)
    sb = e4m3_pos_encode(ideal)
    sc = e4m3_pos_decode(sb) * outer
    sc = np.where(sc>0, sc, 1e-30)
    q = blk / sc[:, :, None]
    mag = np.clip(np.searchsorted(E2M1_BOUNDS, np.abs(q), side="right"), 0, 7)
    val = E2M1_VALS[mag] * np.sign(q)
    return (val * sc[:, :, None]).reshape(N, K)

def relerr(deq, w):
    return float(np.linalg.norm(deq-w)/max(np.linalg.norm(w),1e-30))

src='/Users/sonder/dageno-modelbench/sq10.strata'
with open(src,'rb') as f:
    frame=f.read(PAGE_SIZE)
secs=[]
for i in range(6):
    e=struct.unpack_from("<QQ32sIIQ", frame[0x10+i*64:0x10+(i+1)*64])
    secs.append(dict(off=e[0],len=e[1]))
with open(src,'rb') as f:
    f.seek(secs[0]['off'])
    man=json.loads(zstd.ZstdDecompressor().decompress(f.read(secs[0]['len']),max_output_size=256*1024*1024))
cand=[t for t in man['trunk_tensors'] if t['format']=='Q8_ROW' and len(t['shape'])==2 and '.attn.' in t['name']]
print('attn Q8_ROW tensors:', len(cand))
grid=[(om,ss) for om in (0.95,1.0,1.05,1.1) for ss in (0.0,)]
grid += [(1.0,ss) for ss in (-0.5,-0.25,0.25,0.5)]
tot_n=[]; tot_b=[]
for t in cand[::max(1,len(cand)//6)][:6]:
    N,K=t['shape']
    with open(src,'rb') as f:
        f.seek(secs[1]['off']+t['offset'])
        raw=f.read(t['bytes'])
    buf=np.frombuffer(raw,dtype=np.uint8)
    scales=np.frombuffer(buf[:N*4].tobytes(),dtype=np.float32)
    codes=np.frombuffer(buf[N*4:].tobytes(),dtype=np.int8).reshape(N,K)
    w=codes.astype(np.float64)*scales[:,None]
    n=relerr(qdq(w),w)
    best=(n,1.0,0.0)
    for om,ss in grid:
        e=relerr(qdq(w,om,ss),w)
        if e<best[0]: best=(e,om,ss)
    print(f"{t['name'][:44]:44s} naive {n:.4%} best {best[0]:.4%} om={best[1]} ss={best[2]} gain {n/best[0]:.3f}x")
    tot_n.append(n); tot_b.append(best[0])
print(f"MEAN naive {np.mean(tot_n):.4%} refined {np.mean(tot_b):.4%} gain {np.mean(tot_n)/np.mean(tot_b):.3f}x")
