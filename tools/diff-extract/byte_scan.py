#!/usr/bin/env python3
"""byte_scan: one-pass aligned byte-scan across safetensors files with identical layouts.

Use case: weight-editing forensics on same-architecture checkpoints (e.g. LoRA-merged
variants, anti-loop edits). Answers per-tensor: which files differ, and in how many bytes.

Usage:
    python byte_scan.py ref.safetensors cmpA.safetensors [cmpB.safetensors ...] -o scan.json

Requirements: all files must share the SAME tensor layout (same offsets). This is the
case for adapters merged into the same quantization domain with the same packer
(e.g. Unbound v3 -> raspy135 noloop edits). The tool verifies layout alignment up front
and refuses to run otherwise (no silent miscompares).

Output: JSON report {tensors: {name: {neq: [per-cmp-file byte mismatch counts], shape, dtype}}}.
"""
import struct, json, sys, time, argparse
import numpy as np

def read_hdr(path):
    with open(path,'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        return 8+n, json.loads(f.read(n))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+', help='reference first, then comparison files')
    ap.add_argument('-o','--out', default='byte_scan.json')
    ap.add_argument('--chunk', type=int, default=64*1024*1024)
    args = ap.parse_args()
    if len(args.files) < 2:
        ap.error('need at least a reference and one comparison file')

    hdrs = []
    for p in args.files:
        ds, h = read_hdr(p)
        hdrs.append((ds, h))
    ds0, h0 = hdrs[0]
    tensors = sorted(((k,v) for k,v in h0.items() if k != '__metadata__'),
                     key=lambda kv: kv[1]['data_offsets'][0])
    # layout alignment check
    for i,(ds,h) in enumerate(hdrs[1:],1):
        keys0 = {k: tuple(h0[k]['data_offsets']) for k,_ in tensors}
        keys1 = {k: tuple(h[k]['data_offsets']) for k in h if k != '__metadata__'}
        mismatch = [k for k in keys0 if keys1.get(k) != keys0[k]]
        if mismatch:
            print(f'LAYOUT MISMATCH in {args.files[i]}: {len(mismatch)} tensors at different offsets; '
                  f'first: {mismatch[0]}', file=sys.stderr)
            sys.exit(2)
    print(f'layout aligned across {len(args.files)} files; {len(tensors)} tensors')

    fps = []
    for p,(ds,h) in zip(args.files, hdrs):
        fp = open(p,'rb'); fp.seek(ds); fps.append(fp)

    report = {'files': args.files, 'tensors': {}, 'generated': time.strftime('%Y-%m-%d %H:%M:%S')}
    t0 = time.time()
    for idx,(k,v) in enumerate(tensors):
        b,e = v['data_offsets']
        size = e - b
        neq = [0]*(len(fps)-1)
        off = 0
        while off < size:
            n = min(args.chunk, size - off)
            bufs = [fp.read(n) for fp in fps]
            ref = bufs[0]
            for ci in range(len(fps)-1):
                cb = bufs[ci+1]
                if len(cb) != n or len(ref) != n:
                    neq[ci] = -1  # short read error marker
                    break
                if cb != ref:
                    a = np.frombuffer(ref, dtype=np.uint8)
                    b2 = np.frombuffer(cb, dtype=np.uint8)
                    neq[ci] += int((a != b2).sum())
            off += n
        report['tensors'][k] = {'neq': neq, 'shape': v['shape'], 'dtype': v['dtype'], 'size': size}
        if (idx+1) % 100 == 0:
            print(f'{idx+1}/{len(tensors)} tensors, {time.time()-t0:.0f}s')
    json.dump(report, open(args.out,'w'))
    ndiff = sum(1 for k,v in report['tensors'].items() if any(x not in (0,) for x in v['neq']))
    print(f'done in {time.time()-t0:.0f}s; {ndiff} tensors differ in at least one comparison file; out: {args.out}')

if __name__ == '__main__':
    main()
