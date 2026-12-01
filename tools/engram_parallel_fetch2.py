#!/usr/bin/env python3
"""Segment-parallel range-fetch of Hy4 layer-1 engram tables -> fp16 .npy.

Work unit = 100MB bf16 segment anywhere in any table; workers pull from a global
queue, so all 24 streams are always busy regardless of table boundaries.
Resumable via per-segment .segdone markers; final table .done after all segs.
"""
import json, os, struct, sys, time, threading
import numpy as np
import requests

DIM = 96
BPB = DIM * 2
LAYER1_ROWS = [10312007, 10312021, 10312039, 10312069, 10312091, 10312121, 10312123, 10312147,
               10312177, 10312187, 10312207, 10312213, 10312229, 10312241, 10312249, 10312259]
URL = 'https://modelscope.cn/api/v1/models/Tencent-Hunyuan/Hy4-flash/repo?FilePath=model-00004-of-00148.safetensors'
OUT = sys.argv[1] if len(sys.argv) > 1 else '/Users/sonder/dageno-modelbench/engram-hy4-fp16'
NWORK = int(os.environ.get('ENGRAM_WORKERS', '24'))
SEG_ROWS = 524288  # 100MB bf16

def log(*a):
    print(f'[{time.strftime("%H:%M:%S")}]', *a, flush=True)

def get_range(start, end, retries=6):
    for att in range(retries):
        try:
            r = requests.get(URL, headers={'Range': f'bytes={start}-{end}'}, timeout=180)
            if r.status_code == 206 and len(r.content) == end - start + 1:
                return r.content
        except Exception as e:
            pass
        time.sleep(2 * (att + 1))
    raise RuntimeError(f'range {start}-{end} failed')

def bf16_to_f16(buf):
    u16 = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 2)
    f32bits = np.zeros((u16.shape[0], 4), dtype=np.uint8)
    f32bits[:, 2] = u16[:, 0]
    f32bits[:, 3] = u16[:, 1]
    f32 = f32bits.copy().view('<f4').reshape(-1)
    return f32.astype(np.float16)

def main():
    os.makedirs(OUT, exist_ok=True)
    # single-instance lock: two concurrent fetchers on the same OUT dir corrupt
    # the output (truncation race + duplicate bandwidth). Verified incident 2026-12-02.
    lockpath = os.path.join(OUT, '.fetch.lock')
    if os.path.exists(lockpath):
        try:
            lpid = int(open(lockpath).read().strip())
            os.kill(lpid, 0)
            log(f'another fetch instance alive (pid {lpid}) — exiting')
            sys.exit(2)
        except (ProcessLookupError, ValueError):
            pass
        except PermissionError:
            log('lock holder alive — exiting')
            sys.exit(2)
    open(lockpath, 'w').write(str(os.getpid()))
    hdr_bytes = get_range(0, 7)
    hlen = struct.unpack('<Q', hdr_bytes[:8])[0]
    hdr = json.loads(get_range(8, 8 + hlen - 1))
    base = 8 + hlen
    key = [k for k in hdr if k != '__metadata__'][0]
    info = hdr[key]
    assert info['dtype'] == 'BF16' and info['shape'][0] == sum(LAYER1_ROWS)
    file_row0 = base + info['data_offsets'][0]

    # build segment work list: (ti, row_in_table, nrows_seg, table_nrows, table_row_start)
    segs = []
    row_start = 0
    for ti, nrows in enumerate(LAYER1_ROWS):
        r = 0
        while r < nrows:
            take = min(SEG_ROWS, nrows - r)
            segs.append((ti, r, take, nrows, row_start))
            r += take
        row_start += nrows
    log(f'{len(segs)} segments across 16 tables, {NWORK} workers')

    # pre-create all table memmaps.
    # CRITICAL: mode='w+' TRUNCATES an existing file — when a second fetch process
    # ran concurrently on the same OUT dir, the later opener zeroed rows the earlier
    # one had already written (verified 2026-12-02: source rows dense, ours ~0%).
    # Reuse the file if it already exists at full size so partial progress survives.
    arrs = {}
    for ti, nrows in enumerate(LAYER1_ROWS):
        fpath = os.path.join(OUT, f'layer1_table{ti:02d}.f16.npy')
        done = os.path.join(OUT, f'layer1_table{ti:02d}.f16.npy.done')
        if os.path.exists(done):
            continue
        hdr_bytes = 128  # npy v1 header padded; open_memmap handles either way
        expect_rows_bytes = nrows * DIM * 2
        if os.path.exists(fpath) and os.path.getsize(fpath) >= expect_rows_bytes:
            arrs[ti] = np.lib.format.open_memmap(fpath, mode='r+', dtype=np.float16, shape=(nrows, DIM))
        else:
            arrs[ti] = np.lib.format.open_memmap(fpath, mode='w+', dtype=np.float16, shape=(nrows, DIM))

    qi = {'i': 0}
    qlock = threading.Lock()
    wlock = threading.Lock()
    errs = []
    done_bytes = {'n': 0}
    t0 = time.time()

    def worker():
        while True:
            with qlock:
                if qi['i'] >= len(segs):
                    return
                ti, r, take, nrows, table_row_start = segs[qi['i']]
                qi['i'] += 1
            segdone = os.path.join(OUT, f'.seg{ti:02d}_{r}.done')
            if os.path.exists(segdone):
                continue
            if ti not in arrs:
                continue  # table already finished previously
            sb = file_row0 + (table_row_start + r) * BPB
            eb = sb + take * BPB - 1
            try:
                data = get_range(sb, eb)
                # sub-chunked conversion keeps peak memory low; numpy malloc
                # fragmentation otherwise balloons RSS to memwatch's kill line
                SUB = 65536  # rows per conversion sub-chunk (12.6MB bf16)
                with wlock:
                    arr = arrs[ti]
                    for sub in range(0, take, SUB):
                        tk = min(SUB, take - sub)
                        nbytes = tk * BPB
                        piece = data[sub*BPB:sub*BPB+nbytes]
                        arr[r+sub:r+sub+tk] = bf16_to_f16(piece).reshape(tk, DIM)
                nb = len(data)
                del data
                open(segdone, 'w').write('ok')
                with qlock:
                    done_bytes['n'] += nb
                    el = time.time() - t0
                    if qi['i'] % 10 == 0:
                        rate = done_bytes['n'] / max(el,1) / 1e6
                        eta = (31.7e9 - done_bytes['n']) / max(done_bytes['n']/max(el,1),1) / 60
                        log(f'progress {done_bytes["n"]/1e9:.1f}GB {rate:.1f}MB/s ETA {eta:.0f}min')
            except Exception as e:
                errs.append((ti, r, str(e)))
                log(f'seg t{ti}@{r} FAILED: {e}')

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(NWORK)]
    for t in ts: t.start()
    for t in ts: t.join()
    if errs:
        log(f'FAILURES: {len(errs)} segments — rerun to resume')
        sys.exit(1)
    # verify all segments present, then finalize tables
    allok = True
    for ti, nrows in enumerate(LAYER1_ROWS):
        r = 0
        while r < nrows:
            if not os.path.exists(os.path.join(OUT, f'.seg{ti:02d}_{r}.done')):
                allok = False
            r += min(SEG_ROWS, nrows - r)
        if ti in arrs:
            arrs[ti].flush()
            del arrs[ti]
        open(os.path.join(OUT, f'layer1_table{ti:02d}.f16.npy.done'), 'w').write(f'{nrows}\n')
    if not allok:
        log('missing segments — rerun')
        sys.exit(1)
    manifest = {'format': 'ngram-fp16', 'layer': 1, 'dim': DIM,
                'tables': [{'index': ti, 'rows': n, 'file': f'layer1_table{ti:02d}.f16.npy',
                            'head': ti % 8, 'ngram_order': 2 if ti < 8 else 3}
                           for ti, n in enumerate(LAYER1_ROWS)]}
    json.dump(manifest, open(os.path.join(OUT, 'fp16_manifest.json'), 'w'), indent=1)
    open(os.path.join(OUT, 'ALL_TABLES.done'), 'w').write('ok\n')
    log(f'ALL TABLES DONE in {(time.time()-t0)/60:.0f} min')

if __name__ == '__main__':
    main()
