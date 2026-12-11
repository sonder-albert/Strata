#!/usr/bin/env python3
"""Parallel range-download of HF parquet shards via curl workers (hf-mirror direct).
Proven fast path 2026-12-07: single range ~1.3-1.7MB/s, scales with worker count;
aria2 x8 stalls at ~13% aggregate in same network (xet/session throttle)."""
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

OUT = os.path.expanduser('~/dageno-modelbench/engram-data/openr1-parquet')
BASE = 'https://hf-mirror.com/datasets/open-r1/OpenR1-Math-220k/resolve/main/data/train-000{}-of-00010.parquet'
SHARD_MB = 217  # nominal; last piece clipped by server
CHUNK = 4 * 1024 * 1024
WORKERS = 20

def dl_range(url, path, start, end, tries=4):
    part = f'{path}.{start}'
    for t in range(tries):
        if os.path.exists(part) and os.path.getsize(part) == end - start + 1:
            return True
        r = subprocess.run(['curl', '-sfL', '--max-time', '120', '-o', part,
                            '-r', f'{start}-{end}', url], capture_output=True)
        if r.returncode == 0 and os.path.exists(part) and os.path.getsize(part) == end - start + 1:
            return True
        time.sleep(1 + t)
    return False

def dl_shard(idx):
    url = BASE.format(f'{idx:02d}')
    path = os.path.join(OUT, f'train-{idx:02d}.parquet')
    # probe total size
    # HEAD on the xet-bridge redirect chain does not expose Content-Range; probe with a
    # GET byte-range and parse headers (-D -), body discarded.
    r = subprocess.run(['curl', '-sfL', '--max-time', '20', '-r', '0-0', '-o', os.devnull, '-D', '-', url], capture_output=True)
    size = None
    for line in r.stdout.decode(errors='ignore').splitlines():
        if line.lower().startswith('content-range'):
            size = int(line.rsplit('/', 1)[-1])
    if not size:
        print(f'shard {idx}: no size probe, skip', flush=True)
        return 0
    tasks = []
    pos = 0
    while pos < size:
        end = min(pos + CHUNK - 1, size - 1)
        tasks.append((pos, end))
        pos = end + 1
    ok = 0
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(dl_range, url, path, a, b) for a, b in tasks]
        for f in futs:
            ok += 1 if f.result() else 0
    if ok == len(tasks):
        with open(path, 'wb') as out:
            for a, b in tasks:
                part = f'{path}.{a}'
                with open(part, 'rb') as p:
                    out.write(p.read())
                os.remove(part)
        print(f'shard {idx}: COMPLETE {size/1e6:.0f}MB', flush=True)
        return size
    print(f'shard {idx}: {ok}/{len(tasks)} chunks only', flush=True)
    return 0

def main():
    os.makedirs(OUT, exist_ok=True)
    # clean stale hash-named partials from the aria2 attempts
    for f in os.listdir(OUT):
        if not f.endswith(('.txt', '.json')) and 'train-' not in f:
            os.remove(os.path.join(OUT, f))
    tot = 0
    idxs = list(range(10))
    done = [i for i in idxs if os.path.exists(os.path.join(OUT, f'train-{i:02d}.parquet'))]
    for i in done:
        tot += os.path.getsize(os.path.join(OUT, f'train-{i:02d}.parquet'))
    todo = [i for i in idxs if i not in done]
    print(f'resuming: {len(done)} shards done, {len(todo)} to go', flush=True)
    for i in todo:
        tot += dl_shard(i)
    print(f'ALL-DONE total {tot/1e9:.2f}GB', flush=True)

if __name__ == '__main__':
    main()
