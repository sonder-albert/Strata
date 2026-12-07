#!/usr/bin/env python3
"""Parallel range-download of fineweb/OMI parquet shards via hf-mirror direct curl workers.
Same proven engine as pardl.py (shards fetched in 1-3min each vs stalled hub streams)."""
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

OUT = os.path.expanduser('~/dageno-modelbench/engram-data/ext-parquet')
CHUNK = 4 * 1024 * 1024
WORKERS = 20

TARGETS = [
    ('fineweb', 'https://hf-mirror.com/datasets/HuggingFaceFW/fineweb/resolve/main/sample/10BT/000_00000.parquet'),
    ('fineweb', 'https://hf-mirror.com/datasets/HuggingFaceFW/fineweb/resolve/main/sample/10BT/001_00000.parquet'),
    ('omi2',    'https://hf-mirror.com/datasets/nvidia/OpenMathInstruct-2/resolve/main/data/train_1M-00000-of-00003.parquet'),
    ('omi2',    'https://hf-mirror.com/datasets/nvidia/OpenMathInstruct-2/resolve/main/data/train_1M-00001-of-00003.parquet'),
]

def dl_range(url, path, start, end, tries=5):
    part = f'{path}.{start}'
    want = end - start + 1
    for t in range(tries):
        if os.path.exists(part) and os.path.getsize(part) == want:
            return True
        r = subprocess.run(['curl', '-sfL', '--max-time', '150', '-o', part,
                            '-r', f'{start}-{end}', url], capture_output=True)
        if r.returncode == 0 and os.path.exists(part) and os.path.getsize(part) == want:
            return True
        time.sleep(1 + t)
    return False

def dl_one(tag, url):
    name = url.rsplit('/', 1)[-1]
    path = os.path.join(OUT, tag + '__' + name)
    if os.path.exists(path):
        print(f'{tag}/{name}: already present', flush=True)
        return path
    r = subprocess.run(['curl', '-sfL', '--max-time', '20', '-r', '0-0', '-o', os.devnull, '-D', '-', url], capture_output=True)
    size = None
    for line in r.stdout.decode(errors='ignore').splitlines():
        if line.lower().startswith('content-range'):
            size = int(line.rsplit('/', 1)[-1])
    if not size:
        print(f'{tag}/{name}: no size probe, skip', flush=True)
        return None
    tasks = []
    pos = 0
    while pos < size:
        end = min(pos + CHUNK - 1, size - 1)
        tasks.append((pos, end))
        pos = end + 1
    ok = 0
    with ThreadPoolExecutor(WORKERS) as ex:
        for f in [ex.submit(dl_range, url, path, a, b) for a, b in tasks]:
            ok += 1 if f.result() else 0
    if ok != len(tasks):
        print(f'{tag}/{name}: {ok}/{len(tasks)} chunks — incomplete', flush=True)
        return None
    with open(path + '.tmp', 'wb') as out:
        for a, b in tasks:
            with open(f'{path}.{a}', 'rb') as p:
                out.write(p.read())
            os.remove(f'{path}.{a}')
    os.rename(path + '.tmp', path)
    print(f'{tag}/{name}: COMPLETE {size/1e6:.0f}MB', flush=True)
    return path

def main():
    os.makedirs(OUT, exist_ok=True)
    done = [dl_one(t, u) for t, u in TARGETS]
    print('ALL-DONE', sum(1 for x in done if x), 'of', len(TARGETS), flush=True)

if __name__ == '__main__':
    main()
