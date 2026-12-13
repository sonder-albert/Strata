"""Kaggle kernel v2: Inkling-2-Mini engram graft training on T4 x2 / L4.

Budget-aware phases (kaggle GPU sessions cap at ~9-12h wall):
  1. HF snapshot download of the official checkpoint (~19.5GB, kaggle net is fast)
     -- the raw quantized checkpoint IS the training artifact: train_engram_cloud
     memmaps native nvfp4/mxfp8 expert blobs zero-copy. The bf16 conversion that
     used to run here was pure waste (re-dequantized at every step anyway) and is
     REMOVED as of 2026-12-04: saves ~20-40min of restart-cost per cancellation.
  2. fp16 engram tables: range-streamed from the HF mirror of Hy4-flash (31.6GB disk)
  3. Muon/Sparrow adapter training, backbone frozen natively quantized

Resumable: every phase skips work whose artifact already exists. Large artifacts
(raw ckpt 19.5GB, fp16 tables 31.6GB) live in /tmp - the overlay has ~8TB while
/kaggle/working is capped at 20GB. /tmp does NOT persist across restarts, so an
interrupted run re-downloads/rebuilds those phases; small outputs stay in WORK.
"""
import os, sys, time, json, shutil

WORK = '/kaggle/working'
INPUT = '/kaggle/input'
os.environ.setdefault('ENGRAM_SRC', 'hf')


def log(*a):
    print(*a, flush=True)


def _find_split_fp16_roots():
    """Mounted lossless split datasets hy4-engram-tables-l1-fp16-{a,b}."""
    import glob as _glob
    roots = []
    for cand in sorted(_glob.glob('/kaggle/input/hy4-engram-tables-l1-fp16-*')):
        zsts = _glob.glob(os.path.join(cand, '*.zst'))
        mans = _glob.glob(os.path.join(cand, 'fp16_zst_manifest*.json'))
        if zsts or mans:
            roots.append(cand)
    return roots


def _decompress_zst(src, dst):
    """Decompress one .zst table. Prefer the zstd CLI; fall back to python-zstandard."""
    import subprocess
    try:
        subprocess.run(['zstd', '-q', '-f', '-d', src, '-o', dst], check=True)
        return
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    try:
        import zstandard as zstd
    except ImportError:
        import subprocess as _sp
        _sp.run([sys.executable, '-m', 'pip', 'install', '-q', 'zstandard'], check=False)
        import zstandard as zstd
    dctx = zstd.ZstdDecompressor()
    with open(src, 'rb') as fin, open(dst, 'wb') as fout:
        dctx.copy_stream(fin, fout)


def _stage_split_fp16_tables(roots):
    """Materialize the two split zstd datasets into the legacy fp16 table layout.

    Output contract is unchanged: /tmp/tables-fp16/fp16_manifest.json plus
    layer1_tableNN.f16.npy files consumable by EngramTablesFp16. This confines
    the new artifact format to kernel_main; the trainer and table reader do not change.
    """
    import glob as _glob
    import subprocess
    if not roots:
        return None
    zfiles = {}
    for root in roots:
        for z in _glob.glob(os.path.join(root, 'layer1_table*.f16.npy.zst')):
            zfiles[os.path.basename(z)] = z
    want = [f'layer1_table{ti:02d}.f16.npy.zst' for ti in range(16)]
    missing = [x for x in want if x not in zfiles]
    if missing:
        log(f'fp16 split mounts incomplete ({len(zfiles)}/16 tables; missing {missing[:3]}) — trying other table sources')
        return None

    out = '/tmp/tables-fp16'
    os.makedirs(out, exist_ok=True)
    done = os.path.join(out, '.split_fp16_extract.done')
    if os.path.exists(done):
        log('fp16 split tables already extracted, reusing')
    else:
        t0 = time.time()
        log('fp16 split tables: decompressing 16 zstd tables to /tmp (lossless .npy bytes)...')
        # Parallel decompression is CPU- and SSD-friendly; four workers avoid
        # thrashing while keeping this startup phase in the few-minute range.
        import concurrent.futures
        def one(name):
            src = zfiles[name]
            dst = os.path.join(out, name[:-4])
            _decompress_zst(src, dst)
            return name
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            for i, name in enumerate(ex.map(one, want), 1):
                if i % 4 == 0 or i == len(want):
                    log(f'  decompressed {i}/16 tables ({time.time()-t0:.0f}s)')
        open(done, 'w').write('ok\n')

    # Recreate the exact manifest schema expected by train_engram_cloud.EngramTablesFp16.
    rows = None
    for root in roots:
        for mp in sorted(_glob.glob(os.path.join(root, 'fp16_zst_manifest*.json'))):
            try:
                man = json.load(open(mp))
                rows = {int(t['index']): int(t['rows']) for t in man.get('tables', [])}
                if len(rows) == 16:
                    break
            except Exception:
                pass
        if rows and len(rows) == 16:
            break
    if rows is None or len(rows) != 16:
        # Hard fallback: infer rows from decompressed .npy shapes via numpy headers.
        import numpy as np
        rows = {}
        for ti in range(16):
            arr = np.load(os.path.join(out, f'layer1_table{ti:02d}.f16.npy'), mmap_mode='r')
            rows[ti] = int(arr.shape[0])
    man = {'format': 'ngram-fp16', 'layer': 1, 'dim': 96, 'tables': []}
    for ti in range(16):
        man['tables'].append({
            'index': ti,
            'rows': rows[ti],
            'file': f'layer1_table{ti:02d}.f16.npy',
            'head': ti % 8,
            'ngram_order': 2 if ti < 8 else 3,
        })
    with open(os.path.join(out, 'fp16_manifest.json'), 'w') as f:
        json.dump(man, f, indent=1)
    log(f'fp16 split tables ready at {out}; exact fp16 .npy bytes restored')
    return out


def phase_checkpoint():
    """Raw quantized checkpoint is the training artifact (native memmap load).
    No bf16 conversion -- it was re-dequantized per step at runtime anyway."""
    src_dir = '/tmp/hf-orig'      # 19.5GB raw nvfp4/mxfp8 -> /tmp (8TB overlay)
    if os.path.exists(f'{src_dir}/model-00001-of-00001.safetensors'):
        log('raw checkpoint exists, reusing')
        return src_dir
    # dataset mount first (canhun2026/inkling2mini-raw-nvfp4): kaggle mounts it
    # at /kaggle/input/inkling2mini-raw-nvfp4/model-00001-of-00001.safetensors.
    # Copying 19.5GB to /tmp costs ~4min but the overlay holds it; a symlink is
    # NOT safe because input mounts are read-only and some ops stat-write.
    ds_ckpt = '/kaggle/input/inkling2mini-raw-nvfp4/model-00001-of-00001.safetensors'
    if os.path.exists(ds_ckpt):
        log('checkpoint: dataset mount found, copying to /tmp ...')
        os.makedirs(src_dir, exist_ok=True)
        shutil.copy(ds_ckpt, f'{src_dir}/model-00001-of-00001.safetensors')
        log('copy done (dataset mount)')
        return src_dir
    log('downloading official checkpoint from HF...')
    os.makedirs(src_dir, exist_ok=True)
    try:
        os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
        import hf_transfer  # noqa
    except Exception:
        pass
    try:
        from huggingface_hub import snapshot_download
        snapshot_download('thinkingmachines/Inkling-2-Mini', local_dir=src_dir,
                          ignore_patterns=['*.md', '.gitattributes'])
    except ImportError:
        # kaggle image hf_hub versions clash (_validate_commit_hash); force-upgrade once
        import subprocess as _sp
        _sp.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'huggingface_hub'], check=False)
        from huggingface_hub import snapshot_download
        snapshot_download('thinkingmachines/Inkling-2-Mini', local_dir=src_dir,
                          ignore_patterns=['*.md', '.gitattributes'])
    log('download done; native quantized checkpoint kept for memmap training')
    return src_dir


def phase_tables():
    # Tables are immutable donor data — they must be a Kaggle DATASET mount, not a
    # per-run download (the 12-05 quota massacre: the kernel burned its whole 5.3h
    # GPU session re-streaming 32GB at 2MB/s and died before training step 1).
    # Preference order: lossless fp16 split datasets (zstd parts A+B) > legacy fp16
    # single-mount layout > int8 fallback > in-VM stream (explicit opt-in only).
    split = _stage_split_fp16_tables(_find_split_fp16_roots())
    if split:
        return split
    import glob as _glob
    for cand in sorted(_glob.glob('/kaggle/input/*engram*') + _glob.glob('/kaggle/input/*tables*') + _glob.glob('/kaggle/input/*int8*')):
        for root in [cand] + sorted(_glob.glob(os.path.join(cand, '*'))):
            if os.path.exists(os.path.join(root, 'int8_manifest.json')):
                log(f'int8 tables: dataset mount {root} (zero download cost)')
                return root
    for cand in sorted(_glob.glob('/kaggle/input/*engram*') + _glob.glob('/kaggle/input/*tables*')):
        for root in [cand] + sorted(_glob.glob(os.path.join(cand, '*'))):
            if os.path.exists(os.path.join(root, 'fp16_manifest.json')):
                log(f'fp16 tables: dataset mount {root} (zero download cost)')
                return root
    out = '/tmp/tables-fp16'      # ~31.6GB fp16 tables -> /tmp (8TB overlay)
    if os.path.exists(f'{out}/fp16_manifest.json'):
        log('fp16 tables exist, reusing')
        return out
    if os.environ.get('ENGRAM_ALLOW_INSTREAM', '0') != '1':
        raise RuntimeError(
            'no engram tables dataset mount found and ENGRAM_ALLOW_INSTREAM!=1. '
            'In-VM streaming costs ~5.3 GPU-hours at 2MB/s (the 12-05 death); '
            'attach the engram-hy4-int8 or fp16 tables dataset instead.')
    import subprocess
    subprocess.run([sys.executable, f'{WORK}/build_engram_tables_fp16.py',
                    '--layer', '1', '--out', out], check=True)
    return out


def phase_data():
    import subprocess
    subprocess.run([sys.executable, f'{WORK}/build_train_data.py'], check=True, cwd=WORK)
    return f'{WORK}/train_texts.jsonl'


def main():
    t0 = time.time()
    sys.path.insert(0, WORK)

    try:
        from zombiedisc import ZombieDisc
        zd = ZombieDisc('engram-graft')
    except Exception:
        class _Noop:
            def phase(self, *a, **k): pass
        zd = _Noop()
    zd.phase('kernel-boot', done=True)

    log('== env probe ==')
    os.system('nvidia-smi | head -12')
    os.system('df -h /kaggle/working /tmp | tail -2; free -g | head -2')

    zd.phase('checkpoint', done=False)
    ckpt = phase_checkpoint()
    zd.phase('checkpoint', done=True)
    log(f'checkpoint phase: {(time.time()-t0)/60:.1f} min')
    zd.phase('tables', done=False)
    tables = phase_tables()
    zd.phase('tables', done=True)
    log(f'tables phase: {(time.time()-t0)/60:.1f} min total')
    zd.phase('train-data-build', done=False)
    data = phase_data()
    zd.phase('train-data-build', done=True)  # explicit DONE: v13 died inside this stage

    log('== training ==')
    sys.argv = [
        'train_engram_cloud.py',
        '--checkpoint', ckpt,
        '--native-ckpt', os.path.join(ckpt, 'model-00001-of-00001.safetensors'),
        '--tables', tables,
        '--tokenizer', f'{WORK}/hy4-tokenizer.json',
        '--data', data,
        '--steps', os.environ.get('STEPS', '2000'),
        '--seq-len', os.environ.get('SEQ_LEN', '512'),
        '--batchsize', os.environ.get('BATCH', '4'),
        '--seed-layer', os.environ.get('SEED_LAYER', '2'),
        '--out', f'{WORK}/engram_adapter_seed{os.environ.get("SEED_LAYER", "2")}.pt',
        '--eval-every', '50',
    ]
    if os.environ.get('INK_BF16') != '1':
        sys.argv.append('--quant4')
    os.makedirs('/data', exist_ok=True)
    src, dst = f'{WORK}/hy4_id2cid.npy', '/data/hy4_id2cid.npy'
    if os.path.exists(src) and not os.path.exists(dst):
        os.symlink(src, dst)
    zd.phase('train-launch', done=True)
    import train_engram_cloud
    train_engram_cloud.main()
    zd.phase('train-complete', done=True)
    log(f'total wall: {(time.time()-t0)/60:.1f} min')


if __name__ == '__main__':
    main()
