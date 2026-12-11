#!/usr/bin/env python3
"""quant_hessian_collect.py — phase-2 calibration activation collection for nvfp4
trunk GPTQ (research/nvfp4-trunk-quant-preregistration.md §4 arm A1).

Differences from leg-97 quant_calib_probe (whose 8-prompt pilot decided single-pass
calibration is sufficient, mean cross-pass cos 0.962):

  - 200 prompts across gsm8k/math/code/wiki/essay domains (pre-registered mix),
    gen32 greedy continuations — captures decode-time input distributions.
  - taps ALL 12 core layers at ONE pass per run (--pass0 visits 6..17 or
    pass2 visits 30..41), 12 taps < 16-slot sweep cap. Phase-1 verdict licenses
    single-pass calibration; pass2 is collected as cheap insurance against the
    L17 per-channel amplitude drift (median ratio 1.74, max ~5x) observed there.
  - rows stream to the same INK_HTAP binary format; the GPTQ script reconstructs
    approximate post-norm attention inputs offline (rms-norm of b_cur rows) and
    accumulates H = sum x x^T per layer. Known approximation: true layer input is
    the attn_res_mix output, not rmsnorm(b_cur) — recorded in the phase-1 doc.

Run:  /opt/anaconda3/envs/pytorch_venv/bin/python tools/quant_hessian_collect.py 0
      (then 2; each round is a fresh serve, ~15-30 min on M1 Max idle GPU)
"""
import argparse, json, os, random, subprocess, sys, time

EXE = os.environ.get('INK_EXE',
                     '/Users/sonder/dageno-modelbench/strata-fork/tools/ink_shim.py')
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
MODEL = os.environ.get('CALIB_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata')
BENCH = '/Users/sonder/dageno-modelbench/bench-data'
SEED = 20261208

# pass0 core visits = 6..17 (core_start + layer-core_start), pass2 = 30..41.
PASS_VISITS = {0: list(range(6, 18)), 2: list(range(30, 42))}


def build_prompts(n_total=200):
    """200-prompt calibration mix: gsm8k 60 / math(openr1) 60 / humaneval 40 / wiki+essay 40."""
    rnd = random.Random(SEED)
    prompts = []

    def load_jsonl(path):
        rows = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    gsm = load_jsonl(os.path.join(BENCH, 'gsm8k_test.jsonl'))
    rnd.shuffle(gsm)
    for r in gsm[:60]:
        q = r.get('question') or r.get('prompt') or ''
        prompts.append(('gsm8k', 'Solve step by step:\n' + q))

    o1path = os.path.join(BENCH, 'openr1_slice.jsonl')
    if os.path.exists(o1path):
        o1 = load_jsonl(o1path)
        rnd.shuffle(o1)
        for r in o1[:60]:
            q = r.get('problem') or r.get('question') or r.get('prompt') or ''
            if q:
                prompts.append(('math', 'Solve step by step:\n' + q[:1200]))
    he = load_jsonl(os.path.join(BENCH, 'humaneval.jsonl'))
    rnd.shuffle(he)
    for r in he[:40]:
        prompts.append(('code', 'Complete this Python function:\n' + (r.get('prompt') or '')[:800]))

    wiki = []
    wpath = os.path.join(BENCH, 'mtbench_reference_gpt4.jsonl')
    if os.path.exists(wpath):
        for r in load_jsonl(wpath):
            t = r.get('turns') or r.get('prompt') or ''
            if isinstance(t, list):
                t = t[0] if t else ''
            if t:
                wiki.append(str(t))
    essay_topics = [
        "Explain the causes of the French Revolution in detail.",
        "Write a detailed comparison of renewable energy sources.",
        "Describe how the internet routing system works.",
        "Explain the proof of the Pythagorean theorem and two generalizations.",
        "Discuss the economic effects of automation on labor markets.",
        "Write an essay on the history of constitutional law.",
        "Explain photosynthesis at the molecular level.",
        "Describe the architecture of a modern database system.",
    ]
    while len(wiki) < 40:
        wiki.extend(essay_topics)
    rnd.shuffle(wiki)
    for w in wiki[:40]:
        prompts.append(('wiki', w[:1000]))

    return prompts[:n_total]


def collect(pass_idx, out_prefix, gen=32):
    visits = PASS_VISITS[pass_idx]
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env['INK_HTAP'] = out_prefix + '.bin'
    env['INK_TAP_VISITS'] = ','.join('v%d' % v for v in visits)
    cli = [EXE] if os.access(EXE, os.X_OK) else [sys.executable, EXE]
    stderr_path = out_prefix + '.stderr.txt'
    p = subprocess.Popen(cli + ['--serve', '--native', MODEL, '--draft', 'off',
                          '--parallel', '1', '--max-context', '4096'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=open(stderr_path, 'w'), text=True, env=env)
    t0 = time.time()
    while True:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError('engine died before READY; see ' + stderr_path)
        if line.startswith('READY '):
            break
        if time.time() - t0 > 900:
            raise RuntimeError('READY timeout')
    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    prompts = build_prompts()
    with open(out_prefix + '.prompts.json', 'w') as f:
        json.dump([{'domain': d, 'text': t[:200]} for d, t in prompts], f)
    done = 0
    t_start = time.time()
    for i, (dom, pr) in enumerate(prompts):
        ids = tok.encode(pr)
        if len(ids) > 2000:
            ids = ids[:2000]
        p.stdin.write('GEN %d temperature=0 seed=%d %s\n' % (gen, SEED + i, ','.join(map(str, ids))))
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError('engine died at prompt %d' % i)
            if line.startswith('DONE '):
                done += 1
                break
        if (i + 1) % 25 == 0:
            el = time.time() - t_start
            print('[%d/200] %.1fs elapsed, eta %.1fs' % (i + 1, el, el / (i + 1) * (200 - i - 1)), flush=True)
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=20)
    except Exception:
        p.kill()
    print('collect pass%d done: %d prompts, %.1fs total' % (pass_idx, done, time.time() - t_start))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pass_idx', type=int, choices=[0, 2])
    ap.add_argument('--out', default=None)
    ap.add_argument('--gen', type=int, default=32)
    args = ap.parse_args()
    out = args.out or '/tmp/quant_hessian_p%d' % args.pass_idx
    collect(args.pass_idx, out, args.gen)


if __name__ == '__main__':
    main()
