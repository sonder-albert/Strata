#!/usr/bin/env python3
"""passskip_replay_prescreen — LoopDuet Appendix G replay-distance pre-screen for
prefill pass-skip (wave89 action item: run BEFORE queuing any passskip GPU training).

Question: how far does the pass-3 hidden state move when prefill runs N=1/2/3 passes?
If d(N=2 -> 3) is small, bias-capacity adaptation is easy; if large, even arm-A
(KV memcpy) faces a representational gap and the whole lane needs re-scoping.

Method (zero training): for identical fixed prompts, serve three times with
INK_PREFILL_PASSES = 1 / 2 / 3. Capture INK_HTAP stream; pass-exit rows (tags 4/5/6)
give end-of-pass-0/1/2 hidden states per position. The position-aligned comparison:
  - decode positions are few; the prefill effect shows up in the FIRST decode token's
    pass-exit states and in the prefill step's own pass-exit rows.
  - distance metric: cosine distance + relative L2 between the N-arm and the N=3
    reference for pass-2 exit states (the final pass, apples-to-apples), plus the
    pass-1-exit states as a control (should be near-identical across arms — prefill
    pass 1 always runs; large differences there indicate nondeterminism noise floor).

Anti-vacuity gates:
  - capture must contain pass-exit rows for all 3 arms at >= 8 aligned positions;
  - control distance (pass-1 exit across arms) must be reported; if it's large,
    the comparison is noise-dominated and the pre-screen is inconclusive — say so.

Output: /tmp/passskip_prescreen_report.json + console summary.
"""
import json, os, struct, subprocess, sys, time

EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = '/Users/sonder/dageno-modelbench/sq10.strata'
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'

# Pre-leg audit fixes (2026-12-07, caught before the 94 leg fired):
#  1. CROSS-PROMPT COLLISION: positions restart at 0 per request and every request
#     rides slot 0 here, so (pos, tag) keys collide across prompts and the parser
#     silently compares hidden states of DIFFERENT prompts. Fix: run exactly one
#     prompt per arm execution; position keys are then unambiguous. Statistical
#     breadth comes from gen64 decode positions, not prompt count.
#  2. STALE-ROW POLLUTION: the engine only writes pass-exit rows for passes actually
#     executed (runner.h:4667 pe_valid = num_passes_eff). In reduced-prefill arms,
#     prefill positions never execute pass-2, so any tag-6 rows at prefill positions
#     in the N=1/2 arms are STALE buffer data. Fix: comparisons restricted to
#     positions >= prompt token count (decode positions execute all passes in all
#     arms — the pass count reduction applies to prefill only).
#  3. NOISE-FLOOR CONTROL WAS CONCEPTUALLY BROKEN: the original design compared
#     tag-5 (pass-1 exit) across arms as a noise control on the theory that "prefill
#     pass 1 always runs". But the comparison domain is DECODE positions, where
#     pass-1 exits legitimately depend on the (arm-different) prefill KV — the
#     control would measure signal, not noise. Correct noise floor: repeat the SAME
#     arm (N=3) twice; any nonzero distance there is pure nondeterminism. We now run
#     a fourth capture (N=3 duplicate) for this purpose.
#  4. HTAP_PARALLEL bit-packing: pos bits 24-31 carry the slot id in parallel mode;
#     the parser must mask pos & 0xFFFFFF or positions look corrupted. We now run
#     solo legacy captures, but the mask is applied anyway for safety.
PROMPTS = [
    "Solve step by step: If a train travels 120 km in 1.5 hours, what is its average speed in meters per second?",
]
GEN = 64

def run_arm(npasses, tok):
    dump = f'/tmp/passskip_htap_N{npasses}.bin'
    for suf in ('', '.sweepmeta.json'):
        try:
            os.remove(dump + suf)
        except FileNotFoundError:
            pass
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env['INK_PREFILL_PASSES'] = str(npasses)
    env['INK_HTAP'] = dump
    p = subprocess.Popen([EXE, '--serve', '--native', MODEL, '--draft', 'off',
                          '--parallel', '1', '--max-context', '2048'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env=env)
    t0 = time.time()
    while time.time() - t0 < 300:
        line = p.stdout.readline()
        if not line:
            print('DIED before READY')
            sys.exit(1)
        if line.startswith('READY '):
            break
    for k, text in enumerate(PROMPTS):
        ids = tok.encode(text)
        p.stdin.write('GEN %d %s\n' % (GEN, ','.join(map(str, ids))))
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line or line.startswith('DONE '):
                break
    try:
        p.stdin.write('QUIT\n')
        p.stdin.flush()
        p.wait(timeout=30)
    except Exception:
        p.kill()
    return dump

def parse_htap(path, dim=2304):
    """Records: pos(int) tok(int) tag(int) hidden[dim] float32. tag 4/5/6 = pass-0/1/2 exit."""
    rec = 12 + dim * 4
    out = {}
    if not os.path.exists(path):
        return out
    data = open(path, 'rb').read()
    for i in range(len(data) // rec):
        pos, tok, tag = struct.unpack('<3i', data[i*rec:i*rec+12])
        pos = pos & 0xFFFFFF  # strip parallel-mode slot bits if present
        if tag in (4, 5, 6):
            vec = struct.unpack(f'<{dim}f', data[i*rec+12:(i+1)*rec])
            out[(pos, tag)] = vec
    return out

def cos_dist(a, b):
    dot = sum(x*y for x, y in zip(a, b))
    na = sum(x*x for x in a) ** 0.5
    nb = sum(x*x for x in b) ** 0.5
    if na == 0 or nb == 0:
        return 1.0
    return 1 - dot / (na * nb)

def rel_l2(a, b):
    num = sum((x-y)**2 for x, y in zip(a, b)) ** 0.5
    den = sum(x*x for x in b) ** 0.5
    return num / max(den, 1e-12)

def compare(ref, arm, tag):
    keys = [k for k in ref if k[1] == tag and k in arm]
    if len(keys) < 8:
        return None
    cos_d = sorted(cos_dist(arm[k], ref[k]) for k in keys)
    rl2 = sorted(rel_l2(arm[k], ref[k]) for k in keys)
    n = len(cos_d)
    return {'n': n,
            'cos_median': cos_d[n//2], 'cos_p90': cos_d[int(0.9*n)],
            'rl2_median': rl2[n//2], 'rl2_p90': rl2[int(0.9*n)]}

def main():
    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    plen = len(tok.encode(PROMPTS[0]))
    print(f'[prescreen] prompt len {plen} tokens; comparisons restricted to decode positions >= {plen}', flush=True)
    dumps = {}
    for n in (3, 2, 1):
        print(f'[prescreen] arm N={n} running', flush=True)
        dumps[n] = parse_htap(run_arm(n, tok))
        print(f'[prescreen] arm N={n}: {len(dumps[n])} pass-exit rows', flush=True)
    # noise floor: identical-protocol repeat of the reference arm. Any nonzero
    # distance between two N=3 runs is pure engine nondeterminism — the noise floor
    # the N1/N2-vs-N3 signal must clear.
    print('[prescreen] noise-floor arm N=3 (repeat) running', flush=True)
    dumps['3r'] = parse_htap(run_arm(3, tok))

    ref = dumps[3]
    report = {'arms': {str(n): len(dumps[n]) for n in dumps}}
    # filter stale-prefill pollution: only decode positions (all passes execute there
    # in every arm); prefill positions in reduced arms carry stale/unwritten tag-6 rows
    for n in dumps:
        dumps[n] = {k: v for k, v in dumps[n].items() if k[0] >= plen}
    report['decode_positions'] = {str(n): len(dumps[n]) for n in dumps}
    for tag, label in ((5, 'pass1-exit-control'), (6, 'pass2-exit-main')):
        report[label] = {}
        for n in (1, 2):
            r = compare(ref, dumps[n], tag)
            report[label][f'N{n}_vs_N3'] = r
        # noise floor from the same-arm repeat, per tag
        rrep = compare(dumps['3r'], ref, tag)
        report[label]['N3repeat_vs_N3'] = rrep

    main2 = report['pass2-exit-main'].get('N2_vs_N3')
    noise_rep = report['pass2-exit-main'].get('N3repeat_vs_N3')
    if main2 and noise_rep:
        noise = noise_rep['cos_p90']
        sig = main2['cos_p90']
        report['noise_floor_cos_p90'] = noise
        report['signal_cos_p90'] = sig
        report['noise_floor_meaning'] = 'N=3 repeated-run pass2-exit cos distance (pure nondeterminism)'
        if noise > max(sig * 0.5, 1e-6):
            report['verdict'] = 'INCONCLUSIVE — nondeterminism noise floor within 2x of signal'
        elif sig < 0.05:
            report['verdict'] = 'EASY — pass-2 prefill nearly sufficient; bias-capacity probe justified'
        elif sig < 0.2:
            report['verdict'] = 'MODERATE — adaptation needed; arm-A (KV memcpy) recommended over arm-Z'
        else:
            report['verdict'] = 'HARD — representational gap large; re-scope before training investment'
        print(f"pass2-exit N2 vs N3: cos p90 {sig:.4f} (repeat-noise floor {noise:.4f})")
        print(f"verdict: {report['verdict']}")
    else:
        report['verdict'] = 'FAILED — insufficient aligned pass-exit rows (anti-vacuity)'
        print(report['verdict'])

    json.dump(report, open('/tmp/passskip_prescreen_report.json', 'w'), indent=1)
    print('wrote /tmp/passskip_prescreen_report.json')

if __name__ == '__main__':
    main()
