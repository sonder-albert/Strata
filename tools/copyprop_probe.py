#!/usr/bin/env python3
"""copy-prop activation probe (2026-12-07) — answers what dspark_speedab cannot:
does INK_COPY_PROP=1 actually fire copy_paths>0 on periodic generation?

86-fixed outcome: copy_paths==0 in BOTH arms even though the matcher logic
provably fires on period-1..4 sequences. Two hypotheses remain:
  H1 generation on the repeat prompt is not periodic enough (model doesn't
     produce exact-repeating token cycles at match>=5)
  H2 the copy path is broken upstream of the matcher (spec_tree gate, verify
     fallback, gen_ids rollback erasure) — matcher input never accumulates
     the repetitions.

Probe design: for BOTH env settings, capture the actual T-line token stream of
the repeat prompt, measure periodicity offline (exact matcher replication),
and read copy_paths/copy_offered/copy_accepted from STATS. Discriminating table:
  periodic + copy_paths>0    => feature works; 86's equality was acceptance-equivalence, fine
  periodic + copy_paths==0   => H2 CONFIRMED: path broken, matcher input or verify gate
  aperiodic + copy_paths==0  => H1: driver prompt inadequate; feature untestable
                                 with this traffic — need edit-workload prompts instead
"""
import json, os, subprocess, sys, time

EXE = '/Users/sonder/modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
EXE = '/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling'
MODEL = '/Users/sonder/dageno-modelbench/sq10.strata'
TOKD = '/Users/sonder/dageno-modelbench/hf-orig'
OUT = '/tmp/copyprop_probe.json'


def copy_proposals_len(gen_ids, cap=8, match=5):
    """exact replication of ink_serve.h copy_proposals — returns proposal length"""
    n = len(gen_ids)
    if n < match + 1:
        return 0
    for length in range(match, 4, -1):
        t0 = n - length
        p = t0 - 1
        while p >= 0:
            if p + length > t0:
                p -= 1
                continue
            if gen_ids[p] != gen_ids[t0]:
                p -= 1
                continue
            k = 0
            while k < length and gen_ids[p + k] == gen_ids[t0 + k]:
                k += 1
            if k != length:
                p -= 1
                continue
            cont = p + length
            m = n - cont
            lim = cap
            if m > lim:
                m = lim
            if m <= 0:
                return 0
            return m
    return 0


def firing_windows(gen_ids, match=5):
    """count of decode steps at which the matcher would have fired, replayed over
    the growing prefix — measures how much opportunity the copy path had."""
    hits = 0
    for n in range(match + 2, len(gen_ids) + 1):
        if copy_proposals_len(gen_ids[:n], match=match) > 0:
            hits += 1
    return hits


def run_arm(env_over, tok):
    env = dict(os.environ)
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    env.update(env_over)
    p = subprocess.Popen([EXE, '--serve', '--native', MODEL, '--draft', 'on',
                          '--parallel', '1', '--max-context', '4096'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env=env)
    while True:
        line = p.stdout.readline()
        if line.startswith('READY ') or not line:
            break
    rep = 'The following is a repetitive pattern: abc abc ' + 'abc ' * 60
    ids = tok.encode(rep)
    p.stdin.write('GENERATE rep 300 temperature=0 seed=99 ' + ','.join(map(str, ids)) + '\n')
    p.stdin.flush()
    toks = []
    t0 = time.time()
    while time.time() - t0 < 600:
        line = p.stdout.readline()
        if not line:
            break
        parts = line.split()
        if parts and parts[0] == 'T':
            toks.append(int(parts[2]))
        elif parts and parts[0] == 'DONE':
            break
    stats = {}
    try:
        p.stdin.write('STATS\n')
        p.stdin.flush()
        import select
        for _ in range(40):
            r, _, _ = select.select([p.stdout], [], [], 0.25)
            if not r:
                break
            line = p.stdout.readline()
            if line.startswith('STATS '):
                for tk in line.split()[1:]:
                    k, _, v = tk.partition('=')
                    try:
                        stats[k] = int(v)
                    except ValueError:
                        stats[k] = v
                break
    except Exception:
        pass
    try:
        p.stdin.write('QUIT\n')
        p.stdin.flush()
        p.wait(timeout=20)
    except Exception:
        p.kill()
    return toks, stats


def main():
    sys.path.insert(0, '/opt/anaconda3/envs/pytorch_venv/lib/python3.11/site-packages')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKD)
    out = {}
    for label, env in [('copy_on', {'INK_COPY_PROP': '1'}), ('copy_off', {'INK_COPY_PROP': '0'})]:
        toks, stats = run_arm(env, tok)
        hits = firing_windows(toks)
        out[label] = {
            'n_tokens': len(toks),
            'firing_windows': hits,
            'copy_paths': stats.get('copy_paths'),
            'copy_offered': stats.get('copy_offered'),
            'copy_accepted': stats.get('copy_accepted'),
            'head40': toks[:40],
        }
        print(f"{label}: ntok={len(toks)} firing_windows={hits} copy_paths={stats.get('copy_paths')} "
              f"offered={stats.get('copy_offered')} accepted={stats.get('copy_accepted')}", flush=True)
    on, off = out['copy_on'], out['copy_off']
    if on['firing_windows'] > 10 and (on['copy_paths'] or 0) > 0:
        verdict = 'WORKS: feature fires on periodic traffic'
    elif on['firing_windows'] > 10 and (on['copy_paths'] or 0) == 0:
        verdict = 'BROKEN: matcher input present but copy path never engages (H2)'
    elif on['firing_windows'] <= 10:
        verdict = 'UNTESTABLE-TRAFFIC: generation not periodic enough — need edit-workload prompts (H1)'
    else:
        verdict = 'INCONCLUSIVE'
    out['verdict'] = verdict
    json.dump(out, open(OUT, 'w'), indent=1)
    print('verdict:', verdict, flush=True)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
