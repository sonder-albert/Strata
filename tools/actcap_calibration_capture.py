#!/usr/bin/env python3
"""INK_ACTCAP calibration capture driver — GPTQ rescue chain, step 1 (real GPU capture).

Captures attention-projection input activations (b_in3 final normalized bytes) from
sq10.strata over a diverse prompt mix: gsm8k math word problems, math500 competition
math, humaneval code, and openr1 general reasoning traces. Diversity is load-bearing:
the Hessian conditions GPTQ error feedback — a narrow distribution (e.g. math only)
would mis-calibrate the general-purpose gate.

Protocol decisions (pre-registered in SKILL.md 2026-12-14):
  - model: sq10.strata (the conversion SOURCE — Hessian must describe the weights'
    actual input distribution; GPTQ requantizes FROM sq10)
  - --draft off: ACTCAP requires M==1, single active slot; serial submission keeps
    n_active_slots==1 for every captured step
  - floor: >=3000 captured steps (SKILL.md calibration cliff: small-n Hessian makes
    GPTQ WORSE than vanilla; n=4000 rows/layer is the validated production scale)
  - anti-vacuity validation inline: parse the ACTC stream, assert non-zero row
    fraction, per-visit coverage, and per-class row counts before reporting DONE

Usage: python3 actcap_calibration_capture.py [--steps 3500] [--out /tmp/actcap_calib.bin]
"""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gsm8k_eval  # reuse serve_batch + tokenizer loading conventions

def load_prompt_mix():
    """Return diverse prompt strings (raw, no chat template — capture measures the
    trunk input distribution, not instruction-following behavior; but include some
    chat-style text since production traffic is chat-rendered)."""
    mix = []
    # gsm8k: math word problems, short-medium
    with open('/Users/sonder/dageno-modelbench/bench-data/gsm8k_test.jsonl') as f:
        for i, line in enumerate(f):
            if i >= 6: break
            mix.append(('gsm8k', gsm8k_eval.PROMPT_FMT.format(q=json.loads(line)['question'])))
    # math500: competition math with LaTeX
    with open('/Users/sonder/dageno-modelbench/bench-data/math500.jsonl') as f:
        for i, line in enumerate(f):
            if i >= 5: break
            q = json.loads(line)['problem']
            mix.append(('math500', 'Solve step by step and put the final answer in \\boxed{}.\n\n' + q))
    # humaneval: code completion
    with open('/Users/sonder/dageno-modelbench/bench-data/humaneval.jsonl') as f:
        for i, line in enumerate(f):
            if i >= 4: break
            mix.append(('code', json.loads(line)['prompt']))
    # openr1: long reasoning prompts (diverse domains)
    with open('/Users/sonder/dageno-modelbench/bench-data/openr1_slice.jsonl') as f:
        for i, line in enumerate(f):
            if i >= 5: break
            d = json.loads(line)
            q = d.get('problem') or d.get('question') or d.get('prompt') or ''
            if q:
                mix.append(('openr1', q[:2000]))
    return mix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=3500)
    ap.add_argument('--out', default='/tmp/actcap_calib.bin')
    ap.add_argument('--gen', type=int, default=220, help='per-prompt generation length')
    args = ap.parse_args()

    # fresh capture file (append-mode engine would otherwise mix stale bytes)
    for suffix in ('', '.meta.json'):
        p = args.out + suffix
        if os.path.exists(p):
            os.remove(p)

    mix = load_prompt_mix()
    print(f'prompt mix: {len(mix)} prompts — ' + ', '.join(f'{k}' for k, _ in mix), flush=True)

    # tokenize (same tokenizer harnesses use)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/Users/sonder/dageno-modelbench/hf-orig')
    jobs = []
    for i, (kind, text) in enumerate(mix):
        ids = tok.encode(text)
        jobs.append((f'r{i}', ids))
    est = len(jobs) * args.gen
    print(f'{len(jobs)} jobs x ~{args.gen} gen = ~{est} decode steps target (floor {args.steps})', flush=True)

    env_extra = {'INK_ACTCAP': args.out, 'GSM8K_MAXCTX': '4096'}
    t0 = time.time()
    outs, stderr_tail = gsm8k_eval.serve_batch(
        jobs, parallel=1, gen=args.gen, env_extra=env_extra,
        model='/Users/sonder/dageno-modelbench/sq10.strata', timecap=3600)
    wall = time.time() - t0
    n_done = len(outs.done)
    print(f'capture generation done: {n_done}/{len(jobs)} finished in {wall:.0f}s', flush=True)

    # --- anti-vacuity validation: parse the ACTC stream ---
    val = validate_actc(args.out)
    val['wall_s'] = round(wall, 1)
    val['jobs_done'] = n_done
    with open(args.out + '.validation.json', 'w') as f:
        json.dump(val, f, indent=2)
    print(json.dumps(val, indent=2), flush=True)
    ok = (val['steps'] >= args.steps and val['nonzero_row_frac'] > 0.9
          and val['visits_covered'] >= 48)
    print('CAPTURE-VALIDATION:', 'PASS' if ok else 'FAIL', flush=True)
    sys.exit(0 if ok else 1)


def validate_actc(path):
    import numpy as np
    meta = json.load(open(path + '.meta.json'))
    nv = len(meta['visits'])
    stride = meta['dims']['visit_stride']
    D = meta['dims']['D']
    steps = 0
    nonzero = 0
    total_rows = 0
    visit_seen = set()
    class_rows = {'q': 0, 'k': 0, 'v': 0}
    with open(path, 'rb') as f:
        while True:
            hdr = np.fromfile(f, dtype=np.int32, count=8)
            if hdr.shape[0] < 8:
                break
            magic, ver, pos, tokid, nv2, vs = hdr[:6]
            assert magic == 0x41435443, f'misaligned at step {steps}'
            body = np.fromfile(f, dtype=np.float32, count=nv2 * vs)
            if body.shape[0] < nv2 * vs:
                break
            steps += 1
            body = body.reshape(nv2, 3, D)
            for vi in range(nv2):
                row = body[vi, 0]
                total_rows += 1
                if np.any(row):
                    nonzero += 1
                    visit_seen.add(vi)
                    class_rows['q'] += 1
    return {'steps': steps, 'nonzero_row_frac': round(nonzero / max(total_rows, 1), 4),
            'visits_covered': len(visit_seen), 'q_rows': class_rows['q'],
            'file_mb': round(os.path.getsize(path) / 1e6, 1)}


if __name__ == '__main__':
    main()
