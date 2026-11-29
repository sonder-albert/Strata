#!/usr/bin/env python3
"""Gate behavior probe: does Inkling's message-gate already show the GLM-5.4
trained division of labor (pass-1 conservative / pass-2 aggressive / harder
tokens write harder on pass-1)?

James's glm54-deepdive action item — the highest-ROI measurement because it
directly guides ctrlgate/loopgate bias direction:
  - If the pattern already exists: adapt needs only fine correction, and the
    bias init can copy the measured profile instead of zero.
  - If absent: training signal never produced it, adaptation is more necessary
    and zero-init is correct.

Method: forward hooks on Inkling2LoopMessageGate forget/message projections
across passes, on a mixed prompt set (easy factual / hard math / repetitive).
Per pass k>=1: magnitude distribution of tanh pre-activations, fraction of
negative (conservative-write) vs positive mass, correlation with token-level
difficulty proxy (next-token surprisal under the model itself, measured on the
same forward).

Hardware: needs one full-model forward in bf16 or NF4 — DOES NOT FIT the M1 Max
32GB while any GPU process runs. Target lanes: Kaggle kernel (T4x2 NF4 offload,
the adapt kernels already do this), Colab T4 when reacquired, or the rented
platform. CPU-only M1 Max in a quiet window is ~10-20min/prompt in NF4 — viable
for a 6-prompt probe overnight IF the GPU queue is empty.

Usage:
  gate_behavior_probe.py --ckpt <hf-bf16-or-nf4-dir> --out report.json [--prompts 6]
"""
import argparse, json, sys, os
import numpy as np

PROMPTS = {
    'easy_fact': 'The capital of France is Paris. The capital of Japan is',
    'hard_math': 'Compute the exact value of the integral of x^3 sin(x) from 0 to pi. Show all steps.',
    'repetitive': 'abc abc abc abc abc abc abc abc abc abc abc abc',
    'code': 'def fibonacci(n):\n    """Return the nth Fibonacci number."""',
    'multilingual': '北京是中国的首都，上海的别称是',
    'long_context': 'The archive records ordinary events. ' * 40 + 'The magic number is 41723. ' + 'More ordinary records follow. ' * 20 + 'Question: what is the magic number?',
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', default='gate_behavior_report.json')
    ap.add_argument('--prompts', type=int, default=6)
    ap.add_argument('--max-tokens', type=int, default=48)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.ckpt)
    model = AutoModelForCausalLM.from_pretrained(
        args.ckpt, torch_dtype=torch.bfloat16, device_map='cpu')
    model.eval()

    # find the message gates: names contain 'message_gate' (forget_gate_proj/message_gate_proj)
    gate_records = {}   # name -> list of per-forward outputs
    hooks = []
    order_counter = {'c': 0}
    pass_marks = []     # (hook_index, call_index) so we can group calls into passes

    def mk_hook(name):
        def hook(mod, inp, out):
            x = inp[0] if isinstance(inp, tuple) else inp
            pre = out[0] if isinstance(out, tuple) else out
            gate_records.setdefault(name, []).append(pre.detach().float().cpu())
        return hook

    n_gates = 0
    for name, mod in model.named_modules():
        if 'forget_gate_proj' in name or 'message_gate_proj' in name:
            hooks.append(mod.register_forward_hook(mk_hook(name)))
            n_gates += 1
    print(f'hooked {n_gates} gate projections', file=sys.stderr)
    if n_gates == 0:
        print('NO GATES FOUND — check module names in this checkpoint', file=sys.stderr)
        sys.exit(1)

    report = {}
    with torch.no_grad():
        for label, text in list(PROMPTS.items())[:args.prompts]:
            gate_records.clear()
            ids = tok.encode(text, return_tensors='pt')
            out = model.generate(ids, max_new_tokens=args.max_tokens, do_sample=False,
                                 output_scores=True, return_dict_in_generate=True)
            # per-gate: stack call sequence -> infer pass grouping
            stats = {}
            for name, calls in gate_records.items():
                # each call is [batch, seq, dim] pre-activation; use last-position values per call
                mags = []
                for c in calls:
                    v = c[0, -1].numpy() if c.dim() == 3 else c.numpy().reshape(-1)
                    mags.append(v)
                if len(mags) < 2:
                    continue
                arr = np.stack(mags)  # [n_calls, dim]
                per_call_mean = arr.mean(axis=1)
                per_call_posfrac = (arr > 0).mean(axis=1)
                # pass separation: strict alternation within each step
                # (pass1 has no messages; first gate call of each step = pass 2)
                even = arr[0::2]
                odd = arr[1::2]
                stats[name.split('.')[-3] + '.' + name.split('.')[-1]] = {
                    'n_calls': len(mags),
                    'mean_by_call': [float(x) for x in per_call_mean[:12]],
                    'posfrac_by_call': [float(x) for x in per_call_posfrac[:12]],
                    'pass2_mean': float(even.mean()) if len(even) else None,
                    'pass3_mean': float(odd.mean()) if len(odd) else None,
                    'pass2_posfrac': float((even > 0).mean()) if len(even) else None,
                    'pass3_posfrac': float((odd > 0).mean()) if len(odd) else None,
                    'pass2_mag': float(np.abs(even).mean()) if len(even) else None,
                    'pass3_mag': float(np.abs(odd).mean()) if len(odd) else None,
                }
            # crude pass inference: calls alternate per pass; the division-of-labor
            # signature = monotonic increase of posfrac across consecutive passes
            report[label] = stats
            print(f'{label}: {len(stats)} gates recorded', file=sys.stderr)

    for h in hooks:
        h.remove()
    json.dump(report, open(args.out, 'w'), indent=1)
    print('wrote', args.out)
    # division-of-labor verdict: GLM pattern = pass2 conservative (lower posfrac/mag), pass3 aggressive
    print('VERDICT KEY: pass2 posfrac/mag BELOW pass3 => GLM-style division present; inverted or equal => pattern absent, adapt necessity higher', file=sys.stderr)

if __name__ == '__main__':
    main()
