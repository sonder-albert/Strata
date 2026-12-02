#!/usr/bin/env python3
"""analyze_lb_bench.py — read the four canonical bench outputs and produce the
verdict table for the LoopBridge writeup. Run after all legs complete.

Usage: python3 analyze_lb_bench.py [--write-fill]   # --write-fill patches WRITEUP-DRAFT.md
"""
import json, sys, os, re

FILES = {
    'gsm8k_lb32':  '/tmp/gsm8k_lb32_n150.json',
    'gsm8k_base33':'/tmp/gsm8k_base33_n150.json',
    'mmlu_lb32':   '/tmp/mmlu_lb32_n500.json',
    'mmlu_base33': '/tmp/mmlu_base33_n500.json',
}

def load(path):
    if not os.path.exists(path):
        return None
    try:
        return json.load(open(path))
    except Exception as e:
        return {'_error': str(e)}

def gsm8k_verdict(d):
    if d is None: return None
    cov = d.get('coverage', 0)
    if cov < 0.95:
        return {'status': 'INCOMPLETE coverage=%.2f — do not use' % cov}
    return {
        'status': 'ok',
        'acc': d.get('acc'),
        'strict_acc': d.get('strict_acc'),
        'number_acc': d.get('number_acc'),
        'tok_per_s': d.get('tok_per_s'),
        'time_s': d.get('time_s'),
        'coverage': cov,
        'correct': d.get('correct'),
        'n': d.get('n'),
    }

def mmlu_verdict(d):
    if d is None: return None
    nop = d.get('noparse', 0)
    n = d.get('n', 500)
    if nop / max(n,1) > 0.2:
        return {'status': 'INCOMPLETE noparse=%d/%d — do not use' % (nop, n)}
    return {
        'status': 'ok',
        'acc': d.get('acc'),
        'correct': d.get('correct'),
        'n': n,
        'elapsed': d.get('elapsed'),
    }

def main():
    out = {}
    out['gsm8k_lb32'] = gsm8k_verdict(load(FILES['gsm8k_lb32']))
    out['gsm8k_base33'] = gsm8k_verdict(load(FILES['gsm8k_base33']))
    out['mmlu_lb32'] = mmlu_verdict(load(FILES['mmlu_lb32']))
    out['mmlu_base33'] = mmlu_verdict(load(FILES['mmlu_base33']))

    print('== LoopBridge canonical bench verdict ==')
    for k, v in out.items():
        if v is None:
            print('%-14s MISSING' % k)
        elif v.get('status') != 'ok':
            print('%-14s %s' % (k, v['status']))
        elif k.startswith('gsm8k'):
            print('%-14s acc=%.3f strict=%s number=%s tok/s=%.1f time=%.0fs cov=%.2f' % (
                k, v['acc'], v['strict_acc'], v['number_acc'], v['tok_per_s'], v['time_s'], v['coverage']))
        else:
            print('%-14s acc=%.3f correct=%s/%s elapsed=%ss' % (k, v['acc'], v['correct'], v['n'], v['elapsed']))

    # headline comparison
    gl, gb = out['gsm8k_lb32'], out['gsm8k_base33']
    ml, mb = out['mmlu_lb32'], out['mmlu_base33']
    print()
    if gl and gb and gl.get('status')=='ok' and gb.get('status')=='ok':
        da = gl['acc'] - gb['acc']
        sp = gl['tok_per_s'] / max(gb['tok_per_s'], 0.01)
        print('gsm8k: lb32 acc %+.1fpp vs base33; decode speed x%.2f' % (da*100, sp))
        print('verdict:', 'QUALITY-HELD' if da >= -0.02 else 'QUALITY-REGRESSED', '(tolerance -2pp)')
    if ml and mb and ml.get('status')=='ok' and mb.get('status')=='ok':
        da = ml['acc'] - mb['acc']
        print('mmlu:  lb32 acc %+.1fpp vs base33' % (da*100))
        print('verdict:', 'QUALITY-HELD' if da >= -0.02 else 'QUALITY-REGRESSED', '(tolerance -2pp)')

    if '--write-fill' in sys.argv:
        wp = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'WRITEUP-DRAFT.md')
        txt = open(wp).read()
        def fmt(v, spec):
            if not v or v.get('status')!='ok': return 'INCOMPLETE'
            return spec(v)
        txt = txt.replace('| gsm8k canonical n=150 lb32 | [PENDING] |',
            '| gsm8k canonical n=150 lb32 | %s |' % fmt(out['gsm8k_lb32'], lambda v: '%.1f%% lenient / %s strict (n=%d)' % (v['acc']*100, v['strict_acc'], v['n'])))
        txt = txt.replace('| gsm8k canonical n=150 base33 | [PENDING] |',
            '| gsm8k canonical n=150 base33 | %s |' % fmt(out['gsm8k_base33'], lambda v: '%.1f%% lenient / %s strict (n=%d)' % (v['acc']*100, v['strict_acc'], v['n'])))
        txt = txt.replace('| mmlu n=500 lb32 | [PENDING] |',
            '| mmlu n=500 lb32 | %s |' % fmt(out['mmlu_lb32'], lambda v: '%.1f%% (%s/%s)' % (v['acc']*100, v['correct'], v['n'])))
        txt = txt.replace('| mmlu n=500 base33 | [PENDING] |',
            '| mmlu n=500 base33 | %s |' % fmt(out['mmlu_base33'], lambda v: '%.1f%% (%s/%s)' % (v['acc']*100, v['correct'], v['n'])))
        open(wp, 'w').write(txt)
        print()
        print('WRITEUP-DRAFT.md updated (re-run with fresh eyes before publishing)')

if __name__ == '__main__':
    main()
