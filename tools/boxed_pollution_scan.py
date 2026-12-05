#!/usr/bin/env python3
"""Boxed-format pollution scanner for gsm8k_eval detail JSONs (run10 acceptance gate).

Reads one or more gsm8k_eval --boxed output files and decomposes strict misses:
  - number-correct-but-strict-miss  (the pollution class run10 must reduce to <=3/150)
  - both-miss                       (wrong answer, not a format problem)
  - strict-correct                  (clean)
Also extracts representative polluted boxed payloads for forensics.

Usage: python boxed_pollution_scan.py /tmp/gsm8k_run9-adam-step28.json [more.json ...]
"""
import json
import re
import sys


def boxed_spans(text):
    out = []
    for m in re.finditer(r'\\boxed\s*\{', text):
        i = m.end()
        depth = 1
        while i < len(text) and depth:
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
            i += 1
        if depth == 0:
            out.append(text[m.end():i - 1])
    return out


def number_value_lenient(s):
    """Single distinct number in the string, units/percent/currency stripped; None otherwise."""
    t = re.sub(r'\\(?:text|textbf|textit|textrm|mathrm|mathbf|mbox|operatorname)\s*\{([^{}]*)\}', r' \1 ', s)
    t = t.replace(',', '').replace('\\%', '').replace('%', '').replace('\\$', '').replace('$', '')
    vals = set(re.findall(r'-?(?:\d+(?:\.\d+)?|\.\d+)', t))
    return float(vals.pop()) if len(vals) == 1 else None


def scan(path):
    d = json.load(open(path))
    detail = d.get('detail', [])
    rows = {'strict_ok': 0, 'polluted': 0, 'wrong': 0, 'not_run': 0, 'no_box': 0}
    examples = []
    for r in detail:
        if r.get('status') != 'finished':
            rows['not_run'] += 1
            continue
        gold = r.get('gold')
        try:
            goldn = float(str(gold).replace(',', '').strip())
        except (TypeError, ValueError):
            continue
        text = (r.get('head') or '') + (r.get('tail') or '')
        boxes = boxed_spans(text)
        if not boxes:
            rows['no_box'] += 1
            rows['wrong'] += 1
            continue
        raw = boxes[-1].strip().replace(',', '').replace('\\!', '').replace(' ', '')
        strict_ok = False
        try:
            strict_ok = abs(float(raw) - goldn) <= 1e-6 * max(1.0, abs(goldn))
        except ValueError:
            strict_ok = False
        if strict_ok:
            rows['strict_ok'] += 1
            continue
        # strict miss — is the lenient number right?
        lv = number_value_lenient(boxes[-1])
        if lv is not None and abs(lv - goldn) <= 1e-6 * max(1.0, abs(goldn)):
            rows['polluted'] += 1
            if len(examples) < 8:
                examples.append({'rid': r.get('rid'), 'boxed': boxes[-1][:80], 'gold': gold})
        else:
            rows['wrong'] += 1
    n = sum(rows[k] for k in ('strict_ok', 'polluted', 'wrong'))
    return {
        'file': path, 'model': (d.get('protocol') or {}).get('model', '?'),
        'scored': n, **rows,
        'pollution_per_150': round(rows['polluted'] / max(1, n) * 150, 1),
        'examples': examples,
    }


def main():
    for p in sys.argv[1:]:
        try:
            r = scan(p)
        except Exception as e:
            print(f'{p}: ERROR {e}')
            continue
        print(f"{r['file']}\n  model={r['model']}\n  scored={r['scored']} strict_ok={r['strict_ok']} "
              f"polluted={r['polluted']} wrong={r['wrong']} not_run={r['not_run']} "
              f"pollution/150={r['pollution_per_150']}")
        for ex in r['examples']:
            print(f"  polluted e.g. rid={ex['rid']} boxed={ex['boxed']!r} gold={ex['gold']}")


if __name__ == '__main__':
    main()
