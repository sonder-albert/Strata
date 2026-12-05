"""Reward judge for openr1-style answers: exact numeric match first, sympy
equivalence for symbolic answers. Designed for GRPO reward shaping.

Usage:
  reward_judge.py selftest                      — built-in correctness suite
  reward_judge.py scan POOL.jsonl [--out report.json]  — classify pool answers

Judgement tiers (from traj-and-eval-forensics.md):
  numeric  — integer/fraction/decimal answers: exact rational comparison
  symbolic — latex/sympy expressions: parse both sides, test simplification to zero
  judge    — proofs, multi-part or unparseable: not auto-judgeable (needs LLM judge
             or exclusion from GRPO reward)

Deliberate conservatism: a false positive reward is worse than a false negative.
Any parse ambiguity => not judgeable, never a guess.
"""
import json
import re
import sys
from fractions import Fraction


# ---------- extraction ----------

def extract_answer(text):
    """Pull the final answer out of model output. openr1 models emit \\boxed{}
    or ####; fall back to trailing math fragment."""
    if not text:
        return None
    m = list(re.finditer(r'\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}', text))
    if m:
        return m[-1].group(1).strip()
    m = re.search(r'####\s*(.+?)(?:\n|$)', text)
    if m:
        return m.group(1).strip().rstrip('.')
    return None


# ---------- normalization ----------

_LATEX_STRIP = [
    (r'\\mathrm\{[^}]*\}', ''), (r'\\text\{[^}]*\}', ''), (r'\\textbf\{[^}]*\}', ''),
    (r'\\mbox\{[^}]*\}', ''), (r'~', ''), (r'\\!', ''), (r'\\,', ''), (r'\\;', ''),
    (r'\\quad', ''), (r'\\qquad', ''), (r'\$', ''), (r'\\%', '%'),
    (r'\\left', ''), (r'\\right', ''),
]

def normalize_latex(s):
    if s is None:
        return ''
    s = s.strip()
    for pat, rep in _LATEX_STRIP:
        s = re.sub(pat, rep, s)
    s = s.strip().rstrip('.')
    # \dfrac/\tfrac -> \frac
    s = s.replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac')
    return s


# ---------- numeric tier ----------

def parse_numeric(s):
    """Exact rational parse of plain numeric strings. Returns Fraction or None."""
    if s is None:
        return None
    t = normalize_latex(s).replace(',', '').replace(' ', '')
    # plain integer/decimal
    if re.fullmatch(r'-?\d+', t):
        return Fraction(int(t))
    if re.fullmatch(r'-?\d*\.\d+', t):
        return Fraction(t)
    # simple fraction a/b or \frac{a}{b}
    m = re.fullmatch(r'(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)', t)
    if m:
        return Fraction(m.group(1)) / Fraction(m.group(2))
    m = re.fullmatch(r'(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}', t)
    if m:
        sign = -1 if m.group(1) == '-' else 1
        return sign * Fraction(int(m.group(2)), int(m.group(3)))
    # percentage: treat as number/100
    m = re.fullmatch(r'(-?\d+(?:\.\d+)?)%', t)
    if m:
        return Fraction(m.group(1)) / 100
    return None


# ---------- symbolic tier ----------

def parse_sympy(s):
    """Best-effort sympy parse of a latex-ish expression. Returns expr or None.
    Deliberately narrow: only single expressions, no multi-part (a=1,b=2)."""
    t = normalize_latex(s)
    if not t or len(t) > 200:
        return None
    # reject multi-part / assignment / proof-ish answers
    if ',' in t or '=' in t or '\\forall' in t or len(t.split()) > 12:
        return None
    try:
        from sympy.parsing.latex import parse_latex
        return parse_latex(t)
    except Exception:
        pass
    # fallback: plain python-ish arithmetic
    try:
        from sympy import sympify
        if re.fullmatch(r'[\d\s\.\+\-\*/\(\)\^a-zA-Z_]+', t):
            return sympify(t.replace('^', '**'))
    except Exception:
        pass
    return None


# ---------- judge ----------

def judge(model_answer, gold_answer):
    """Returns dict with verdict in {correct, wrong, not_judgeable} and tier."""
    if model_answer is None or gold_answer is None:
        return {'verdict': 'not_judgeable', 'tier': 'missing', 'why': 'missing answer'}
    ma = normalize_latex(extract_answer(model_answer) or model_answer)
    ga = normalize_latex(gold_answer)
    if not ma or not ga:
        return {'verdict': 'not_judgeable', 'tier': 'missing', 'why': 'empty after normalize'}

    # tier 1: exact string match after normalization
    if ma == ga:
        return {'verdict': 'correct', 'tier': 'exact', 'why': ''}

    # tier 2: numeric exact rational comparison
    mn, gn = parse_numeric(ma), parse_numeric(ga)
    if mn is not None and gn is not None:
        return {'verdict': 'correct' if mn == gn else 'wrong', 'tier': 'numeric', 'why': ''}
    # numeric model vs numeric-valued gold with units stripped is intentionally NOT
    # attempted: unit-mismatch false positives are worse than judging nothing.

    # tier 3: symbolic equivalence via sympy (both sides must parse)
    ms, gs = parse_sympy(ma), parse_sympy(ga)
    if ms is not None and gs is not None:
        try:
            from sympy import simplify
            diff = simplify(ms - gs)
            if diff == 0:
                return {'verdict': 'correct', 'tier': 'symbolic', 'why': ''}
            # also try ratio=1 for factored forms
            return {'verdict': 'wrong', 'tier': 'symbolic', 'why': f'diff={str(diff)[:60]}'}
        except Exception as e:
            return {'verdict': 'not_judgeable', 'tier': 'symbolic', 'why': f'simplify err {e}'}

    return {'verdict': 'not_judgeable', 'tier': 'unparseable',
            'why': f'model_num={mn is not None} gold_num={gn is not None} model_sym={ms is not None} gold_sym={gs is not None}'}


# ---------- selftest ----------

def selftest():
    cases = [
        # (model_output, gold, expected_verdict)
        ('The answer is \\boxed{42}.', '42', 'correct'),
        ('... #### 42', '42', 'correct'),
        ('\\boxed{4/10}', '0.4', 'correct'),
        ('\\boxed{\\frac{1}{2}}', '0.5', 'correct'),
        ('\\boxed{\\frac{3}{6}}', '\\frac{1}{2}', 'correct'),
        ('\\boxed{18}', '18', 'correct'),
        ('\\boxed{19}', '18', 'wrong'),
        ('\\boxed{2\\sqrt{3}}', '2\\sqrt{3}', 'correct'),
        ('\\boxed{12}', 'v_{R}=4\\mathrm{~}/\\mathrm{},v_{B}=10', 'not_judgeable'),
        ('\\boxed{x+1}', '1+x', 'correct'),
        ('\\boxed{50%}', '0.5', 'correct'),
    ]
    npass = 0
    for out, gold, want in cases:
        r = judge(out, gold)
        ok = r['verdict'] == want
        npass += ok
        print(f"{'PASS' if ok else 'FAIL'} [{r['tier']}] model={out[-30:]!r} gold={gold!r} -> {r['verdict']} (want {want}) {r['why'][:40]}")
    print(f'selftest {npass}/{len(cases)}')
    return npass == len(cases)


# ---------- pool scan ----------

def scan(path, out):
    rows = [json.loads(l) for l in open(path)]
    tiers = {}
    examples = {}
    for r in rows:
        ga = r.get('answer', '')
        n = parse_numeric(ga)
        if n is not None:
            t = 'numeric'
        elif parse_sympy(ga) is not None:
            t = 'symbolic-parseable'
        else:
            t = 'judge-only'
        tiers[t] = tiers.get(t, 0) + 1
        examples.setdefault(t, ga[:80])
    rep = {'n': len(rows), 'tiers': tiers, 'examples': examples}
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    if out:
        json.dump(rep, open(out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        sys.exit(0 if selftest() else 1)
    if len(sys.argv) > 1 and sys.argv[1] == 'scan':
        out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else ''
        scan(sys.argv[2], out)
    else:
        print(__doc__)
