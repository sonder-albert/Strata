"""canonical_aggregate.py — assemble canonical-protocol bench results into the
upstream-PR / HF-publish evidence table.

Consumes the JSON artifacts of the canonical queue legs (q16-q31) plus the
serving-exactness discipline (wave27: E0/E1/E2 tiers, T0/T1 timing evidence).
Output: markdown table + json, written to research/canonical-evidence.md

Usage: canonical_aggregate.py [--out ~/dageno-modelbench/research/canonical-evidence.md]
"""
import argparse, glob, json, os, subprocess, time

BENCHES = [
    # (key, artifact glob, metric extractor, reference)
    ("gsm8k-canonical", "/tmp/gsm8k*canonical*.json", None, "nokeep stock: strict 67.1% / number 96.3%"),
    ("math500-canonical", "/tmp/math500*.json", None, "nokeep stock: 92.6% is_equiv"),
    ("mmlu-canonical", "/tmp/mmlu*canonical*.json", None, "nokeep stock: 89.6% (n2000)"),
    ("arc-c", "/tmp/arc*.json", None, "internal control"),
    ("ifeval", "/tmp/ifeval_full.json", None, "strict prompt-level acc"),
    ("niah-fp8", "/tmp/niah*fp8*.json", None, "length-conditioned gate"),
    ("niah-fp16", "/tmp/niah*fp16*.json", None, "control"),
    ("humaneval", "/tmp/humaneval*.json", None, "nokeep stock: 99.4%"),
]


def scan_any_json(obj, keys):
    """Recursively find first present key in nested dict/list structure."""
    if isinstance(obj, dict):
        for k in keys:
            if k in obj and isinstance(obj[k], (int, float)):
                return obj[k]
        for v in obj.values():
            r = scan_any_json(v, keys)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = scan_any_json(v, keys)
            if r is not None:
                return r
    return None


def extract(path):
    try:
        d = json.load(open(path))
    except Exception as e:
        return {"error": str(e)[:80]}
    out = {"file": os.path.basename(path)}
    for keys, name in [
        (["strict_acc", "strict"], "strict"),
        (["number_acc", "number"], "number"),
        (["acc", "accuracy"], "acc"),
        (["is_equiv", "equiv"], "is_equiv"),
        (["prompt_level_acc", "strict_prompt_acc"], "ifeval_strict"),
        (["passes", "passed"], "niah_pass"),
        (["n"], "n"),
        (["tok_per_s"], "tok_s"),
    ]:
        v = scan_any_json(d, keys)
        if v is not None:
            out[name] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.expanduser('~/dageno-modelbench/research/canonical-evidence.md'))
    args = ap.parse_args()

    try:
        rev = subprocess.check_output(['git', '-C', os.path.expanduser('~/dageno-modelbench/strata-fork'),
                                       'rev-parse', '--short', 'HEAD'], text=True).strip()
    except Exception:
        rev = 'unknown'

    lines = [f"# Canonical evidence assembly ({time.strftime('%Y-%m-%d %H:%M')}, engine git {rev})",
             "",
             "Protocol: official chat template + effort 0.9 + bare boxed + gen4096 + strict/number dual",
             "scoring; MC lanes via mc_eval --chat 0.9 --reasoning. Reference frame: nokeep stock.",
             "",
             "| bench | artifact | key metrics | reference | status |",
             "|---|---|---|---|---|"]
    rows = []
    for key, pattern, _, ref in BENCHES:
        files = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
        if not files:
            lines.append(f"| {key} | — | — | {ref} | **missing** |")
            rows.append({"bench": key, "status": "missing"})
            continue
        d = extract(files[0])
        metrics = " / ".join(f"{k}={v}" for k, v in d.items() if k not in ("file", "error") and isinstance(v, (int, float)))
        metrics = metrics or "(no numeric metrics found)"
        status = "error" if "error" in d else "present"
        lines.append(f"| {key} | {d.get('file','?')} | {metrics} | {ref} | {status} |")
        rows.append({"bench": key, "file": d.get("file"), "metrics": metrics, "status": status})

    lines += ["",
              "## Assembly notes",
              "- Rows marked missing are queue legs not yet executed or artifacts not yet written.",
              "- Compare hybrid/unbound variants only within this table's protocol; legacy gen768",
              "  numbers are internal-only and never enter upstream evidence.",
              "- Exactness tier for serving claims: E0 bit-exact / E1 output-equivalent (report near-tie",
              "  margins) / E2 deliberate quality change. tok/s evidence: T0 end-to-end only."]

    out = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, 'w').write('\n'.join(lines) + '\n')
    json_out = out.replace('.md', '.json')
    json.dump(rows, open(json_out, 'w'), indent=1)
    print(f"written {out} + {json_out}")
    missing = [r['bench'] for r in rows if r['status'] == 'missing']
    print("missing:", ', '.join(missing) if missing else 'none')


if __name__ == '__main__':
    main()
