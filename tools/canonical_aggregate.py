"""canonical_aggregate.py — assemble canonical-protocol bench results into the
upstream-PR / HF-publish evidence table.

Consumes the JSON artifacts of the canonical queue legs (q16-q31) plus the
serving-exactness discipline (wave27: E0/E1/E2 tiers, T0/T1 timing evidence).
Output: markdown table + json, written to research/canonical-evidence.md

Usage: canonical_aggregate.py [--out ~/dageno-modelbench/research/canonical-evidence.md]
"""
import argparse, glob, json, os, subprocess, time

BENCHES = [
    # (key, artifact globs in preference order, reference)
    # Canonical artifacts take precedence over legacy pre-protocol files;
    # keys are matched to the REAL writer schemas (wave31 audit):
    #   mc_eval lanes: acc/noparse/n ; gsm8k: strict_acc/number_acc ;
    #   humaneval: pass1 ; niah: pass/total.
    ("gsm8k-canonical", ["/tmp/gsm8k_canonical*.json"], "nokeep stock: strict 67.1% / number 96.3%"),
    ("math500-canonical", ["/tmp/math500_canonical*.json", "/tmp/math500*.json"], "nokeep stock: 92.6% is_equiv (math_verify lenient)"),
    ("mmlu-canonical", ["/tmp/mmlu_canonical*.json"], "nokeep stock: 89.6% (n2000)"),
    ("arc-c", ["/tmp/arcc_canonical*.json", "/tmp/arc_c_canonical*.json"], "internal control"),
    ("ifeval", ["/tmp/ifeval_canonical*.json", "/tmp/ifeval_full.json"], "strict prompt-level acc"),
    ("niah-fp8", ["/tmp/niah_fp8.json"], "length-conditioned gate"),
    ("niah-fp16", ["/tmp/niah_fp16.json"], "control"),
    ("humaneval", ["/tmp/humaneval_canonical*.json", "/tmp/humaneval_sq10.json"], "nokeep stock: 99.4%"),
]

# Per-bench key extractors — a generic recursive scan is WRONG here:
# "passed" exists in humaneval (count of passing problems) and collided with
# niah's passes, and niah uses "pass" singular. Keys must match writer schemas.
def mc_metrics(d):
    return [("acc", d.get("acc")), ("noparse", d.get("noparse")), ("n", d.get("n"))]

EXTRACTORS = {
    "gsm8k-canonical": lambda d: [("strict", d.get("strict_acc")), ("number", d.get("number_acc")), ("n", d.get("n"))],
    "math500-canonical": lambda d: [("acc", d.get("acc")), ("is_equiv", d.get("is_equiv")), ("n", d.get("n"))],
    "mmlu-canonical": mc_metrics,
    "arc-c": mc_metrics,
    "ifeval": lambda d: [("strict", d.get("prompt_level_acc", d.get("strict_prompt_acc"))), ("n", d.get("n"))],
    "niah-fp8": lambda d: [("pass", d.get("pass", d.get("passes"))), ("total", d.get("total"))],
    "niah-fp16": lambda d: [("pass", d.get("pass", d.get("passes"))), ("total", d.get("total"))],
    "humaneval": lambda d: [("pass1", d.get("pass1")), ("n", d.get("n"))],
}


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


def extract(path, bench):
    try:
        d = json.load(open(path))
    except Exception as e:
        return {"error": str(e)[:80]}
    out = {"file": os.path.basename(path)}
    for name, v in EXTRACTORS[bench](d):
        if isinstance(v, (int, float)):
            out[name] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.expanduser('~/dageno-modelbench/research/canonical-table.md'))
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
    for key, patterns, ref in BENCHES:
        files = []
        for pattern in patterns:
            files = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
            if files:
                break
        # gsm8k/mmlu/arc run per-variant: report each canonical file as its own row
        variant_files = files if key in ("gsm8k-canonical", "mmlu-canonical", "arc-c") and len(files) > 1 else files[:1]
        if not files:
            lines.append(f"| {key} | — | — | {ref} | **missing** |")
            rows.append({"bench": key, "status": "missing"})
            continue
        for f in variant_files:
            d = extract(f, key)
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
