"""Generate the run12 constraint pools (training + hidden-gate holdout).

run12 is the pre-registered second round of RUN11-PREP-DRAFT §4: run11-step16 passed
H4 (in-distribution constraint satisfaction) but failed H1 (ifeval strict 32.35% vs
run10-step12 32.0%), i.e. generalization to unsynthesized types. The training pool
is therefore regenerated with the expanded 25-type synthesizer.

Artifacts (v2, nothing overwritten — the run11 v1 files are evidence and stay):
  ../prompts_constraints_v2.jsonl         — training pool, seed 44
  ../prompts_constraints_holdout_v2.jsonl — hidden-gate holdout, seed 45

Disjointness:
  * train vs holdout: exact-prompt exclusion, both directions, same as run11.
  * v2 vs v1 train pool: also excluded. v1 rows went through training; even though
    v2 rows come from a different type mixture, exact-prompt collisions are possible
    in the finite combinatorial space, and a holdout row that coincides with a v1
    training row would silently inflate the in-distribution gate.

Usage:
  python3 gen_run12_pools.py            # generate both pools + sanity report
  python3 gen_run12_pools.py --check    # re-verify existing artifacts only
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN8 = HERE.parent
sys.path.insert(0, str(HERE))

import synth_constraints as sc  # noqa: E402

TRAIN_V1 = RUN8 / "prompts_constraints.jsonl"
TRAIN_V2 = RUN8 / "prompts_constraints_v2.jsonl"
HOLDOUT_V2 = RUN8 / "prompts_constraints_holdout_v2.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def synth_unique(rng: random.Random, n: int, n_inst_weights, banned: set,
                 id_prefix: str | None = None) -> list[dict]:
    rows, seen = [], set(banned)
    while len(rows) < n:
        n_inst = rng.choices([1, 2, 3], n_inst_weights)[0]
        row = sc.synth_row(rng, n_inst)
        if row["prompt"] in seen:
            continue
        seen.add(row["prompt"])
        if id_prefix:
            row["id"] = f"{id_prefix}-{len(rows)}"
        rows.append(row)
    return rows


def validate_constraint_rows(rows: list[dict]) -> list[str]:
    """Every row: parseable spec, >=1 instruction, unique + pairwise-compatible ids,
    all ids in the official registry, kwargs buildable."""
    sys.path.insert(0, "/Users/sonder/dageno-modelbench/bench-data/ifeval-checker")
    from instruction_following_eval import instructions_registry
    problems = []
    for r in rows:
        try:
            spec = json.loads(r["gold"])
        except Exception as e:
            problems.append(f"{r.get('id', '?')}: gold json unparseable: {e}")
            continue
        insts = spec.get("instructions", [])
        if not insts:
            problems.append(f"{r.get('id', '?')}: empty instruction list")
            continue
        ids = [i["id"] for i in insts]
        if len(ids) != len(set(ids)):
            problems.append(f"{r.get('id', '?')}: duplicate instruction ids {ids}")
        if len(ids) > 3:
            problems.append(f"{r.get('id', '?')}: {len(ids)} instructions, spec max is 3")
        for i, x in enumerate(ids):
            for y in ids[i + 1:]:
                if not sc.compatible(x, y):
                    problems.append(f"{r.get('id', '?')}: conflicting pair {x}+{y}")
        for inst in insts:
            cls = instructions_registry.INSTRUCTION_DICT.get(inst["id"])
            if cls is None:
                problems.append(f"{r.get('id', '?')}: unknown instruction {inst['id']}")
                continue
            try:
                checker = cls(inst["id"])
                checker.build_description(**(inst.get("kwargs") or {}))
            except Exception as e:
                problems.append(f"{r.get('id', '?')}: {inst['id']} kwargs rejected: {e}")
    return problems


def type_histogram(rows: list[dict]) -> dict:
    from collections import Counter
    c = Counter()
    for r in rows:
        for i in json.loads(r["gold"])["instructions"]:
            c[i["id"]] += 1
    return dict(c.most_common())


def main() -> None:
    check_only = "--check" in sys.argv[1:]
    n_train = 600
    n_holdout = 60
    weights = [30, 45, 25]  # spec §2.1: 30% 1 inst / 45% 2 / 25% 3

    train_v1_prompts = {r["prompt"] for r in read_jsonl(TRAIN_V1)}

    if check_only:
        rows_train = read_jsonl(TRAIN_V2)
        rows_hold = read_jsonl(HOLDOUT_V2)
    else:
        # training pool: seed 44, must not collide with v1 train (already trained on)
        rng_t = random.Random(44)
        rows_train = synth_unique(rng_t, n_train, weights, banned=train_v1_prompts)
        # holdout: seed 45, must not collide with v1 train OR v2 train
        rng_h = random.Random(45)
        banned_h = train_v1_prompts | {r["prompt"] for r in rows_train}
        rows_hold = synth_unique(rng_h, n_holdout, weights, banned=banned_h,
                                 id_prefix="constraints-holdout-v2")

    train_prompts = {r["prompt"] for r in rows_train}
    hold_prompts = {r["prompt"] for r in rows_hold}
    hist_train = {k: sum(1 for r in rows_train
                         if len(json.loads(r["gold"])["instructions"]) == k)
                  for k in (1, 2, 3)}
    hist_hold = {k: sum(1 for r in rows_hold
                        if len(json.loads(r["gold"])["instructions"]) == k)
                 for k in (1, 2, 3)}
    rep = {
        "train_rows": len(rows_train),
        "train_inst_count_hist": hist_train,
        "train_type_histogram": type_histogram(rows_train),
        "train_types_covered": len(type_histogram(rows_train)),
        "train_overlap_with_v1": sum(1 for r in rows_train if r["prompt"] in train_v1_prompts),
        "holdout_rows": len(rows_hold),
        "holdout_inst_count_hist": hist_hold,
        "holdout_type_histogram": type_histogram(rows_hold),
        "holdout_types_covered": len(type_histogram(rows_hold)),
        "holdout_overlap_with_train_v2": len(hold_prompts & train_prompts),
        "holdout_overlap_with_train_v1": sum(1 for r in rows_hold if r["prompt"] in train_v1_prompts),
        "train_spec_problems": validate_constraint_rows(rows_train),
        "holdout_spec_problems": validate_constraint_rows(rows_hold),
    }
    printable = {k: v for k, v in rep.items() if "histogram" not in k and "problems" not in k}
    print(json.dumps(printable, indent=1))
    print("train type histogram:", json.dumps(rep["train_type_histogram"], indent=1))
    print("holdout type histogram:", json.dumps(rep["holdout_type_histogram"], indent=1))

    bad = (rep["train_rows"] != n_train or rep["holdout_rows"] != n_holdout
           or rep["train_overlap_with_v1"] or rep["holdout_overlap_with_train_v2"]
           or rep["holdout_overlap_with_train_v1"]
           or rep["train_spec_problems"] or rep["holdout_spec_problems"]
           or rep["train_types_covered"] < 24 or rep["holdout_types_covered"] < 15)
    if bad:
        print("\nRUN12 POOL SANITY FAILED", file=sys.stderr)
        raise SystemExit(1)
    if not check_only:
        write_jsonl(TRAIN_V2, rows_train)
        write_jsonl(HOLDOUT_V2, rows_hold)
        print(f"\nwritten: {TRAIN_V2} ({len(rows_train)} rows)")
        print(f"written: {HOLDOUT_V2} ({len(rows_hold)} rows)")
    print("run12 pool sanity PASS")


if __name__ == "__main__":
    main()
