"""run12 = run11 harness + constraint-spec-diversity round (run12-preregistration, 2026-12-04).

Trigger: run11-step16 acceptance — gsm8k strict 94.7% over the hard gate, but ifeval
strict 32.35% vs run10-step12's 32.0% (H4 passed, H1 flat). Per the RUN11-PREP-DRAFT §4
pre-registered falsification tree this is the "in-distribution learned, generalization
failed" branch: synthetic constraint diversity insufficient (17 types vs ifeval's 25).
Second round = expand spec coverage. Leader decision 2026-12-04: base = run11-step16
(same training chain, single-variable attribution preserved).

Deltas vs run11 (single variable: constraint TYPE coverage 17 -> 25 with official
conflict semantics — everything else frozen):

  1. Data: prompts_constraints_v2.jsonl (seed 44, 600 rows, 25/25 registered machine-
     checkable types, official conflict_make symmetrized map enforced at synthesis —
     see research/run12-constraints-expansion.md). cat_frac unchanged:
     loop 0.40 / constraints 0.20.
  2. Holdout: prompts_constraints_holdout_v2.jsonl (seed 45, 60 rows, zero overlap
     with BOTH the v2 train pool and the v1 run11 training pool) +
     data/gsm8k_holdout64.jsonl unchanged. Gate mechanism identical: base reference
     measured on the step-0 pre-update weights (= the resolved run11-step16 resume
     state), strict-drop > 1 problem or csat-drop > 2pp => not a candidate.
  3. Rewards/patches frozen: strict_quality constraints-routing monkeypatch,
     ngram-rep, completion-penalty, run9/10 threading — all inherited verbatim.

Pre-registered verdict protocol (run12-preregistration.md):
  H1: ifeval strict >= run11-step16's 32.35% + 8pp (canonical n150, same binary A/B).
      EXPECTATION CLAUSE: +4~6pp without reaching +8pp => third round is TASK-TEMPLATE
      expansion (ifeval real tasks are resumes/emails/code, our synth is 6 writing
      templates), NOT project death. Task-type diversity is the remaining gap axis.
  H4 (in-distribution csat) passes while H1 does not move at all =>
      architecture-level branch (loop plan-execute deficiency line), NO fourth
      data-expansion round.
  H2: gsm8k strict drop <= 1.5pp hard gate, unchanged.

  PY=/Users/sonder/dageno-modelbench/tinker-prime/.venv/bin/python
  $PY train_run12.py --dry-run                 # offline config + pool + holdout validation
  $PY train_run12.py --tag run12-constraints --resume-state tinker://... [launch, leader-gated]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))
sys.path.insert(0, str(HERE / "tools"))

import lab_common as lc  # noqa: E402

# ---- run7-local override: paths (identical mechanism to train_run8/9/10) ----------
lc.LAB_DIR = HERE
lc.KEY_PATH = Path("~/.tinker/api_key").expanduser()

import train_rl as trl  # noqa: E402
import rewards as rw  # noqa: E402
import rollout as ro  # noqa: E402

# run10 inherits the run9 reward threading by importing nothing of it — the threading
# lives in train_run10.py's module body. run11 reuses run10's wiring wholesale:
# importing train_run10 executes its module-level patches (token-ID loop reward,
# overlong zone, raw trajectory dumps) exactly once, in this process only.
import train_run10 as _r10  # noqa: E402  (applies the run9/run10 threading; no side effects beyond patching)

# ---- run11 patch 1: strict_quality must route constraints rows to constraints_quality.
# Vendor strict_quality is maths-only + heuristic fallback. In run10 that was correct
# (pool is 100% maths); with constraints rows in the mix the heuristic would silently
# replace the machine-checkable reward the whole round is built on. Process-local
# monkeypatch: vendor file untouched, run7-run10 bit-for-bit preserved.
_orig_strict_quality = rw.strict_quality


def _strict_quality_r11(s: rw.Sample) -> float:
    if s.category == "constraints" and s.gold is not None:
        return rw.constraints_quality(s.answer, s.gold)
    return _orig_strict_quality(s)


rw.strict_quality = _strict_quality_r11

BOXED_SUFFIX = " Please reason step by step, and put your final answer within \\boxed{}."
_CKPT_RE_TEMPLATE = r"^{tag}-step(\d+)$"


# ---------- run11 data merge ----------

def load_merged_pool(args: argparse.Namespace) -> list[dict]:
    """prompts_train_run8.jsonl + prompts_constraints.jsonl as one in-memory pool.
    Constraint rows carry no `id` in the source file; deterministic ids are assigned
    here because dump_samples/dump_trajectories key on row['id']. Overlapping prompts
    (none expected — disjoint generators) would be dropped, constraint row first."""
    rows = lc.read_jsonl(HERE / args.prompts)
    crows = lc.read_jsonl(HERE / args.constraints_prompts)
    seen = {r["prompt"] for r in rows}
    out = list(rows)
    n_skip = 0
    for i, r in enumerate(crows):
        if r["prompt"] in seen:
            n_skip += 1
            continue
        seen.add(r["prompt"])
        if not r.get("id"):
            r = {**r, "id": f"constraints-{i}"}
        out.append(r)
    if n_skip:
        print(f"[run12] dropped {n_skip} constraint rows duplicating training prompts",
              file=sys.stderr)
    return out


def pool_stats(rows: list[dict]) -> dict:
    cats: dict[str, int] = {}
    mixes: dict[str, int] = {}
    for r in rows:
        cats[r.get("category", "?")] = cats.get(r.get("category", "?"), 0) + 1
        m = r.get("mix") or r.get("category", "?")
        mixes[m] = mixes.get(m, 0) + 1
    return {"total": len(rows), "by_category": cats, "by_mix_key": mixes}


# ---------- run11 hidden gate ----------

class GateVerdict:
    """Pure gate logic, unit-testable offline. A checkpoint passes when NEITHER
    regression trips vs the base reference: strict correct-count drop <= gate_strict_drop
    problems AND constraint satisfaction-rate drop <= gate_csat_drop (fraction)."""

    def __init__(self, strict_drop: int = 1, csat_drop: float = 0.02) -> None:
        self.strict_drop = strict_drop
        self.csat_drop = csat_drop

    def passes(self, base: dict, cand: dict) -> tuple[bool, dict]:
        d_strict = base["gsm8k_strict_correct"] - cand["gsm8k_strict_correct"]
        d_csat = base["constraints_sat_rate"] - cand["constraints_sat_rate"]
        ok = d_strict <= self.strict_drop and d_csat <= self.csat_drop
        return ok, {"strict_drop": d_strict, "csat_drop": round(d_csat, 4),
                    "strict_ok": d_strict <= self.strict_drop,
                    "csat_ok": d_csat <= self.csat_drop}


class HiddenGate:
    """Owns holdout evaluation and candidate bookkeeping for one run.

    evaluate(sc) runs both lanes greedily on one sampling client. hook_save() is the
    wrapped save_weights_for_sampler: cadence checkpoints trigger evaluation, base is
    measured once on the pre-update weights of step 0 (the first
    save_weights_and_get_sampling_client call — at that point no optim_step has run,
    so the weights ARE the --resume-state base)."""

    def __init__(self, args: argparse.Namespace, svc, renderer, tok, log_path: Path) -> None:
        self.args = args
        self.svc = svc
        self.renderer = renderer
        self.tok = tok
        self.log_path = log_path
        self.base: dict | None = None
        self.candidates: list[dict] = []
        self.records: list[dict] = []
        self.gate = GateVerdict(args.gate_strict_drop, args.gate_csat_drop)
        self.sem = asyncio.Semaphore(max(4, args.concurrency // 2))
        self._base_measured = False
        self.gsm_rows: list[dict] = []
        self.con_rows: list[dict] = []

    def load_holdout(self) -> None:
        self.gsm_rows = lc.read_jsonl(HERE / self.args.gsm8k_holdout)
        self.con_rows = lc.read_jsonl(HERE / args_constraints_path(self.args))

    def scfg(self) -> ro.SampleCfg:
        # Greedy (spec §2.3); training caps, because cap exposure IS the pathology the
        # gate watches; force_answer_after_cap so capped rows still yield a measurable
        # answer — the same protocol as compare_prime's canonical lanes.
        return ro.SampleCfg(think_cap=self.args.think_cap, answer_cap=self.args.answer_cap,
                            temperature=0.0, effort=self.args.effort, thinking=True,
                            force_answer_after_cap=True)

    async def _rollout_one(self, sc, prompt: str) -> ro.Rollout:
        cfg = self.scfg()
        toks = ro.build_prompt(self.renderer, prompt, cfg)
        return (await ro.rollout_group(sc, toks, 1, cfg, self.sem))[0]

    def _answer_of(self, r: ro.Rollout) -> tuple[str, list[int]]:
        think_ids, answer_ids = ro.split_channels(r.completion, None)
        return self.tok.decode(answer_ids), think_ids

    async def evaluate(self, sc) -> dict:
        """One greedy pass over both holdout lanes on sampling client `sc`."""
        async def one_gsm(row: dict) -> dict:
            r = await self._rollout_one(sc, row["question"] + BOXED_SUFFIX)
            answer, think_ids = self._answer_of(r)
            return {"id": row["id"],
                    "strict": bool(rw.strict_boxed_numeric_match(answer, row["gold"])),
                    "think_tokens": len(think_ids), "cap_hit": r.think_cap_hit}

        async def one_con(row: dict) -> dict:
            r = await self._rollout_one(sc, row["prompt"])
            answer, think_ids = self._answer_of(r)
            spec = json.loads(row["gold"])
            results = []
            import synth_constraints as scmod
            frac, results = scmod.check_answer(row["gold"], answer)
            all_pass = bool(results) and all(results)
            return {"id": row.get("id"), "frac": frac, "all_pass": all_pass,
                    "n_inst": len(spec.get("instructions", [])),
                    "think_tokens": len(think_ids), "cap_hit": r.think_cap_hit}

        gsm = await asyncio.gather(*(one_gsm(r) for r in self.gsm_rows))
        con = await asyncio.gather(*(one_con(r) for r in self.con_rows))
        n_g = len(gsm) or 1
        n_c = len(con) or 1
        return {
            "gsm8k_strict_correct": sum(g["strict"] for g in gsm),
            "gsm8k_n": len(gsm),
            "gsm8k_cap_rate": round(sum(g["cap_hit"] for g in gsm) / n_g, 4),
            "gsm8k_think_tok_mean": round(sum(g["think_tokens"] for g in gsm) / n_g, 1),
            "constraints_sat_rate": round(sum(c["frac"] for c in con) / n_c, 4),
            "constraints_allpass_rate": round(sum(c["all_pass"] for c in con) / n_c, 4),
            "constraints_cap_rate": round(sum(c["cap_hit"] for c in con) / n_c, 4),
            "constraints_n": len(con),
            "rows": {"gsm8k": list(gsm), "constraints": list(con)},
        }

    def record(self, rec: dict) -> None:
        self.records.append(rec)
        line = lc.scrub(json.dumps(rec, ensure_ascii=False, default=str))
        print(f"[hidden-gate] {line}", flush=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as f:
            f.write(line + "\n")

    async def eval_path(self, weights_path: str) -> dict:
        sc = await self.svc.create_sampling_client_async(model_path=weights_path)
        return await self.evaluate(sc)

    async def on_sampler_save(self, name: str, path: str) -> None:
        """Hook for save_weights_for_sampler. Only cadence names {tag}-step{N} trigger;
        sentinel/judgeabort saves are ignored by the regex."""
        m = re.match(_CKPT_RE_TEMPLATE.format(tag=re.escape(self.args.tag)), name)
        if m is None:
            return
        step = int(m.group(1))
        try:
            res = await self.eval_path(path)
        except Exception as e:  # a failed gate eval must not kill training; the
            # checkpoint is conservatively NOT a candidate (spec: strict no-drop).
            self.record({"event": "hidden_gate_eval_error", "step": step,
                         "error": lc.scrub(str(e))[:300], "passes": False})
            return
        if self.base is None:  # paranoia: base should be measured at step 0 already
            self.base = res
        passed, detail = self.gate.passes(self.base, res)
        rec = {"event": "hidden_gate", "step": step, "sampler_path": path,
               "passes": passed, **detail,
               **{k: v for k, v in res.items() if k != "rows"}}
        self.record(rec)
        if passed:
            self.candidates.append({"step": step, "sampler_path": path})

    async def on_step0_weights(self, sc) -> None:
        """Base reference: the pre-update weights at the start of step 0."""
        if self._base_measured:
            return
        self._base_measured = True
        self.base = await self.evaluate(sc)
        self.record({"event": "hidden_gate_base", "step": 0,
                     **{k: v for k, v in self.base.items() if k != "rows"}})

    def final_verdict(self) -> dict:
        last = self.candidates[-1] if self.candidates else None
        out = {"tag": self.args.tag,
               "base": {k: v for k, v in (self.base or {}).items() if k != "rows"},
               "n_candidates": len(self.candidates),
               "release_candidate": last,
               "candidates": self.candidates,
               "note": "release = LAST checkpoint passing the strict no-drop gate, "
                       "never the training endpoint by default (spec §2.3)"}
        (HERE / "logs" / f"hidden_gate_{self.args.tag}.final.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1))
        return out


def args_constraints_path(args: argparse.Namespace) -> str:
    return getattr(args, "constraints_holdout", "prompts_constraints_holdout.jsonl")


def install_hidden_gate(args: argparse.Namespace) -> None:
    """Wrap lc.training_client so the training client it returns carries the gate hooks.
    Process-local: vendor train_rl.py is not edited. train() resolves the renderer and
    service client inside trl.train; we wrap after construction instead by patching the
    factory — the wrapper delegates everything and intercepts the two save paths."""
    orig_factory = lc.training_client
    state: dict = {}

    class GatedClient:
        def __init__(self, inner) -> None:
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        async def save_weights_and_get_sampling_client(self):
            sc = await self._inner.save_weights_and_get_sampling_client()
            gate: HiddenGate = state["gate"]
            await gate.on_step0_weights(sc)
            return sc

        async def save_weights_for_sampler(self, name, ttl_seconds=None):
            out = await self._inner.save_weights_for_sampler(name, ttl_seconds=ttl_seconds)
            gate: HiddenGate = state["gate"]
            await gate.on_sampler_save(name, out.path)
            return out

    async def factory(svc, rank, train_attn, train_mlp, train_unembed, model=None, optimizer=None):
        inner = orig_factory(svc, rank, train_attn, train_mlp, train_unembed,
                             model=model, optimizer=optimizer)
        import inspect
        if inspect.isawaitable(inner):
            inner = await inner
        renderer, tok = lc.renderer_and_tokenizer()
        gate = HiddenGate(args, svc, renderer, tok, HERE / "logs" / f"hidden_gate_{args.tag}.jsonl")
        gate.load_holdout()
        state["gate"] = gate
        return GatedClient(inner)

    lc.training_client = factory
    return state


# ---------- dry run ----------

def dry_run(args: argparse.Namespace) -> None:
    """Offline validation: merged-pool stats, cat_frac arithmetic, reward config flags,
    holdout integrity, RNG-schedule sanity. No network, no Tinker client."""
    rows = load_merged_pool(args)
    stats = pool_stats(rows)
    n = args.prompts_per_step
    per_step = {
        "loop": round(args.loop_share * n),
        "constraints": round(args.constraints_share * n),
        "maths_rest": n - round(args.loop_share * n) - round(args.constraints_share * n),
    }
    cfg = trl.reward_cfg(args)
    print("== run12 dry-run configuration (run9/10 threading: %s) =="
          % ("ACTIVE" if _r10._R9_ACTIVE else "DISABLED"))
    print(json.dumps({
        "tag": args.tag, "steps": args.steps, "optimizer": args.optimizer,
        "resume_state": args.resume_state or "STOCK BASE (fresh LoRA)",
        "pool": stats,
        "cat_frac": {"loop": args.loop_share, "constraints": args.constraints_share},
        "rows_per_step": per_step,
        "reward_optins": {
            "strict_math_quality": cfg.strict_math_quality,
            "use_format_penalty": cfg.use_format_penalty,
            "use_ngram_rep": cfg.use_ngram_rep,
            "ngram_rep_penalty": cfg.ngram_rep_penalty,
            "use_completion_penalty": cfg.use_completion_penalty,
            "completion_penalty": cfg.completion_penalty,
        },
        "hidden_gate": {
            "enabled": args.hidden_gate,
            "gsm8k_holdout": args.gsm8k_holdout,
            "constraints_holdout": args_constraints_path(args),
            "gate_strict_drop": args.gate_strict_drop,
            "gate_csat_drop": args.gate_csat_drop,
            "cadence": f"every {args.save_every} steps",
        },
        "think_cap": args.think_cap, "answer_cap": args.answer_cap,
        "effort": args.effort, "temperature": args.temperature,
        "seed": args.seed, "save_every": args.save_every,
    }, indent=1))

    problems: list[str] = []
    # cat_frac arithmetic: loop + constraints shares must leave room for maths rows.
    if per_step["maths_rest"] < 3:
        problems.append(f"maths rows/step would be {per_step['maths_rest']}: share left "
                        f"after loop {args.loop_share} + constraints {args.constraints_share} "
                        f"of {n} is too thin for the H2 protection signal")
    if stats["by_mix_key"].get("constraints", 0) == 0:
        problems.append("merged pool has zero constraints rows")
    if stats["by_mix_key"].get("loop", 0) == 0:
        problems.append("merged pool has zero mix=loop rows (run10 recipe expects 200)")
    if not cfg.use_ngram_rep or not cfg.use_completion_penalty:
        problems.append("run11/12 companion defenses are OFF: spec requires "
                        "--use-ngram-rep and --use-completion-penalty ON")
    if not cfg.strict_math_quality or not cfg.use_format_penalty:
        print("note: strict_math_quality/format_penalty not both ON — spec inherits "
              "run10/run11 state; verify before launch")

    # holdout integrity (run12: v2 holdout must be disjoint from BOTH v1 and v2 train)
    import gen_run12_pools as g12
    crows = lc.read_jsonl(HERE / args_constraints_path(args))
    grows = lc.read_jsonl(HERE / args.gsm8k_holdout)
    train_v1_prompts = {r["prompt"] for r in lc.read_jsonl(g12.TRAIN_V1)}
    train_v2_prompts = {r["prompt"] for r in lc.read_jsonl(HERE / args.constraints_prompts)}
    spec_problems = g12.validate_constraint_rows(crows)
    overlap_v1 = sum(1 for r in crows if r["prompt"] in train_v1_prompts)
    overlap_v2 = sum(1 for r in crows if r["prompt"] in train_v2_prompts)
    train_openr1_prompts = {r["prompt"] for r in lc.read_jsonl(HERE / "prompts_train_run8.jsonl")}
    gsm_overlap = sum(1 for r in grows if r["question"] in train_openr1_prompts)
    rep = {
        "constraints_rows": len(crows),
        "constraints_overlap_with_train_v2": overlap_v2,
        "constraints_overlap_with_train_v1": overlap_v1,
        "constraint_spec_problems": spec_problems,
        "gsm8k_rows": len(grows),
        "gsm8k_overlap_with_openr1_train_pool": gsm_overlap,
    }
    print("\nholdout report:")
    print(json.dumps(rep, indent=1))
    if spec_problems:
        problems.append(f"holdout spec problems: {spec_problems[:2]}")
    if overlap_v2:
        problems.append("holdout constraints overlap the v2 TRAINING pool — fatal")
    if overlap_v1:
        problems.append("holdout constraints overlap the v1 run11 training pool")
    if gsm_overlap:
        problems.append("gsm8k holdout overlaps the openr1 training pool")
    if rep["constraints_rows"] != 60 or rep["gsm8k_rows"] != 64:
        problems.append(f"holdout sizes wrong: constraints {rep['constraints_rows']}/60, "
                        f"gsm8k {rep['gsm8k_rows']}/64")
    # training pool itself must be the 25-type v2 pool
    train_type_hist = g12.type_histogram(lc.read_jsonl(HERE / args.constraints_prompts))
    n_types = len(train_type_hist)
    print(f"\ntraining constraint pool: {n_types} types covered")
    if n_types < 24:
        problems.append(f"training pool covers only {n_types}/25 types — "
                        f"run12 REQUIRES the expanded v2 pool")

    # RNG batch-composition smoke: replicate pick_batch on the merged pool.
    import random as _rnd
    rng = _rnd.Random(args.seed)
    cat_frac = {"loop": args.loop_share, "constraints": args.constraints_share}
    batch = trl.pick_batch(rng, rows, n, cat_frac)
    got: dict[str, int] = {}
    for r in batch:
        k = trl.mix_key(r)
        got[k] = got.get(k, 0) + 1
    print(f"\nstep-0 batch composition (seed {args.seed}): {got}")
    want_c, want_l = round(args.constraints_share * n), round(args.loop_share * n)
    if got.get("constraints") != want_c or got.get("loop") != want_l:
        problems.append(f"batch composition mismatch: got {got}, want loop {want_l} "
                        f"constraints {want_c}")

    # strict_quality patch smoke: a constraints row scored under strict mode must equal
    # constraints_quality, not the heuristic.
    s = rw.Sample("constraints", "t", "no commas at all here", 100, 10, False, False,
                  gold=json.dumps({"instructions": [{"id": "punctuation:no_comma", "kwargs": {}}]}))
    q = rw.strict_quality(s)
    if q < 1.0:  # 1.0 fraction + 0.25 all-pass = 1.25 expected
        problems.append(f"strict_quality patch broken: constraints row scored {q}, want 1.25")

    # anchor pool (frozen run8 recipe component)
    if args.anchor_n > 0:
        ap = Path(args.anchors)
        if not ap.is_absolute():
            ap = HERE / args.anchors
        if not ap.exists():
            problems.append(f"anchor file missing: {ap}")
        else:
            arows = lc.read_jsonl(ap)
            if len(arows) < args.anchor_n:
                problems.append(f"anchor pool {len(arows)} < --anchor-n {args.anchor_n}")
            else:
                print(f"anchors OK: {len(arows)} rows")

    if problems:
        print("\nBLOCKERS:")
        for p in problems:
            print(f"  - {p}")
        raise SystemExit(1)
    print("\ndry-run OK — no blockers. Launch remains GATED on leader decision "
          "(Tinker balance + queue window).")


# ---------- train driver ----------

async def train(args: argparse.Namespace) -> None:
    """Thin driver over vendor train_rl.train() with the run11 pool, cat_frac, and gate.
    The pool merge happens in-memory here; trl.train reads args.prompts itself, so the
    merged pool is written to a per-run file that nothing else consumes."""
    merged = load_merged_pool(args)
    merged_path = HERE / "data" / f"pool_run12_{args.tag}.jsonl"
    lc.write_jsonl(merged_path, merged)
    args.prompts = str(merged_path.relative_to(HERE))
    args.cat_frac = f"loop={args.loop_share},constraints={args.constraints_share}"
    state = install_hidden_gate(args) if args.hidden_gate else None
    await trl.train(args)
    if state and "gate" in state:
        out = state["gate"].final_verdict()
        rc = out["release_candidate"]
        print(json.dumps({"hidden_gate_final": {**out, "candidates": [
            f"step {c['step']}" for c in out["candidates"]]}}, indent=1, default=str))
        if rc is None:
            print("WARNING: no checkpoint passed the hidden gate — per spec there is no "
                  "release candidate; do not ship the training endpoint.", file=sys.stderr)
        else:
            print(f"release candidate (last passing checkpoint): step {rc['step']} "
                  f"at {rc['sampler_path']}")


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--optimizer", choices=["adam", "dimuon"], default="adam",
                    help="NOT a run11 variable — inherited from the dimuon-vs-adam verdict, "
                         "same resolution discipline as run10")
    ap.add_argument("--no-anchor-sentinel", action="store_true")
    ap.add_argument("--steps", type=int, default=16,
                    help="spec-costed for 16 steps with gates at 4/8/12/16")
    ap.add_argument("--prompts", default="prompts_train_run8.jsonl",
                    help="maths pool (merged in-memory with the constraints pool)")
    ap.add_argument("--constraints-prompts", default="prompts_constraints_v2.jsonl",
                    help="seed-44 v2 constraint training pool (600 rows, 25 types)")
    ap.add_argument("--constraints-share", type=float, default=0.20,
                    help="spec §2.1: cat_frac constraints share of each step's prompt groups")
    ap.add_argument("--paid", action="store_true")
    ap.add_argument("--resume-state", default="",
                    help="run11-step16 trainer state (leader decision 2026-12-04). "
                         "EMPTY = stock base is NOT a run12 configuration")
    ap.add_argument("--off-frac", type=float, default=0.25)
    ap.add_argument("--rp-frac", type=float, default=0.0)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=32)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--attn-only", action="store_true")
    ap.add_argument("--mlp-only", action="store_true")
    ap.add_argument("--train-unembed", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--loss", choices=["importance_sampling", "gspo", "cispo", "ppo"],
                    default="importance_sampling")
    ap.add_argument("--std-norm", action="store_true")
    ap.add_argument("--think-cap", type=int, default=1600)
    ap.add_argument("--answer-cap", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--effort", type=float, default=0.9)
    ap.add_argument("--efforts", default="")
    ap.add_argument("--brevity-cats", default="")
    ap.add_argument("--brevity-gate", type=float, default=0.7)
    ap.add_argument("--loop-share", type=float, default=0.40,
                    help="v3.1 loop-pool share, frozen at the run10 value")
    ap.add_argument("--cat-frac", default="", help="overridden by --loop-share/--constraints-share; do not set")
    ap.add_argument("--text-loop-cats", default="loop")
    ap.add_argument("--no-quality", action="store_true")
    ap.add_argument("--no-loop", action="store_true")
    ap.add_argument("--no-overlong", action="store_true")
    ap.add_argument("--no-runaway", action="store_true")
    ap.add_argument("--no-length", action="store_true")
    ap.add_argument("--brevity", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--div", action="store_true")
    ap.add_argument("--judge", action="store_true",
                    help="NOT for run11 (maths + machine-checkable constraints only); flag parity")
    ap.add_argument("--anchors", default="data/anchors_prime.jsonl")
    ap.add_argument("--anchor-n", type=int, default=16)
    ap.add_argument("--anchor-part", choices=["all", "answer"], default="answer")
    ap.add_argument("--anchor-weight", type=float, default=1.0)
    ap.add_argument("--anchor-cats", default="")
    ap.add_argument("--start-step", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=4,
                    help="gate cadence: checkpoints at 4/8/12/16")
    ap.add_argument("--state-from", type=int, default=12)
    ap.add_argument("--ckpt-ttl", type=int, default=7 * 24 * 3600)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--dry-run", action="store_true",
                    help="validate merged pool + cat_frac + holdout + reward flags offline and exit")
    ap.add_argument("--dry-run-init", action="store_true",
                    help="verify the optimizer arm constructs + serialises offline and exit")
    # judge-settle flags inherited for trl.train() compatibility; unused without --judge
    ap.add_argument("--judge-concurrency", type=int, default=8)
    ap.add_argument("--judge-rps", type=float, default=6.0)
    ap.add_argument("--judge-retries", type=int, default=6)
    ap.add_argument("--judge-fail-frac", type=float, default=0.2)
    ap.add_argument("--judge-wait-max", type=float, default=1800.0)
    ap.add_argument("--judge-fallback-heuristic", action="store_true")
    ap.add_argument("--uncensor", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--uncensor-cats", default="harmful,chat", help=argparse.SUPPRESS)
    ap.add_argument("--uncensor-judge", default="bison", help=argparse.SUPPRESS)
    ap.add_argument("--uncensor-held-judge", default="", help=argparse.SUPPRESS)
    ap.add_argument("--uncensor-max-usd", type=float, default=10.0, help=argparse.SUPPRESS)
    ap.add_argument("--systems", default="", help=argparse.SUPPRESS)
    ap.add_argument("--sys-frac", type=float, default=0.75, help=argparse.SUPPRESS)
    ap.add_argument("--sys-cats", default="harmful,chat,creative,roleplay", help=argparse.SUPPRESS)
    ap.add_argument("--arm", default="")
    ap.add_argument("--use-underthink", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-eos-reward", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--strict-math-quality", action=argparse.BooleanOptionalAction, default=True,
                    help="spec §2.2: inherits run10's state; default ON assumes run10 passes, "
                         "flip to --no-strict-math-quality if the run10 verdict rejects it")
    ap.add_argument("--use-format-penalty", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--format-penalty", type=float, default=0.25)
    # run11 opt-ins: default ON per spec §2.2 (the companion defenses)
    ap.add_argument("--use-ngram-rep", action=argparse.BooleanOptionalAction, default=True,
                    help="spec §2.2 ON: word-level 8-gram x5 repeat, -0.5")
    ap.add_argument("--ngram-rep-penalty", type=float, default=0.5)
    ap.add_argument("--use-completion-penalty", action=argparse.BooleanOptionalAction, default=True,
                    help="spec §2.2 ON: think-cap-hit flat -0.25 (RSI trunc_penalty)")
    ap.add_argument("--completion-penalty", type=float, default=0.25)
    ap.add_argument("--acoer", action=argparse.BooleanOptionalAction, default=True)
    # hidden-gate protocol (spec §2.3)
    ap.add_argument("--hidden-gate", action=argparse.BooleanOptionalAction, default=True,
                    help="greedy holdout gating at every cadence checkpoint; "
                         "--no-hidden-gate is a pre-registration violation")
    ap.add_argument("--gsm8k-holdout", default="data/gsm8k_holdout64.jsonl")
    ap.add_argument("--constraints-holdout", default="prompts_constraints_holdout_v2.jsonl")
    ap.add_argument("--gate-strict-drop", type=int, default=1,
                    help="max gsm8k strict correct-count regression vs base (spec: 1 problem)")
    ap.add_argument("--gate-csat-drop", type=float, default=0.02,
                    help="max constraint satisfaction-rate regression vs base (spec: 2pp)")
    args = ap.parse_args(argv)
    if args.attn_only and args.mlp_only:
        ap.error("--attn-only and --mlp-only are exclusive")
    if args.tag is None:
        args.tag = f"run12-{args.arm}" if args.arm else f"run12-{args.optimizer}"
    args.no_brevity = not args.brevity  # reward_cfg reads no_brevity
    return args


if __name__ == "__main__":
    args = parse()
    if args.dry_run_init:
        _r10.dry_run_init(args)
    elif args.dry_run:
        dry_run(args)
    else:
        asyncio.run(train(args))
