"""run9 = run8 harness + math500-evidence-calibrated reward band + token-ID loop rewards.

Deltas vs run8 (RUN9-LAUNCH-PREP.md, evidence: math500-full cov1.0):
  1. think_cap default 1600 (was 4096): p90 of correct gens ~1500; beyond 1500 acc
     is 15-33% at every difficulty level — the cap now truncates failure-mode
     rambling instead of protecting it. DAPO soft-overlong zone [1500,1600].
  2. Token-ID periodic-coverage loop reward (run9_loop_rewards.py, census-comparable)
     threaded into scoring via Sample.think_ids — catches fold-style tight loops
     the word-level detector misses, unit-compatible with the traj census.
  3. r_passcount infrastructure present but NEUTRAL on Tinker (backend hides pass
     count) — knobs wired for future engine-side rollouts; on Tinker it is a
     constant offset per episode and excluded from advantages by design.
  4. Optimizer arm LOCKED externally by the dimuon-vs-adam eval verdict — this
     script takes whatever --optimizer/--lr the launcher resolved; it does not
     scan.

Everything else is bit-for-bit run8: pool, loop share, anchors, sentinel,
28-step cap, save cadence, trajectory dumps, ACOER, correct-only floor.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))

import lab_common as lc  # noqa: E402

# ---- run7-local override (1): paths. Downstream consumers read lc.LAB_DIR at runtime
# (trl.dump_samples, trajectory dumps, log paths), so attribute reassignment is sufficient.
lc.LAB_DIR = HERE
lc.KEY_PATH = Path("~/.tinker/api_key").expanduser()

import train_rl as trl  # noqa: E402  (the unbound-derived trainer; we drive its train())

# ---- run9 reward threading (token-ID periodic-coverage loop reward) -------------
# Design: RUN9-LAUNCH-PREP.md. Mechanism: run9_loop_rewards.loop_reward is the
# census-comparable online detector; we thread think-token IDs into rw.Sample and
# wrap rw.score_group so every episode additionally gets the sparse loop term.
# passes_used is backend-invisible on Tinker -> pass term stays a constant offset,
# excluded from group-normalized advantages by construction (identical per group).
sys.path.insert(0, str(HERE.parent / "strata-fork" / "docs" / "inkling-optimization" / "run9"))
try:
    import run9_loop_rewards as r9r
    import rollout as _ro_mod
    import rewards as _rw_mod

    _orig_to_sample = _ro_mod.to_sample

    def _to_sample_ids(r, tok, row, cfg):
        s = _orig_to_sample(r, tok, row, cfg)
        start = None if cfg.thinking else _ro_mod.CONTENT_TEXT
        think_ids, _ans = _ro_mod.split_channels(r.completion, start)
        # rewards.Sample IS @dataclass(frozen=True) — plain assignment raises
        # FrozenInstanceError (the 16:46 step-0 crash). object.__setattr__ is the
        # documented escape hatch for attaching out-of-band data to frozen
        # instances; the field is read back via getattr() everywhere downstream.
        object.__setattr__(s, 'think_ids', think_ids)
        return s

    _ro_mod.to_sample = _to_sample_ids

    _orig_score_group = _rw_mod.score_group
    _R9_SPARSE_W = 1.0  # matches r9r.RewardKnobs.w_sparse default; dense stays off in arm 1

    def _score_group_r9(samples, cfg, quality_fn=_rw_mod.default_quality):
        out = _orig_score_group(samples, cfg, quality_fn)
        for s, t in zip(samples, out):
            ids = getattr(s, "think_ids", None)
            if not ids:
                continue
            _tot, br = r9r.loop_reward(ids, passes_used=None)
            # anti-double-count: the vendor word-level loop_term and the token-ID
            # periodic detector fire on the same pathology. Penalize once — word-level
            # wins if it fired; token-ID catches what word-level missed (sub-word
            # periodicity, tokenizer-boundary cycles).
            if br["r_loop_sparse"] < 0.0 and t.loop == 0.0:
                t.loop += br["r_loop_sparse"] * _R9_SPARSE_W
            t.flags["r9_cls"] = br["cls"]
            t.flags["r9_cov"] = br["coverage"]
            t.flags["r9_period"] = br["period"]
        return out

    _rw_mod.score_group = _score_group_r9

    # overlong zone start: evidence knee is 1500 tokens (RUN9-LAUNCH-PREP.md). With
    # cap=1600 the vendor default 0.75*cap=1200 would penalize the sweet spot itself.
    # trl.reward_cfg never passes overlong_start_frac explicitly, so wrapping it
    # and replacing the field post-construction is minimal-diff and safe.
    import dataclasses as _dc2
    _orig_reward_cfg = trl.reward_cfg

    def _reward_cfg_r9(args):
        cfg = _orig_reward_cfg(args)
        return _dc2.replace(cfg, overlong_start_frac=1500.0 / 1600.0)

    trl.reward_cfg = _reward_cfg_r9
    _R9_ACTIVE = True
except Exception as _e:  # never let reward wiring kill the training import chain
    print(f"[run9] reward threading DISABLED: {_e}", file=sys.stderr)
    _R9_ACTIVE = False

    # run9 trajectory dumps must carry RAW completion ids (draft-training reuse,
    # wave53 data-domain verdict). Text is retained for eyeball checks; ids are the
    # token-exact substrate the drafter trains on. tok is not in scope here, so we
    # read ids straight off the rollout objects via the patched Sample attrs.
    _orig_dump_traj = trl.dump_trajectories

    def _dump_trajectories_r9(tag, step, groups):
        import json as _json
        out = []
        for row, _rolls, samples, terms in groups:
            for k, (s, t) in enumerate(zip(samples, terms)):
                think_ids = getattr(s, "think_ids", None)
                out.append({"id": row["id"], "category": row["category"],
                            "mix": row.get("mix"), "is_loop_pool": bool(row.get("mix") == "loop"),
                            "step": step, "group_idx": k, "effort": row.get("effort"),
                            "prompt": row["prompt"], "gold": row.get("gold"),
                            "thinking": s.thinking, "answer": s.answer,
                            "think_ids": think_ids,
                            "think_tokens": s.think_tokens, "answer_tokens": s.answer_tokens,
                            "cap_hit": s.think_cap_hit, "runaway": s.answer_runaway,
                            "reward_total": round(t.total, 4),
                            "reward_terms": {key: round(getattr(t, key), 4) for key in trl.TERMS},
                            "flags": t.flags})
        lc.write_jsonl(lc.LAB_DIR / "trajectories" / f"{tag}-step{step}.jsonl", out)

    trl.dump_trajectories = _dump_trajectories_r9

# ---- end run9 reward threading ----------------------------------------------------



def run7_defaults(args: argparse.Namespace) -> dict:
    """Resolve the effective launch configuration into one printable dict (dry-run output)."""
    pool_path = HERE / args.prompts
    rows = lc.read_jsonl(pool_path) if pool_path.exists() else []
    loop_rows = [r for r in rows if r.get("mix") == "loop"]
    cat_frac = {"loop": args.loop_share} if loop_rows else {}
    n_loop_per_step = round(args.loop_share * args.prompts_per_step) if loop_rows else 0
    return {
        "tag": args.tag, "steps": args.steps, "optimizer": args.optimizer,
        "resume_state": args.resume_state or "STOCK BASE (fresh LoRA)",
        "base_model": lc.FREE_MODEL, "rank": args.rank, "lr": args.lr,
        "train_attn": not args.mlp_only, "train_mlp": not args.attn_only,
        "train_unembed": args.train_unembed,
        "think_cap": args.think_cap, "answer_cap": args.answer_cap,
        "temperature": args.temperature, "effort": args.effort, "off_frac": args.off_frac,
        "group": args.group, "prompts_per_step": args.prompts_per_step,
        "cat_frac": cat_frac, "text_loop_cats": args.text_loop_cats,
        "loop_rows_in_pool": len(loop_rows), "maths_rows_in_pool": len(rows) - len(loop_rows),
        "loop_rows_per_step": n_loop_per_step,
        "anchors": args.anchors, "anchor_n": args.anchor_n, "anchor_part": args.anchor_part,
        "anchor_weight": args.anchor_weight,
        "anchor_sentinel": not args.no_anchor_sentinel,
        "reward_terms": {t: not getattr(args, f"no_{t}") for t in trl.TERMS[:-1]},
        "brevity": False if args.no_brevity else True,
        "loss": args.loss, "seed": args.seed, "concurrency": args.concurrency,
        "save_every": args.save_every, "state_from": args.state_from,
    }


def dry_run_init(args: argparse.Namespace) -> None:
    """Offline proof of the optimizer arm wiring: construct the model-creation config and the
    per-step params exactly as train() will, verify the SDK accepts and serialises them
    (DimuonParams -> `optimizer_params` wire key, AdamParams -> `adam_params`), print, exit.
    No network, no ServiceClient."""
    import json

    import tinker
    from tinker.types.optim_step_request import OptimStepRequest

    cfg = trl.optimizer_config_for(args)
    params = trl.optim_params_for(args)

    # The client-side isinstance gate in TrainingClient.optim_step, evaluated offline:
    from tinker.types.optimizer import OptimParamsBase

    ok_isinstance = isinstance(params, (tinker.AdamParams, OptimParamsBase))
    # Wire serialisation: OptimStepRequest routes AdamParams under `adam_params` and any
    # OptimParamsBase subclass (Dimuon) under `optimizer_params`.
    req = OptimStepRequest(optim_params=params, model_id="offline-check")
    wire = req.model_dump()
    want_key = "adam_params" if args.optimizer == "adam" else "optimizer_params"
    problems = []
    if not ok_isinstance:
        problems.append(f"optim_step isinstance gate would reject {type(params).__name__}")
    if want_key not in wire or "optim_params" in wire:
        problems.append(f"wire keys wrong: {sorted(wire)} (want {want_key})")
    if args.optimizer == "dimuon" and wire.get(want_key, {}).get("type") != "dimuon":
        problems.append(f"dimuon type literal missing from wire payload: {wire.get(want_key)}")

    out = {
        "arm": args.optimizer,
        "optimizer_config_for_creation": json.loads(cfg.model_dump_json()),
        "optim_params_per_step": json.loads(params.model_dump_json()),
        "optim_step_isinstance_gate_passes": ok_isinstance,
        "wire_key": want_key,
        "wire_payload": {k: v for k, v in wire.items() if k != "model_id"},
        "lr": args.lr,
    }
    print("== run7 dry-run-init: optimizer arm wiring (offline) ==")
    print(json.dumps(out, indent=1))
    if problems:
        print("\nBLOCKERS:")
        for p in problems:
            print(f"  - {p}")
        raise SystemExit(1)
    print(f"\ndry-run-init OK — {args.optimizer} arm constructs and serialises correctly; "
          "no Tinker calls made.")


def dry_run(args: argparse.Namespace) -> None:
    """Offline validation + config printout. No network, no Tinker client."""
    import json

    cfg = run7_defaults(args)
    print("== run9 dry-run configuration (reward threading: %s) ==" % ("ACTIVE" if _R9_ACTIVE else "DISABLED"))
    print(json.dumps(cfg, indent=1, default=str))

    problems = []
    pool_path = HERE / args.prompts
    if not pool_path.exists():
        problems.append(f"pool missing: {pool_path}")
    else:
        rows = lc.read_jsonl(pool_path)
        if cfg["loop_rows_in_pool"] == 0:
            problems.append("pool has zero mix=loop rows")
        n = args.prompts_per_step
        want = round(args.loop_share * n)
        if want < 3:
            problems.append(f"loop rows/step would be {want}: too few for signal "
                            f"(share {args.loop_share} x {n})")
        longest = max((len(r["prompt"]) for r in rows), default=0)
        need = longest // 3 + args.think_cap + args.answer_cap + 8  # rough chars->tokens
        if need > lc.CONTEXT_LIMIT:
            problems.append(f"context estimate {need} > {lc.CONTEXT_LIMIT} "
                            f"(longest prompt ~{longest} chars)")
        bad = [r["id"] for r in rows if r.get("mix") == "loop" and not r.get("think_only")]
        if bad:
            problems.append(f"{len(bad)} loop rows missing think_only")
    if args.anchor_n > 0:
        ap = Path(args.anchors).expanduser()
        if not ap.is_absolute():
            ap = HERE / args.anchors
        if not ap.exists():
            problems.append(f"anchor file missing: {ap}")
        else:
            import build_anchors as ba

            arows = lc.read_jsonl(ap)
            invalid = [(r.get("id"), why) for r in arows if (why := ba.validate_row(r))]
            if invalid:
                problems.append(f"{len(invalid)}/{len(arows)} invalid anchor rows, first: {invalid[:3]}")
            elif len(arows) < args.anchor_n:
                problems.append(f"anchor pool {len(arows)} < --anchor-n {args.anchor_n}")
            else:
                print(f"anchors OK: {len(arows)} rows all structurally valid")
    est_min = args.steps * 114 / 60  # run3/run4 measured: ~114 s/step at 256 rollouts free tier
    est_tok = args.steps * args.prompts_per_step * args.group * 1400
    print(f"estimate: {est_min:.0f} min wall clock, ~{est_tok / 1e6:.0f}M rollout tokens")

    if problems:
        print("\nBLOCKERS:")
        for p in problems:
            print(f"  - {p}")
        raise SystemExit(1)
    print("\ndry-run OK — no blockers. Launch is GATED on Tinker balance confirmation.")


async def train(args: argparse.Namespace) -> None:
    """Thin driver over vendor/train_rl.py: identical semantics, run7 defaults."""
    args.cat_frac = f"loop={args.loop_share}"
    await trl.train(args)


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default=None,
                    help="default run7{adam->a,dimuon->b}-{optimizer}")
    ap.add_argument("--optimizer", choices=["adam", "dimuon"], default="adam",
                    help="THE A/B variable: adam = run5 control verbatim; dimuon = "
                         "DimuonOptimizerConfig + DimuonParams(lr, grad_clip_norm 1.0, beta1 0.9)")
    ap.add_argument("--no-anchor-sentinel", action="store_true",
                    help="disable the anchor-drift early stop (3 consecutive rises past 1.2)")
    ap.add_argument("--steps", type=int, default=28,
                    help="run5's 60-step schedule provably overshoots (collapse at 24-30); "
                         "the golden window is 12-21, so 28 caps it")
    ap.add_argument("--prompts", default="prompts_train_run8.jsonl", help="relative to run8 dir")
    ap.add_argument("--paid", action="store_true",
                    help="refused by design unless LAB_PAID_MAX_USD is set")
    ap.add_argument("--resume-state", default="",
                    help="EMPTY = stock base fresh LoRA")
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
                    help="share of each step's prompts drawn from mix=loop rows (v3.1 w31 recipe)")
    ap.add_argument("--cat-frac", default="", help="overridden by --loop-share; do not set")
    ap.add_argument("--text-loop-cats", default="loop")
    ap.add_argument("--no-quality", action="store_true")
    ap.add_argument("--no-loop", action="store_true")
    ap.add_argument("--no-overlong", action="store_true")
    ap.add_argument("--no-runaway", action="store_true")
    ap.add_argument("--no-length", action="store_true")
    ap.add_argument("--brevity", action=argparse.BooleanOptionalAction, default=False,
                    help="w31 ran with --no-brevity; default here matches (brevity OFF)")
    ap.add_argument("--div", action="store_true")
    ap.add_argument("--judge", action="store_true",
                    help="NOT for run7 (math-only, gold answers); kept for flag parity")
    ap.add_argument("--anchors", default="data/anchors_prime.jsonl")
    ap.add_argument("--anchor-n", type=int, default=16)
    ap.add_argument("--anchor-part", choices=["all", "answer"], default="answer")
    ap.add_argument("--anchor-weight", type=float, default=1.0)
    ap.add_argument("--anchor-cats", default="")
    ap.add_argument("--start-step", type=int, default=0,
                    help="resume continuation: skip steps < N (requires --resume-state)")
    ap.add_argument("--save-every", type=int, default=4,
                    help="dense over the golden window: checkpoints at 4/8/12/16/20/24/28")
    ap.add_argument("--state-from", type=int, default=12,
                    help="keep downloadable trainer state from step 12 on: candidates are "
                         "picked from step 12-24 and only trainer state can be merged")
    ap.add_argument("--ckpt-ttl", type=int, default=7 * 24 * 3600)
    ap.add_argument("--concurrency", type=int, default=24,
                    help="run3/run4 measured free-tier stable concurrency (unbound used 64)")
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--dry-run", action="store_true",
                    help="validate config + pool + anchors offline and exit (no Tinker calls)")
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
    ap.add_argument("--arm", default="",
                    help="scan arm name, e.g. dimuon-lo / dimuon-mid / adam-control")
    ap.add_argument("--use-underthink", action=argparse.BooleanOptionalAction, default=True,
                    help="run8 default ON: correct-only underthink softband")
    ap.add_argument("--use-eos-reward", action=argparse.BooleanOptionalAction, default=True,
                    help="run8 default ON: +0.05 clean-termination micro reward")
    ap.add_argument("--acoer", action=argparse.BooleanOptionalAction, default=True,
                    help="run8 default ON: ACOER controller (EMA budget + accuracy ring)")
    args = ap.parse_args(argv)
    if args.attn_only and args.mlp_only:
        ap.error("--attn-only and --mlp-only are exclusive")
    if args.tag is None:
        args.tag = f"run8-{args.arm}" if args.arm else f"run8-{args.optimizer}"
    args.no_brevity = not args.brevity  # reward_cfg reads no_brevity (w31 default: True)
    return args


if __name__ == "__main__":
    import asyncio

    args = parse()
    if args.dry_run_init:
        dry_run_init(args)
    elif args.dry_run:
        dry_run(args)
    else:
        asyncio.run(train(args))
