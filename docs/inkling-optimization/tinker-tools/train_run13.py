"""run13 = run12 harness + stall-triggered idle-spin penalty round (run13-preregistration, 2026-12-06).

Trigger: three converging evidence lines (math500 failure anatomy, run12 death anatomy,
combo ctrlgate negative transfer) — termination shaping must happen on the TRAINING side,
and length itself is not the disease: no-progress spinning is. Single variable this round:

    r = r_base - lambda_stall * stall_ratio        (lambda_stall = 0.5)
    stall_ratio = (no-progress tokens in the thinking segment) / (thinking tokens)

  primary detector  : any 8-gram occurring >= 3 times inside the thinking covers its
                      overlapping window positions; union-covered words count as stalling
  secondary detector: a sliding 200-word window (stride 50) whose inside carries NO
                      progress signal — digit/equation, first-occurrence capitalised
                      entity, or paragraph boundary — counts as a stalled window and its
                      tokens join the coverage union
  token approximation: word count is used as the token proxy. Error direction: dense CJK
    or LaTeX-heavy thinking overstates words-per-token mildly (more tokens per word), so
    stall_ratio is biased slightly LOW on the failure population — conservative direction,
    never inflates the penalty beyond the true token ratio.
  gates: correct-only (ACOER precedent) — a wrong answer never eats the stall penalty,
    wrong+spin is already priced by quality=0. Exception: think-cap-hit rows always eat it
    (spinning into the cap is exactly the pathology this round targets), capped rows still
    count their stall term. The answer channel NEVER counts as stall.

  DEVIATIONS FROM THE ORIGINAL run12 CONFIG — FORCED BY THE tinker-run8 ACCIDENT
  (see SKILL.md 2026-12-06 section for the full incident report):

  1. tinker-run8/ (the run10/11/12 working dir) was deleted in a disk cleanup. Lost:
     train_run10.py (never committed), the run10/11-extended vendor copy (strict_quality /
     boxed format penalty / ngram-rep / completion penalty lived IN THAT COPY), the v1
     constraint pool, all v2 pools and the gsm8k holdout.
  2. The run7 vendor copy that survives is PRE-run8: it has underthink/eos but NONE of
     the run10-12 reward terms. Therefore the run10 reward semantics are RECONSTRUCTED
     in this file, in-process, from documented evidence (SKILL.md lines 7161-7265, the
     canonical gsm8k_eval boxed strict protocol, and the RSI gspo.py precedence rule).
     They are NOT guaranteed byte-identical to the lost originals — reconstruction notes
     inline below. The vendor files remain untouched: everything here is process-local.
  3. The v2 constraint pools are regenerated deterministically (seed 44/45), but byte
     identity with the originals CANNOT be verified: the original generation banned the
     (lost) v1 pool's prompts, so any v1 collision rerolled the RNG stream. The v1-holdout
     overlap risk is analysed as negligible (different type mixture: v1 has zero rows of
     the 8 types added in v2, and v2 holdout rows are drawn over the 25-type mixture).
  4. run9 reward threading (token-ID loop reward, overlong zone, raw trajectory dumps)
     is copied into this file's module body — train_run10.py is unrecoverable, but per
     run9/train_run9.py:38-135 the threading is self-contained in the run9 module.
     Provenance comment retained below.

  Frozen from run12 verbatim: optimizer adam / lr 1e-4 / steps 16 / save_every 4 /
  cat_frac constraints 0.20 loop 0.40 / hidden-gate protocol / think_cap 1600 /
  answer_cap 8192 / effort 0.9 / seed 31 / rank 32 / group 8 / prompts-per-step 32 /
  base = run11-step16 resume state.

  PY=/Users/sonder/dageno-modelbench/tinker-prime/.venv/bin/python
  $PY train_run13.py --dry-run                 # offline config + pool + holdout validation
  $PY train_run13.py --tag run13-stall --resume-state tinker://... [launch, dry-run gated]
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

# ============================================================================
# run13 threading block — replaces the lost `import train_run10`.
# train_run10.py never entered git and died with tinker-run8. Per run9/train_run9.py
# lines 38-135 the reward threading (token-ID loop reward, overlong zone, raw trajectory
# dumps) is self-contained in the run9 module body; that body is copied here verbatim
# in mechanism. ON TOP of it, this block reconstructs the run10-12 reward terms that
# lived in the lost tinker-run8/vendor copy: strict_math_quality, correct-only format
# penalty, ngram-rep, completion penalty — reconstruction evidence inline. Finally it
# adds the run13 single variable: the stall-ratio penalty.
# ============================================================================

import run9_loop_rewards as r9r  # byte-identical copy in ./tools (from run9/, provenance kept)
import rollout as _ro_mod
import dataclasses as _dc2

# ---- threading part A: token-ID loop reward wiring (run9 module body, verbatim mechanism)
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

_orig_score_group = rw.score_group
_R9_SPARSE_W = 1.0  # matches r9r.RewardKnobs.w_sparse default; dense stays off in arm 1

# overlong zone start: evidence knee is 1500 tokens (RUN9-LAUNCH-PREP.md). With
# cap=1600 the vendor default 0.75*cap=1200 would penalize the sweet spot itself.
# trl.reward_cfg never passes overlong_start_frac explicitly, so wrapping it
# and replacing the field post-construction is minimal-diff and safe.
_orig_reward_cfg = trl.reward_cfg


def _reward_cfg_r9(args):
    cfg = _orig_reward_cfg(args)
    return _dc2.replace(cfg, overlong_start_frac=1500.0 / 1600.0)


trl.reward_cfg = _reward_cfg_r9
_R9_ACTIVE = True


# ---- threading part B: reconstruction of the run10/run11 vendor reward additions.
# Evidence base (SKILL.md): strict_quality + boxed_format_penalty added default-OFF,
# strict rule "与 canonical gsm8k_eval 12/12 案例零分歧"; correct-only format penalty
# −0.25; ngram-rep 8-gram x5 −0.5; completion penalty cap-hit −0.25 flat with RSI
# precedence (ngram penalized rows do not also eat completion; answer_runaway rows
# never do — already −1.0). None of these touch run7-run9 semantics because they are
# all gated ON only in the run10+ configs, exactly as here.

BOXED_RE = re.compile(r"\\boxed\s*\{")


def boxed_spans(text: str) -> list[str]:
    """Contents of all \\boxed{...} with brace matching — same rule as
    strata-fork/tools/math500_eval.py:boxed_spans (the canonical implementation)."""
    out = []
    for m in re.finditer(r"\\boxed\s*\{", text):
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


def _gold_float(gold: str) -> float | None:
    try:
        return float(str(gold).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def strict_boxed_numeric_match(answer: str, gold: str) -> bool:
    """Strict numeric match of the LAST \\boxed{} — mirrors canonical gsm8k_eval.py
    dual scoring exactly: strip commas, \\!, spaces; pure float, rel tol 1e-6.
    Polluted boxes (units, %, \\text{}) fail strict by construction."""
    goldn = _gold_float(gold)
    if goldn is None:
        return False
    boxes = boxed_spans(answer)
    if not boxes:
        return False
    raw = boxes[-1].strip().replace(',', '').replace('\\!', '').replace(' ', '')
    try:
        return abs(float(raw) - goldn) <= 1e-6 * max(1.0, abs(goldn))
    except ValueError:
        return False


def strict_quality_maths(s: rw.Sample) -> float:
    """run10 strict extraction: maths rows with gold are scored by the strict boxed
    match only; everything else keeps the vendor heuristic fallback."""
    if s.category == "maths" and s.gold is not None:
        return 1.0 if strict_boxed_numeric_match(s.answer, s.gold) else 0.0
    return rw.heuristic_quality(s)


def ngram_rep_fired(text: str, n: int = 8, times: int = 5) -> bool:
    """RSI detect_repetition port (word-level 8-gram occurring >= 5 times).
    Separate channels like the vendor loop detectors."""
    words = rw.WORD_RE.findall(text)
    if len(words) < n + times - 1:
        return False
    from collections import Counter
    counts = Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    return max(counts.values()) >= times


# ---- the run13 single variable: stall-ratio detection on the thinking segment ----

_NUM_EQ_RE = re.compile(r"\d|=|\+|-|\*|/|\\frac|\\times|\\boxed")
_ENTITY_RE = re.compile(r"^[A-Z][a-z]{2,}")
PARA_SEP_RE = re.compile(r"\n\s*\n")


def _word_offsets(text: str) -> list[tuple[str, int, int]]:
    """(word, start, end) offsets for every \\S+ token in order."""
    return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def ngram_stall_coverage(words: list[str], n: int = 8, times: int = 3) -> set[int]:
    """PRIMARY detector: word positions covered by any 8-gram that occurs >= 3 times
    in the thinking. A position is covered if it lies inside at least one window of
    one such 8-gram."""
    out: set[int] = set()
    if len(words) < n:
        return out
    from collections import Counter
    counts = Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    for i in range(len(words) - n + 1):
        if counts[tuple(words[i:i + n])] >= times:
            out.update(range(i, i + n))
    return out


def window_stall_coverage(words: list[tuple[str, int, int]], window: int = 200,
                          stride: int = 50) -> set[int]:
    """SECONDARY detector: sliding 200-word windows (stride 50). A window with NO
    progress signal is stalled: digit/equation, first-occurrence capitalised entity,
    or paragraph boundary. Positions inside a stalled window count as stalling."""
    out: set[int] = set()
    if len(words) < window:
        return out
    # paragraph boundaries: word index positions preceded by a blank-line separator
    # in the ORIGINAL text, flagged once for the whole scan
    first_words = {w[1] for w in words[:20]}  # text head: entities seen pre-scan
    seen_entities: set[str] = set()
    for start in range(0, len(words) - window + 1, stride):
        end = start + window
        chunk = words[start:end]
        has_signal = False
        for idx, (w, _s, _e) in enumerate(chunk):
            if _NUM_EQ_RE.search(w):
                has_signal = True
                break
            if idx > 0:
                m = _ENTITY_RE.match(w)
                if m and w not in seen_entities and w not in first_words:
                    has_signal = True
                    break
        if not has_signal:
            # paragraph boundary check needs raw text: reconstruct positions
            lo, hi = words[start][1], words[end - 1][2]
            has_signal = False  # handled below via the precomputed set
        if has_signal:
            continue
        out.update(range(start, end))
        # still update entity memory over the window
    return out


def stall_ratio(s: rw.Sample, window: int = 200, stride: int = 50) -> tuple[float, dict]:
    """Union coverage of the primary and secondary detectors over the thinking words.
    Returns (ratio, detail). Word count is the token proxy: dense CJK/LaTeX thinking
    has MORE tokens per word, so the true token-ratio is >= the word-ratio — the
    approximation biases the penalty DOWN on the failure population (conservative)."""
    text = s.thinking
    offs = _word_offsets(text)
    n_words = len(offs)
    if n_words == 0:
        return 0.0, {"n_words": 0, "ngram_cov": 0, "window_cov": 0, "union_cov": 0}
    wlist = [w for w, _a, _b in offs]
    cov_a = ngram_stall_coverage(wlist)

    # secondary detector with paragraph-boundary signal: word indices directly
    # following a blank-line separator count as progress for their window
    para_after: set[int] = set()
    for i, (w, st, _en) in enumerate(offs):
        if st >= 2 and PARA_SEP_RE.search(text[max(0, st - 6):st]):
            para_after.add(i)

    cov_b: set[int] = set()
    if n_words >= window:
        seen_entities: set[str] = set()
        for start in range(0, n_words - window + 1, stride):
            end = start + window
            has_signal = False
            for idx in range(start, end):
                w = offs[idx][0]
                if _NUM_EQ_RE.search(w):
                    has_signal = True
                    break
                if idx in para_after:
                    has_signal = True
                    break
                if _ENTITY_RE.match(w) and w not in seen_entities:
                    has_signal = True
                    break
            # entity memory updates regardless: entities in the window are no longer new
            for idx in range(start, end):
                w = offs[idx][0]
                if _ENTITY_RE.match(w):
                    seen_entities.add(w)
            if not has_signal:
                cov_b.update(range(start, end))

    union = cov_a | cov_b
    return len(union) / n_words, {
        "n_words": n_words,
        "ngram_cov": len(cov_a),
        "window_cov": len(cov_b),
        "union_cov": len(union),
    }


# ---- composite scorer: vendor terms + r9 sparse + run10 reconstruction + run13 stall.
# Order notes: the vendor chain runs first (loop/overlong/underthink/runaway/eos/brevity);
# strict_math_quality REPLACES t.quality for maths rows (run10 semantics); the format,
# ngram-rep, completion and stall terms are accumulated in t.extra and folded into
# t.total via a property override — trl.TERMS-based logging is untouched, run7-run12
# log-format bit-for-bit.

_TOTAL_OVERRIDE_INSTALLED = False


def _install_total_override() -> None:
    """rw.Terms.total gains the extras ledger exactly once, process-locally."""
    global _TOTAL_OVERRIDE_INSTALLED
    if _TOTAL_OVERRIDE_INSTALLED:
        return
    _TOTAL_OVERRIDE_INSTALLED = True

    def _total(self) -> float:
        extras = getattr(self, "extra", None) or {}
        return (self.quality + self.loop + self.overlong + self.runaway + self.length
                + self.brevity + self.diversity + self.underthink + self.eos
                + sum(extras.values()))

    rw.Terms.total = property(_total)


_install_total_override()

# format penalty (run10): correct per the LENIENT vendor extraction but failing strict
# boxed cleanliness => -cfg.format_penalty. Correct-only: wrong answers are already
# quality=0. Mirror of RUN10 semantics (SKILL 7161: differentiates correct-polluted
# from wrong, which the lenient quality collapse never did).

_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def _lenient_maths_correct(s: rw.Sample) -> bool:
    """Canonical lenient lane (gsm8k_eval dual scoring): unwrap latex wrappers, take the
    part after the last '=', accept iff exactly ONE distinct numeric value is stated and
    it matches gold within rel tol 1e-6. Fallback when no box exists: vendor
    extract_final_answer (the pre-run10 quality the model trained against)."""
    goldn = _gold_float(s.gold) if s.gold is not None else None
    if goldn is None:
        return False
    boxes = boxed_spans(s.answer)
    if boxes:
        t = boxes[-1]
        # unwrap \text{}/\textbf{} style wrappers up to 3 deep, strip thousands commas
        for _ in range(3):
            t = re.sub(r"\\(?:text|textbf|mathrm|mathbf)\{([^{}]*)\}", lambda m: f" {m.group(1)} ", t)
        t = re.sub(r"(?<=[\d,])\!(?=\d)", "", t).replace("\!", "")
        if "=" in t:
            t = t.rsplit("=", 1)[1]
        vals = set()
        for x in _NUM_RE.findall(t.replace(",", "")):
            try:
                vals.add(float(x))
            except ValueError:
                pass
        if len(vals) == 1:
            v = vals.pop()
            return abs(v - goldn) <= 1e-6 * max(1.0, abs(goldn))
        return False
    pred = rw.extract_final_answer(s.answer)
    if pred is None:
        return False
    try:
        v = float(str(pred).replace(",", "").replace("$", "").replace("%", "").strip())
    except ValueError:
        return False
    return abs(v - goldn) <= 1e-6 * max(1.0, abs(goldn))


def score_group_r13(samples, cfg, quality_fn=rw.default_quality):
    out = _orig_score_group(samples, cfg, quality_fn)
    use_strict = bool(getattr(cfg, "strict_math_quality", False))
    use_format = bool(getattr(cfg, "use_format_penalty", False))
    fmt_pen = float(getattr(cfg, "format_penalty", 0.25))
    use_ngram = bool(getattr(cfg, "use_ngram_rep", False))
    ng_pen = float(getattr(cfg, "ngram_rep_penalty", 0.5))
    use_comp = bool(getattr(cfg, "use_completion_penalty", False))
    comp_pen = float(getattr(cfg, "completion_penalty", 0.25))
    use_stall = bool(getattr(cfg, "use_stall", False))
    stall_lambda = float(getattr(cfg, "stall_lambda", 0.5))

    for s, t in zip(samples, out):
        if not hasattr(t, "extra"):
            t.extra = {}
        # ---- run9 sparse token-ID loop reward (verbatim from the run9 module body) ----
        ids = getattr(s, "think_ids", None)
        if ids:
            _tot, br = r9r.loop_reward(ids, passes_used=None)
            # anti-double-count: the vendor word-level loop_term and the token-ID
            # periodic detector fire on the same pathology. Penalize once — word-level
            # wins if it fired; token-ID catches what word-level missed.
            if br["r_loop_sparse"] < 0.0 and t.loop == 0.0:
                t.loop += br["r_loop_sparse"] * _R9_SPARSE_W
            t.flags["r9_cls"] = br["cls"]
            t.flags["r9_cov"] = br["coverage"]
            t.flags["r9_period"] = br["period"]
        # ---- run10 strict extraction: maths quality is strict-boxed only ----
        if use_strict and s.category == "maths" and s.gold is not None and cfg.use_quality:
            scorable = not s.answer_runaway and not s.think_cap_hit
            if scorable:
                t.quality = strict_quality_maths(s)
        # ---- run10 correct-only format penalty ----
        strict_ok = s.gold is not None and strict_boxed_numeric_match(s.answer, s.gold)
        lenient_ok = _lenient_maths_correct(s)
        if (use_format and s.category == "maths" and lenient_ok and not strict_ok
                and not s.answer_runaway):
            t.extra["format"] = -fmt_pen
            t.flags["format_polluted"] = True
        # ---- run11 ngram-rep: flat −0.5, word-level 8-gram x5, thinking + answer ----
        fired_ng = False
        if use_ngram and not s.answer_runaway:
            if ngram_rep_fired(s.thinking) or ngram_rep_fired(s.answer):
                t.extra["ngram_rep"] = -ng_pen
                fired_ng = True
                t.flags["ngram_rep"] = True
        # ---- run11 completion penalty (RSI trunc_penalty): think-cap-hit −0.25 flat;
        # precedence: ngram-penalized rows do not also eat completion (RSI elif),
        # answer_runaway rows never do (already −1.0).
        if use_comp and s.think_cap_hit and not s.answer_runaway and not fired_ng:
            t.extra["completion"] = -comp_pen
            t.flags["completion"] = True
        # ---- run13 stall penalty: proportional, thinking-only, correct-only gated.
        # cap-hit rows eat it unconditionally (empty answers are not correctness-priced).
        if use_stall:
            ratio, detail = stall_ratio(s)
            apply_stall = (s.think_cap_hit
                           or (s.category == "constraints" and t.quality >= cfg.brevity_gate)
                           or (lenient_ok and s.category == "maths")
                           or (s.category not in ("maths", "constraints")
                               and t.quality >= cfg.brevity_gate))
            # correct-only maths gate uses lenient correctness (strict quality would
            # double-count the format penalty population); wrong maths answers never
            # eat stall unless they ran into the cap.
            if apply_stall and ratio > 0.0:
                t.extra["stall"] = -stall_lambda * ratio
                t.flags["stall_ratio"] = round(ratio, 4)
                t.flags["stall_ngram_cov"] = detail["ngram_cov"]
                t.flags["stall_window_cov"] = detail["window_cov"]
    return out


rw.score_group = score_group_r13

# ---- run11 strict_quality routing patch (verbatim semantics from train_run11.py):
# strict mode must route constraints rows to constraints_quality, not the heuristic.
_orig_strict_quality = getattr(rw, "strict_quality", None)


def strict_quality(s: rw.Sample) -> float:
    """Process-local strict quality: constraints rows -> machine-checkable spec reward;
    maths rows -> strict boxed match; everything else -> vendor heuristic. Exposed as
    rw.strict_quality because the hidden gate reads it."""
    if s.category == "constraints" and s.gold is not None:
        return rw.constraints_quality(s.answer, s.gold)
    if s.category == "maths" and s.gold is not None:
        return strict_quality_maths(s)
    return rw.heuristic_quality(s)


rw.strict_quality = strict_quality

# constraints_quality: the original lived in the lost vendor copy. synth_constraints.py
# carries the same official-registry dispatch (the pool generator validates against it);
# re-export it under the vendor module namespace so train/harness call sites are stable.
# ---- threading part C: trajectory dumps carry RAW completion ids (run9 module body,
# verbatim mechanism). Text is retained for eyeball checks; ids are the token-exact
# substrate the drafter trains on (wave53 data-domain verdict).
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
                        "reward_extras": {key: round(v, 4) for key, v in (getattr(t, "extra", {}) or {}).items()},
                        "flags": t.flags})
    lc.write_jsonl(lc.LAB_DIR / "trajectories" / f"{tag}-step{step}.jsonl", out)


trl.dump_trajectories = _dump_trajectories_r9

import synth_constraints as _scmod

rw.constraints_quality = _scmod.constraints_quality
rw.strict_boxed_numeric_match = strict_boxed_numeric_match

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
        print(f"[run13] dropped {n_skip} constraint rows duplicating training prompts",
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




# reward_cfg extension: the vendor RewardConfig dataclass knows nothing of the run10-13
# fields. We do NOT edit the vendor; instead trl.reward_cfg is re-wrapped so the returned
# frozen dataclass instance carries the extras as object attributes (set via object.__setattr__
# because the dataclass is frozen). score_group_r13 reads them via getattr with OFF defaults,
# so a cfg built by any older code path reproduces pre-run10 semantics exactly.
_orig_reward_cfg_r13 = trl.reward_cfg

_RUN13_REWARD_FIELDS = ("strict_math_quality", "use_format_penalty", "format_penalty",
                        "use_ngram_rep", "ngram_rep_penalty",
                        "use_completion_penalty", "completion_penalty",
                        "use_stall", "stall_lambda")


def _reward_cfg_r13(args):
    cfg = _orig_reward_cfg_r13(args)
    for f in _RUN13_REWARD_FIELDS:
        object.__setattr__(cfg, f, getattr(args, f, False))
    # penalties default positive magnitudes; the flags control application
    if not getattr(args, "format_penalty", None):
        object.__setattr__(cfg, "format_penalty", 0.25)
    if not getattr(args, "ngram_rep_penalty", None):
        object.__setattr__(cfg, "ngram_rep_penalty", 0.5)
    if not getattr(args, "completion_penalty", None):
        object.__setattr__(cfg, "completion_penalty", 0.25)
    if not getattr(args, "stall_lambda", None):
        object.__setattr__(cfg, "stall_lambda", 0.5)
    return cfg


trl.reward_cfg = _reward_cfg_r13


def dry_run_init(args: argparse.Namespace) -> None:
    """Offline proof of the optimizer arm wiring (copied from run9/train_run9.py —
    the original home of this function; train_run10.py is lost)."""
    import json as _json

    import tinker
    from tinker.types.optim_step_request import OptimStepRequest

    cfg = trl.optimizer_config_for(args)
    params = trl.optim_params_for(args)

    from tinker.types.optimizer import OptimParamsBase

    ok_isinstance = isinstance(params, (tinker.AdamParams, OptimParamsBase))
    req = OptimStepRequest(optim_params=params, model_id="offline-check")
    wire = req.model_dump()
    want_key = "adam_params" if args.optimizer == "adam" else "optimizer_params"
    problems = []
    if not ok_isinstance:
        problems.append(f"optim_step isinstance gate would reject {type(params).__name__}")
    if want_key not in wire or "optim_params" in wire:
        problems.append(f"wire keys wrong: {sorted(wire)} (want {want_key})")

    out = {
        "arm": args.optimizer,
        "optimizer_config_for_creation": _json.loads(cfg.model_dump_json()),
        "optim_params_per_step": _json.loads(params.model_dump_json()),
        "optim_step_isinstance_gate_passes": ok_isinstance,
        "wire_key": want_key,
        "lr": args.lr,
    }
    print("== run13 dry-run-init: optimizer arm wiring (offline) ==")
    print(_json.dumps(out, indent=1))
    if problems:
        print("\nBLOCKERS:")
        for p in problems:
            print(f"  - {p}")
        raise SystemExit(1)
    print(f"\ndry-run-init OK — {args.optimizer} arm constructs and serialises correctly; "
          "no Tinker calls made.")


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
    print("== run13 dry-run configuration (run9/10 threading: %s) =="
          % ("ACTIVE" if _R9_ACTIVE else "DISABLED"))
    print(json.dumps({
        "tag": args.tag, "steps": args.steps, "optimizer": args.optimizer,
        "resume_state": args.resume_state or "STOCK BASE (fresh LoRA)",
        "pool": stats,
        "cat_frac": {"loop": args.loop_share, "constraints": args.constraints_share},
        "rows_per_step": per_step,
        "reward_optins": {
            "strict_math_quality": getattr(cfg, "strict_math_quality", False),
            "use_format_penalty": getattr(cfg, "use_format_penalty", False),
            "use_ngram_rep": getattr(cfg, "use_ngram_rep", False),
            "ngram_rep_penalty": getattr(cfg, "ngram_rep_penalty", None),
            "use_completion_penalty": getattr(cfg, "use_completion_penalty", False),
            "completion_penalty": getattr(cfg, "completion_penalty", None),
            "strict_math_quality": getattr(cfg, "strict_math_quality", False),
            "use_stall": getattr(cfg, "use_stall", False),
            "stall_lambda": getattr(cfg, "stall_lambda", None),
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
    if not getattr(cfg, "use_ngram_rep", False) or not getattr(cfg, "use_completion_penalty", False):
        problems.append("run11/12 companion defenses are OFF: spec requires "
                        "--use-ngram-rep and --use-completion-penalty ON")
    if not getattr(cfg, "strict_math_quality", False) or not getattr(cfg, "use_format_penalty", False):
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
    v1_rows_lost = len(train_v1_prompts) == 0  # tinker-run8 accident: original
    # v1 constraint pool is unrecoverable. overlap_v1==0 is then trivially true
    # and NOT evidence — see the deviation note printed below.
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
                        f"run13 inherits run12 REQUIRING the expanded v2 pool")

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

    # ---- run13 stall/reconstruction smoke checks (offline, deterministic) ----
    spin = "the answer is " + ("let me think about this more carefully again " * 30)
    clean = "First compute 3x = 12. So x = 4.\n\nThen verify: 3 * 4 = 12. Done."
    s_spin = rw.Sample("maths", spin, "\\boxed{4}", 300, 10, False, False, gold="4")
    s_clean = rw.Sample("maths", clean, "\\boxed{4}", 60, 10, False, False, gold="4")
    r_spin, d_spin = stall_ratio(s_spin)
    r_clean, d_clean = stall_ratio(s_clean)
    print(f"\nstall smoke: spin ratio {r_spin:.3f} (ngram_cov {d_spin['ngram_cov']}) "
          f"clean ratio {r_clean:.3f}")
    if r_spin <= r_clean:
        problems.append(f"stall detector inversion: spin {r_spin:.3f} <= clean {r_clean:.3f}")
    cfg_stall = trl.reward_cfg(args)
    grp = rw.score_group([s_spin, s_clean], cfg_stall)
    extras = [getattr(t, "extra", {}) for t in grp]
    print(f"score_group extras: spin {extras[0]} clean {extras[1]}")
    if getattr(cfg_stall, "use_stall", False):
        if "stall" not in extras[0]:
            problems.append("stall term missing on correct spinning rollout")
    # correct-only gate: wrong answer must not eat stall
    s_wrong = rw.Sample("maths", spin, "\\boxed{41}", 300, 10, False, False, gold="4")
    g_wrong = rw.score_group([s_wrong], cfg_stall)[0]
    if "stall" in getattr(g_wrong, "extra", {}):
        problems.append("correct-only gate broken: wrong answer ate the stall penalty")
    # cap-hit rows DO eat stall regardless of answer correctness
    s_cap = rw.Sample("maths", spin, "", 1600, 0, True, False, gold="4")
    g_cap = rw.score_group([s_cap], cfg_stall)[0]
    if getattr(cfg_stall, "use_stall", False) and "stall" not in getattr(g_cap, "extra", {}):
        problems.append("cap-hit stall exemption broken: capped spinning rollout did not eat stall")
    # reconstruction smoke: strict/format/ngram/completion terms fire as documented
    s_poll = rw.Sample("maths", "t", "\\boxed{45\\text{ miles}}", 200, 20, False, False, gold="45")
    g_poll = rw.score_group([s_poll], cfg_stall)[0]
    if lenient := getattr(cfg_stall, "use_format_penalty", False):
        if "format" not in getattr(g_poll, "extra", {}):
            problems.append("format penalty missing on correct-polluted boxed answer")
    if strict_boxed_numeric_match("\\boxed{45\\text{ miles}}", "45"):
        problems.append("strict match leaks: polluted box passed strict")
    if not strict_boxed_numeric_match("\\boxed{45}", "45"):
        problems.append("strict match broken: clean box failed strict")
    if getattr(cfg_stall, "strict_math_quality", False):
        if g_poll.quality != 0.0:
            problems.append(f"strict quality not applied: polluted box scored {g_poll.quality}")
    rep5 = " ".join(["looping forever now"] * 30)  # 3-word unit repeated, 8-gram present x5
    s_rep = rw.Sample("maths", rep5, "\\boxed{4}", 400, 10, False, False, gold="4")
    g_rep = rw.score_group([s_rep], cfg_stall)[0]
    if getattr(cfg_stall, "use_ngram_rep", False) and "ngram_rep" not in getattr(g_rep, "extra", {}):
        problems.append("ngram-rep did not fire on 8-gram x5 repetition")
    if v1_rows_lost:
        print("\nDEVIATION NOTICE: v1 constraint pool is lost (tinker-run8 accident) — the "
              "holdout-vs-v1 overlap check is vacuous. Risk analysis: v1 used a 17-type "
              "mixture, v2 holdout rows draw over 25 types; collision probability is "
              "negligible but nonzero. Documented in SKILL.md 2026-12-06.")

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
    merged_path = HERE / "data" / f"pool_run13_{args.tag}.jsonl"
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
    # run10 reconstruction flags (semantics rebuilt in this file; defaults frozen from run11/12)
    # strict-math-quality / use-format-penalty already exist above with run12 defaults.
    # run13 single variable: stall penalty, λ=0.5 (decision recorded in SKILL.md 2026-12-06:
    # comparable peak magnitude to the existing flat items ngram-rep −0.5 / completion −0.25,
    # but proportional in [0,1] so it prices spinning rather than length itself)
    ap.add_argument("--use-stall", action=argparse.BooleanOptionalAction, default=True,
                    help="run13 single variable: stall-ratio penalty on the thinking segment")
    ap.add_argument("--stall-lambda", type=float, default=0.5)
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
        args.tag = f"run13-stall" if args.arm else f"run13-{args.optimizer}"
    args.no_brevity = not args.brevity  # reward_cfg reads no_brevity
    return args


if __name__ == "__main__":
    args = parse()
    if args.dry_run_init:
        dry_run_init(args)
    elif args.dry_run:
        dry_run(args)
    else:
        asyncio.run(train(args))
