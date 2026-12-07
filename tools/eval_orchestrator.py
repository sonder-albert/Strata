#!/usr/bin/env python3
"""eval_orchestrator — weight-grouped, single-load-per-group eval scheduler.

Replaces the retired per-leg chain scripts (2026-12-02 wired-memory postmortem).
Legs declare their model + env; the runner executes groups in order. Evals
spawn ink_shim.py (via INK_EXE) instead of the real binary, so every leg in
the same weight/env group reuses the serve_pool resident engine — one load
per group instead of one per leg.

Safety rails (each one exists because its absence burned us):
  - skips legs whose output already exists with coverage >= threshold
  - per-leg wall clock cap; timeout marks leg failed-but-continuable
  - memory watcher: aborts leg if wired crosses WIRED_ABORT_MB mid-run
    (memwatch v6 is the backstop; this is the graceful version)
  - full state in /tmp/eval_orch_state.json — restart-safe, resumable
  - legs never overlap: strictly serial, one at a time, forever
  - coverage audit after each bench leg: coverage < 0.95 = NOT a verdict-grade
    result; retried once with scaled timecap before moving on
"""
import json, os, subprocess, sys, threading, time

PY = '/opt/anaconda3/envs/pytorch_venv/bin/python'
HOME = '/Users/sonder/dageno-modelbench'
SHIM = f'{HOME}/strata-fork/tools/ink_shim.py'
STATE = '/tmp/eval_orch_state.json'
LOG = '/tmp/eval_orchestrator.log'
MANIFEST = sys.argv[1] if len(sys.argv) > 1 else f'{HOME}/eval_manifest.json'
WIRED_ABORT_MB = 22000

# Singleton guard (2026-12-03 incident: a boundary-restart chain launched TWO
# orchestrators; both restored the same persisted queue and double-ran the
# prio-0 gsm8k leg in parallel, doubling GPU load and racing one output file.
# We got lucky — mc counters are terminal-state and the harness rewrite is
# atomic — but the class of bug must be impossible, not lucky.)
# macOS has no flock(1) in base; pidfile + liveness probe is sufficient here
# because a dead pid's file is unambiguous evidence.
PIDFILE = '/tmp/eval_orchestrator.pid'
def singleton_guard():
    try:
        old = int(open(PIDFILE).read().strip())
        r = subprocess.run(['ps', '-p', str(old), '-o', 'command='],
                           capture_output=True, text=True, timeout=5).stdout
        if old != os.getpid() and 'eval_orchestrator' in r:
            sys.stderr.write(f'eval_orchestrator already running as pid {old} — refusing to start a duplicate\n')
            sys.exit(2)
    except (ValueError, FileNotFoundError):
        pass
    tmp = PIDFILE + '.tmp'
    open(tmp, 'w').write(str(os.getpid()))
    os.replace(tmp, PIDFILE)
singleton_guard()

def log(msg):
    line = f"{time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')

def wired_mb():
    try:
        out = subprocess.run(['vm_stat'], capture_output=True, text=True, timeout=5).stdout
        for line in out.splitlines():
            if 'wired down' in line:
                return int(line.split(':')[1].strip().rstrip('.')) * 16384 // (1024 * 1024)
    except Exception:
        pass
    return None

def load_state():
    try:
        return json.load(open(STATE))
    except Exception:
        return {'legs': {}}

def save_state(st):
    tmp = STATE + '.tmp'
    json.dump(st, open(tmp, 'w'), indent=1, sort_keys=True)
    os.replace(tmp, STATE)

QUEUE_SNAP = '/tmp/eval_orch_queue.json'

def save_queue(queue):
    try:
        # The snapshot is restart recovery, not a history log. Drop legs whose
        # state verdict is already terminal-ok so restarts do not carry a long
        # tail of completed names forward and make the live queue look duplicated.
        # Runtime skips are still authoritative; this only shrinks the artifact.
        try:
            st_now = load_state()
        except Exception:
            st_now = {'legs': {}}
        pending = [leg for leg in queue
                   if st_now.get('legs', {}).get(leg.get('name'), {}).get('verdict') != 'ok']
        tmp = QUEUE_SNAP + '.tmp'
        json.dump(pending, open(tmp, 'w'))
        os.replace(tmp, QUEUE_SNAP)
    except Exception:
        pass

def load_queue():
    try:
        return json.load(open(QUEUE_SNAP))
    except Exception:
        return None

def coverage_of(path, planned_n):
    if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
        return 0.0
    # 2026-12-06 jsonl fix: collect legs write JSONL (one json object per line),
    # json.load throws, coverage returned 0.0 forever, and retry_scale looped the
    # leg indefinitely (stall-anatomy burned 4 x 15min GPU before manual surgery).
    if path.endswith('.jsonl'):
        try:
            n = sum(1 for line in open(path) if line.strip())
            return min(1.0, n / max(planned_n, 1))
        except Exception:
            return 0.0
    try:
        d = json.load(open(path))
        if isinstance(d, dict) and 'coverage' in d:
            return float(d['coverage'])
        # 2026-12-04: probe/verdict-format jsons (fg_probe, dflash2 three-arm) are
        # verdict-grade artifacts without row arrays — coverage comes from their
        # own completion counters, not row-counting. Without this the orchestrator
        # computed cov 0.0 on a fully-completed CLOSED verdict and would have
        # re-burned the leg on every restart.
        if isinstance(d, dict) and isinstance(d.get('requests_done'), int) and d.get('requests_total'):
            return float(d['requests_done']) / max(float(d['requests_total']), 1.0)
        # 2026-12-07 cb-activation schema fix: the A/B activation harnesses
        # (passcomposer / batchprefill / prefixcache) write a single-shot
        # completeness artifact — every request in the fixed probe set either
        # ran or is explicitly counted in witness_missing/parse_failures. The
        # counters total_reqs / total_probe_reqs are the terminal-outcome
        # evidence; without this branch they scored coverage 0.0 and would
        # re-burn GPU time after any orchestrator restart (they stayed in the
        # persisted queue because only 'ok' verdicts are filtered out).
        if isinstance(d, dict) and isinstance(d.get('total_reqs'), int) and d['total_reqs'] > 0:
            return 1.0
        if isinstance(d, dict) and isinstance(d.get('total_probe_reqs'), int) and d['total_probe_reqs'] > 0:
            return 1.0
        # 2026-12-07 schema wave-2: probe/verdict artifacts whose completeness is a
        # terminal verdict field (copyprop_probe verdict string) or a report dict
        # (bpdiag three-arm comparisons) — both are single-shot harnesses like the
        # cb-activation family; without these branches they score cov 0.0 forever
        # and re-burn on every restart.
        if isinstance(d, dict) and isinstance(d.get('verdict'), str) and d['verdict']:
            return 1.0
        if isinstance(d, dict) and isinstance(d.get('report'), dict) and d['report']:
            return 1.0
        if isinstance(d, dict) and 'verdict' in d and 'legs' in d:
            legs = d.get('legs') or {}
            done = sum(1 for v in legs.values() if isinstance(v, dict) and 'metrics' in v)
            return float(done) / max(float(len(legs)), 1.0) if legs else 0.0
        if isinstance(d, dict):
            # row-less summary formats (mc_eval: mmlu/ifeval write only counters).
            # completed rows = correct + incorrect outcomes; noparse/cap_hit are
            # still terminal outcomes, so every attempted row counts as covered.
            # the 'n' field is the ATTEMPTED count in these formats (they early-exit
            # on cap) — coverage is attempted/planned, not perfect-completion.
            # mc_eval truncates 'details' to 200 rows regardless of n, so row-counting
            # under-reports coverage for it; the counters are the authority there.
            # (bug measured 2026-12-03: mmlu-sf4 n=500 coverage computed 0.4 -> a
            # vacuous retry burned 2h of the run9 critical path.)
            if 'n' in d and isinstance(d.get('correct'), int):
                return min(1.0, float(d['n']) / max(planned_n, 1)) if planned_n else 1.0
        rows = d if isinstance(d, list) else d.get('rows', d.get('results', d.get('details', d.get('detail', d.get('cells', [])))))
        if isinstance(rows, dict):
            rows = list(rows.values())
        n = len(rows)
        nr = sum(1 for r in rows if isinstance(r, dict) and (r.get('not_run') or r.get('status') == 'not_run'))
        # loopstress rows use finished=False (not not_run) for rows the engine
        # never completed. The 15:15 incident: a shim-cascade-aborted leg wrote
        # 24 rows with done=0/24 and coverage computed 1.0 — a vacuous PASS fed
        # straight into the run9 checkpoint verdict. finished=False is exactly
        # the same information as not_run and must count the same way.
        nr += sum(1 for r in rows if isinstance(r, dict) and r.get('finished') is False)
        return (n - nr) / max(planned_n, 1)
    except Exception:
        return 0.0

def run_leg(leg, st):
    name = leg['name']
    log(f'== LEG {name} starting ({leg.get("kind","bench")}) ==')
    # 2026-12-03 pre-spawn memory gate: the nanoattention probe (or any other
    # weight-mapping process) can hold the GPU/wired budget at the exact
    # moment a leg starts. Previously the leg spawned into that state and the
    # mid-run abort killed it within seconds, burning a 'failed' verdict on a
    # leg that never began. Now we wait (up to 40min, beyond which the leg is
    # better off failing loudly) for wired memory to fall below the abort
    # threshold BEFORE spawning. Mid-run aborts stay — they protect the GPU
    # from genuine leak/runaway states.
    waited = 0
    while waited < 2400:
        w = wired_mb()
        if w is None or w < WIRED_ABORT_MB:
            break
        if waited == 0:
            log(f'{name}: wired={w}MB already at/over abort threshold — waiting for GPU memory to free')
        time.sleep(20)
        waited += 20
    if waited >= 2400:
        log(f'{name}: wired still high after 40min wait — running anyway')
    elif waited:
        log(f'{name}: memory wait cleared after {waited}s')
    # 2026-12-03 cooldown gate: after a memwatch intervention the pool refuses
    # attaches for 60min. Legs spawned inside that window die in ~15s with
    # BrokenPipe — the shim can't even attach. 28 legs were massacred in 90
    # seconds this way (run9 acceptance included). Wait out the cooldown
    # instead of burning verdicts; the leg ordering is unaffected because we
    # simply sleep in place.
    #
    # Re-read the flag after every sleep slice. The first version computed one
    # wake deadline from a snapshot, but memwatch can refresh the timestamp
    # while we are asleep; run9-step24 then woke 5min early, attached inside
    # the refreshed cooldown, and produced a false BrokenPipe failure.
    cooldown_started = None
    while True:
        try:
            cts = float(open('/tmp/memory_crisis.flag').read().strip())
            remain = cts + 3600 - time.time()
        except Exception:
            remain = 0
        if remain <= 0:
            if cooldown_started is not None:
                log(f'{name}: memory-crisis cooldown clear after {int(time.time() - cooldown_started)}s')
            break
        if cooldown_started is None:
            cooldown_started = time.time()
            log(f'{name}: memory-crisis cooldown active, waiting for shim gate')
        time.sleep(min(20, remain + 1))
    env = dict(os.environ)
    env['INK_EXE'] = SHIM
    env['STRATA_METAL_KEEPALIVE_MS'] = '0'
    for k, v in leg.get('env', {}).items():
        env[k] = str(v)
    cap = leg.get('cap_min', 90) * 60
    logfile = open(f'/tmp/orch_{name}.log', 'w')
    t0 = time.time()
    proc = subprocess.Popen(['bash', '-c', leg['cmd']], cwd=HOME,
                            stdout=logfile, stderr=subprocess.STDOUT, env=env)
    aborted = False
    while True:
        rc = proc.poll()
        if rc is not None:
            break
        if time.time() - t0 > cap:
            log(f'{name}: TIMEOUT at cap {cap/60:.0f}min — killing')
            proc.terminate()
            time.sleep(3)
            if proc.poll() is None:
                proc.kill()
            aborted = True
            break
        w = wired_mb()
        if w is not None and w >= WIRED_ABORT_MB:
            log(f'{name}: MEMORY ABORT wired={w}MB — killing leg (memwatch backstop will confirm)')
            proc.terminate()
            time.sleep(3)
            if proc.poll() is None:
                proc.kill()
            aborted = True
            break
        time.sleep(15)
    rc = proc.poll()
    dt = time.time() - t0
    logfile.close()
    # coverage verdict
    out = leg.get('out')
    cov = coverage_of(out, leg.get('planned_n', 1)) if out else (1.0 if rc == 0 else 0.0)
    verdict = 'ok' if (rc == 0 and not aborted and cov >= leg.get('cov_need', 0.95)) else \
              'low-coverage' if (rc == 0 and not aborted) else 'failed'
    # durable copy: /tmp is purged by macOS after days of uptime (verified loss
    # 2026-12-03: 11 legs' outputs vanished while dropfiles sat renamed .done).
    # verdict-relevant jsons get mirrored into the repo-adjacent eval-results/
    # the moment the leg finishes; /tmp stays the live-write target.
    if out and os.path.exists(out):
        try:
            durable = os.path.join(HOME, 'eval-results')
            os.makedirs(durable, exist_ok=True)
            dst = os.path.join(durable, os.path.basename(out))
            if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(out):
                import shutil as _sh
                _sh.copy2(out, dst)
        except Exception as e:
            log(f'{name}: durable copy failed (non-fatal): {str(e)[:80]}')
    st['legs'][name] = {'rc': rc, 'verdict': verdict, 'coverage': cov,
                        'wall_s': dt, 'finished_at': time.time(), 'aborted': aborted}
    save_state(st)
    log(f'LEG {name} done rc={rc} cov={cov:.2f} verdict={verdict} ({dt/60:.1f}min)')
    return verdict

def main():
    manifest = json.load(open(MANIFEST))
    st = load_state()
    groups = list(manifest['groups'])
    dropdir = manifest.get('dropdir')
    # flatten in group order; legs inside each group sorted by env fingerprint
    # so identical-env legs run contiguously and share one resident engine
    # (an env change forces a pool reload — the fingerprint IS the engine key)
    queue = []
    for g in groups:
        legs_sorted = sorted(g['legs'], key=lambda l: json.dumps(l.get('env', {}), sort_keys=True))
        for leg in legs_sorted:
            leg['_group'] = g['group']
            queue.append(leg)
    persisted = load_queue()
    if persisted:
        queue = persisted
        log(f'orchestrator start: restored persisted queue of {len(queue)} legs (restart-safe; .done no longer destroys in-memory work)')
    else:
        log(f'orchestrator start: {len(queue)} legs in {len(groups)} groups')

    def scan_dropdir():
        """Late-arriving work (run8 packs produced by harvest while the queue
        is running) lands as one JSON file per group in the dropdir; consumed
        once (renamed .done). Insertion honors the filename priority prefix
        (00-highest..99-lowest): legs insert BEFORE the first already-queued
        leg whose group priority is numerically higher (lower priority), so a
        decision-critical retry never waits behind a bulk diagnostic tail.
        Same-priority ties stay FIFO. State verdicts still gate the legs."""
        # 2026-12-03 dead-letter fix: insertion positions are computed in the
        # REMAINING window only. Before this fix, a dropfile that landed while
        # the loop index had already passed the target position was inserted
        # behind the cursor — the loop never revisits earlier indices, so
        # run9/efprof acceptance legs sat in the queue unexecuted forever.
        # `_seen` was the only observable symptom: legs present in the
        # persisted queue file but absent from the run log.
        floor = scan_dropdir.floor
        def prio(grp_name, leg):
            g = leg.get('_group', grp_name) or ''
            import re as _re
            m = _re.match(r'^(\d+)', g)
            return int(m.group(1)) if m else 50
        def fname_prio(fn):
            import re as _re
            m = _re.match(r'^(\d+)', fn)
            return int(m.group(1)) if m else 50
        if not dropdir or not os.path.isdir(dropdir):
            return
        for fn in sorted(os.listdir(dropdir)):
            if not fn.endswith('.json'):
                continue
            p = os.path.join(dropdir, fn)
            try:
                grp = json.load(open(p))
                fprio = fname_prio(fn)
                legs = sorted(grp['legs'], key=lambda l: json.dumps(l.get('env', {}), sort_keys=True))
                for leg in legs:
                    leg['_group'] = grp['group']
                    leg['_prio'] = fprio
                # insert ahead of the first still-pending queued leg with
                # strictly lower priority — never before the loop floor
                ins = len(queue)
                for qi, qleg in enumerate(queue):
                    if qi < floor:
                        continue
                    if qleg.get('_prio', 50) > fprio:
                        ins = qi
                        break
                if ins < floor:
                    ins = floor
                for leg in legs:
                    queue.insert(ins, leg)
                    ins += 1
                os.rename(p, p + '.done')
                log(f'dropdir: queued {len(grp["legs"])} legs from {fn} (group {grp["group"]}, prio {fprio}, pos {ins - len(legs)})')
                save_queue(queue)
            except Exception as e:
                log(f'dropdir: skipping {fn}: {e}')

    scan_dropdir.floor = 0
    scan_dropdir()
    idx = 0
    # env-name lint (2026-12-04, Laplace eval-queue audit): an env var that reaches
    # no code path makes the leg silently vacuous (INK_DRAFT_LEN incident). Build
    # the known-env universe once from engine sources + harness scripts; legs whose
    # INK_/STRATA_ env names match nothing are still run (lint is advisory — the
    # cost of a false positive drop is a lost measurement night) but the warning
    # lands in the log AND the leg verdict note so the failure is never silent.
    def _known_env_names():
        import re as _re, subprocess as _sp
        roots = ['engine/src/inkling2', 'tools']
        names = set()
        for root in roots:
            try:
                out = _sp.run(['grep', '-rhoE', r'(INK|STRATA_INK)_[A-Z0-9_]+', root],
                              capture_output=True, text=True, timeout=30, cwd=f'{HOME}/strata-fork').stdout
                names.update(x for x in out.split() if len(x) > 4)
            except Exception:
                pass
        return names
    # 2026-12-05 fix: the once-at-startup snapshot went stale whenever the engine
    # gained new env vars mid-run (INK_PREFILL_KV_MODE false positive on the p1
    # legs). Re-scan cheaply when source mtimes change: walk the two roots, take
    # the newest mtime, rebuild only when it advances. Cost between scans ~ a
    # few hundred stats per leg — negligible next to a 25min bench leg.
    _lint_cache = {'fp': None, 'names': set()}
    def known_envs():
        import os as _os
        newest = 0.0
        for root in ('engine/src/inkling2', 'tools'):
            rp = _os.path.join(HOME, 'strata-fork', root)
            for dp, _dn, fns in _os.walk(rp):
                for fn in fns:
                    if fn.endswith(('.h', '.hpp', '.c', '.cc', '.cpp', '.py', '.metal')):
                        try:
                            newest = max(newest, _os.path.getmtime(_os.path.join(dp, fn)))
                        except OSError:
                            pass
        if newest != _lint_cache['fp']:
            try:
                _lint_cache['names'] = _known_env_names()
                _lint_cache['fp'] = newest
            except Exception:
                pass
        return _lint_cache['names']
    try:
        known_envs()
    except Exception:
        pass
    def env_lint(leg):
        bad = []
        for k in leg.get('env', {}):
            if (k.startswith('INK_') or k.startswith('STRATA_')) and known_envs() and k not in known_envs():
                bad.append(k)
        return bad
    while idx < len(queue):
        leg = queue[idx]
        idx += 1
        name = leg['name']
        unknown = env_lint(leg)
        if unknown:
            log(f'ENV-LINT {name}: {unknown} reach no code path — leg may be vacuous')
        cur = st['legs'].get(name, {})
        if cur.get('verdict') == 'ok':
            log(f'skip {name}: already ok')
            continue
        out = leg.get('out')
        if out and leg.get('cov_need') and coverage_of(out, leg.get('planned_n', 1)) >= leg['cov_need']:
            log(f'skip {name}: output already exists with sufficient coverage')
            st['legs'][name] = {'verdict': 'ok', 'coverage': coverage_of(out, leg.get('planned_n', 1)), 'note': 'pre-existing'}
            save_state(st)
            continue
        # stale output cleanup — partial files must not survive into analysis
        if out and os.path.exists(out):
            os.remove(out)
        # Model-existence gate: legs whose model pack has not landed yet (repack
        # chains run for hours) must not burn a failure verdict — defer them to
        # the tail of the live queue. The leg is re-examined after every
        # intervening leg, so it fires as soon as the file appears. Legs whose
        # model path can never materialize still fail eventually, but only after
        # everything runnable has run, which is the correct order regardless.
        model_paths = [str(v) for v in leg.get('env', {}).values() if str(v).endswith(('.strata', '.safetensors'))]
        missing = [p for p in model_paths if not os.path.exists(p)]
        if missing:
            if leg.get('_defer_count', 0) < len(queue) + 4:
                leg['_defer_count'] = leg.get('_defer_count', 0) + 1
                log(f'{name}: model missing ({os.path.basename(missing[0])}), deferring to tail (x{leg["_defer_count"]})')
                queue.append(leg)
                save_queue(queue)
                continue
            log(f'{name}: model still missing after {leg["_defer_count"]} defers — running anyway (will fail fast)')
        save_queue(queue)
        verdict = run_leg(leg, st)
        # 2026-12-08 zombie-loop fix: save_queue filters by verdict, but the leg
        # is still IN the in-memory queue list here, so the snapshot rewritten
        # pre-run (line above) kept it and post-run nothing rewrote the snapshot
        # at all — a respawned orchestrator restored the terminal leg forever
        # ('skip X: already ok' once per minute). Drop finished legs from the
        # live list and rewrite the snapshot now that the verdict exists.
        if verdict in ('ok', 'failed') or (verdict == 'low-coverage' and not leg.get('retry_scale')):
            try:
                queue.remove(leg)
            except ValueError:
                pass
        save_queue(queue)
        if verdict == 'low-coverage' and leg.get('retry_scale'):
            log(f'{name}: retrying with timecap x{leg["retry_scale"]}')
            leg2 = dict(leg)
            leg2['cmd'] = leg['cmd'].replace('--timecap 9600', f'--timecap {int(9600*leg["retry_scale"])}')
            leg2['cap_min'] = int(leg.get('cap_min', 90) * leg['retry_scale'])
            leg2['name'] = name  # same state slot
            run_leg(leg2, st)
        scan_dropdir.floor = idx
        scan_dropdir()
    log('ALL-GROUPS-DONE')
    st['done'] = time.time()
    save_state(st)

if __name__ == '__main__':
    main()
