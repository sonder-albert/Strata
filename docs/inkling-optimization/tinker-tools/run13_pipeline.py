#!/usr/bin/env python3
"""run13 post-launch harvest/repack/acceptance pipeline (2026-12-06).

Derived from run13_pipeline.py — identical logic, run13-owned files only. rm -rf of the
merged scratch dir replaced with shutil.rmtree (run13 hygiene deviation, behavior identical).

Watches the run13 training log, pairs checkpoint events (trainer-state path) with
hidden-gate verdicts (hidden_gate_run13-stall.jsonl), then per checkpoint:

  passes=True   -> download adapter -> merge (CPU) -> pack sq10 -> sq10repack
                   -> drop canonical acceptance legs into /tmp/eval_dropdir
  passes=False  -> download adapter for archive only (no merge, no eval)

Design rules inherited from the run10 chain audit (research/run11-readiness-audit.md):
  * candidate set is data-driven: checkpoint events with a non-null trainer-state
    path only. Tinker does not persist steps before --state-from; those simply
    never become candidates.
  * hidden-gate verdict is the ONLY quality gate for merge+eval spend.
  * merge/pack/repack are CPU/numpy (run10 manual harvest verified merge_adapter
    defaults --device cpu) but heavy on RAM: merge copies 19.5GB base, pack writes
    15.7GB expert bodies. On this 32GB machine GPU eval already wires ~13GB, so a
    memory gate (free+inactive+speculative >= MEM_NEED_GB) serialises heavy steps.
  * never touch /tmp/eval_orch_queue.json (orchestrator-private); dropfiles only.
  * long-running: launch inside `screen -dmS run13pipe`.

Usage:
  python3 run13_pipeline.py                # production loop
  python3 run13_pipeline.py --dry-run      # walk logic on existing artifacts, no mutations
  python3 run13_pipeline.py --selftest     # synthetic fixture join test, no filesystem deps
  touch /tmp/run13_pipeline_stop           # graceful stop after current step
"""
import argparse
import json
import os
import subprocess
import sys
import time

HOME = '/Users/sonder/dageno-modelbench'
WORK = f'{HOME}/tinker-run13'
PY_TINKER = f'{HOME}/tinker-prime/.venv/bin/python'
PY_EVAL = '/opt/anaconda3/envs/pytorch_venv/bin/python'
MERGE = f'{HOME}/refs/inkling-2-mini-unbound/scripts/v3stack/merge_adapter.py'
PACK = f'{HOME}/strata-fork/tools/pack_unbound_strata.py'
REPACK = f'{HOME}/strata-fork/tools/requant_sq10_repack.py'
BASE = f'{HOME}/hf-noloop-v2'

TAG = 'run13-stall'
TRAINLOG = f'{WORK}/logs/train_{TAG}.log'
GATELOG = f'{WORK}/logs/hidden_gate_{TAG}.jsonl'
LOG = f'{WORK}/logs/run13_pipeline.log'
STOP = '/tmp/run13_pipeline_stop'
DROPDIR = '/tmp/eval_dropdir'
NEEDS_HUMAN = '/tmp/run13_needs_human'


def write_needs_human(reason, extra=None):
    payload = {
        'when': time.strftime('%Y-%m-%d %H:%M:%S'),
        'source': 'run13_pipeline',
        'reason': reason,
        'log': LOG,
    }
    if extra:
        payload.update(extra)
    # do not clobber a human-resolution note written by another component for
    # a DIFFERENT cause — append to a list file instead of replacing
    existing = None
    if os.path.exists(NEEDS_HUMAN):
        try:
            existing = json.load(open(NEEDS_HUMAN))
        except Exception:
            existing = {'unreadable': True}
    if existing and existing.get('source') != 'run13_pipeline':
        merged = {'alerts': [existing, payload]}
        with open(NEEDS_HUMAN, 'w') as f:
            json.dump(merged, f, indent=1)
    else:
        with open(NEEDS_HUMAN, 'w') as f:
            json.dump(payload, f, indent=1)
    log('NEEDS_HUMAN written: ' + reason)

MEM_NEED_GB = 3.0    # 2026-12-04 evidence: inactive cache REFUSES to reclaim under allocation pressure on this host (measured live) — free+inactive never rises no matter how long we wait, so any high gate deadlocks the chain. pack/repack are page-cache-heavy mmap workloads; the honest protection is the orchestrator-level wired/swap watchers, not this number.       # free+inactive+speculative required before merge/pack/repack
DOWNLOAD_TRIES = 4
POLL_S = 120


def log(msg):
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + msg
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


# ---------------- train-log / gate-log pairing ----------------

def read_checkpoints(path):
    """step -> trainer-state path, only non-null (Tinker-persisted) entries."""
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        if '"event": "checkpoint"' not in line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get('event') == 'checkpoint' and d.get('path'):
            out[int(d['step'])] = d['path']
    return out


def read_gate(path):
    """step -> passes bool, plus the detail record. eval_error counts as fail-closed."""
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        try:
            d = json.loads(line)
        except Exception:
            continue
        ev = d.get('event')
        if ev == 'hidden_gate':
            out[int(d['step'])] = {'passes': bool(d.get('passes')), 'rec': d}
        elif ev == 'hidden_gate_eval_error':
            out[int(d['step'])] = {'passes': False, 'rec': d, 'eval_error': True}
    return out


def training_done(path):
    if not os.path.exists(path):
        return False
    tail = open(path).read()[-2000:]
    return '"event": "done"' in tail


# ---------------- memory gate ----------------

def mem_available_gb():
    free = inactive = speculative = 0
    for line in os.popen('vm_stat').read().splitlines():
        parts = line.replace('.', '').split()
        if line.startswith('Pages free'):
            free = int(parts[2])
        elif line.startswith('Pages inactive'):
            inactive = int(parts[2])
        elif line.startswith('Pages speculative'):
            speculative = int(parts[2])
    return (free + inactive + speculative) * 16384 / 1e9


def wait_mem(need_gb, dry):
    while True:
        avail = mem_available_gb()
        if avail >= need_gb:
            log(f'mem gate pass: {avail:.1f}GB available >= {need_gb}GB')
            return True
        if dry:
            log(f'mem gate (dry): {avail:.1f}GB < {need_gb}GB — would wait')
            return False
        log(f'mem gate: {avail:.1f}GB < {need_gb}GB, waiting 120s')
        time.sleep(120)
        if os.path.exists(STOP):
            return False


# ---------------- per-step actions ----------------

def run(cmd, logprefix, dry):
    log(f'{logprefix}: {" ".join(cmd) if isinstance(cmd, list) else cmd}')
    if dry:
        return 0
    r = subprocess.run(cmd, stdout=open(LOG, 'a'), stderr=subprocess.STDOUT)
    return r.returncode


def download_adapter(step, tstate_path, tag=TAG, dry=False):
    outdir = f'{WORK}/adapter_{tag}_step{step}'
    target = os.path.join(outdir, 'adapter_model.safetensors')
    if os.path.exists(target):
        log(f'step{step}: adapter already downloaded')
        return outdir
    os.makedirs(outdir, exist_ok=True)
    for attempt in range(1, DOWNLOAD_TRIES + 1):
        rc = run([PY_TINKER, f'{HOME}/tinker-prime/download_adapter.py',
                  '--state', tstate_path, '--out', outdir],
                 f'step{step} download try{attempt}', dry)
        if rc == 0 and (dry or os.path.exists(target)):
            return outdir
        log(f'step{step} download try{attempt} rc={rc}, backoff 60s')
        if not dry:
            time.sleep(60)
    log(f'step{step} DOWNLOAD FAILED after {DOWNLOAD_TRIES} tries')
    return None


def build_dropfile(step, repack_out, tag=TAG):
    """Canonical acceptance legs, copied verbatim from the run10 step16 chain
    (02c) plus the ifeval leg corrected per the --timecap transcription fix."""
    g = f'02-run13-step{step}'
    legs = [
        {'name': f'{tag}-step{step}-gsm8k',
         'cmd': f'{PY_EVAL} strata-fork/tools/gsm8k_eval.py --n 150 --temp 0.6 --seed 42 '
                f'--parallel 4 --gen 4096 --timecap 9600 --boxed --chat 0.9 '
                f'--out /tmp/gsm8k_{tag}-step{step}.json',
         'env': {'GSM8K_MODEL': repack_out},
         'out': f'/tmp/gsm8k_{tag}-step{step}.json',
         'planned_n': 150, 'cap_min': 120, 'kind': 'bench', 'cov_need': 0.95, 'retry_scale': 1.5},
        {'name': f'{tag}-step{step}-loopstress',
         'cmd': f'{PY_EVAL} strata-fork/tools/loopstress_eval.py --model {repack_out} '
                f'--parallel 4 --gen 4096 --temp 0.6 --seed 42 --chat 0.9 '
                f'--out /tmp/loopstress_{tag}-step{step}.json',
         'env': {'LOOPSTRESS_MODEL': repack_out},
         'out': f'/tmp/loopstress_{tag}-step{step}.json',
         'planned_n': 1, 'cap_min': 90, 'kind': 'bench', 'cov_need': 0},
        {'name': f'{tag}-step{step}-ifeval',
         'cmd': f'{PY_EVAL} strata-fork/tools/ifeval_eval.py --n 541 --parallel 4 --gen 4096 '
                f'--chat 0.9 --out /tmp/ifeval_{tag}-step{step}.json',
         'env': {'IFEVAL_MODEL': repack_out},
         'out': f'/tmp/ifeval_{tag}-step{step}.json',
         'planned_n': 541, 'cap_min': 150, 'kind': 'bench', 'cov_need': 0.5, 'retry_scale': 1.5},
    ]
    return {'group': g, 'legs': legs}


def atomic_drop(step, payload, dry):
    path = f'{DROPDIR}/02-run13-step{step}-acceptance.json'
    if os.path.exists(path) or os.path.exists(path + '.done'):
        log(f'step{step}: dropfile already exists — skip')
        return
    log(f'step{step}: dropping acceptance legs -> {path}')
    if dry:
        log(f'step{step} dry dropfile payload: ' + json.dumps(payload, ensure_ascii=False)[:600])
        return
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def process_step(step, tstate_path, passed, dry):
    """One checkpoint end-to-end. Heavy stages serialised by the caller loop."""
    adapter = download_adapter(step, tstate_path, dry=dry)
    if adapter is None:
        return 'download-failed'
    if not passed:
        log(f'step{step}: hidden-gate FAIL — adapter archived, no merge/eval')
        return 'archived-only'

    merged = f'{WORK}/merged_{TAG}_step{step}'
    packout = f'{HOME}/{TAG}-step{step}-sq10.strata'
    repackout = f'{HOME}/{TAG}-step{step}-sq10repack.strata'
    if os.path.exists(repackout):
        log(f'step{step}: repack exists — skip straight to dropfile check')
    else:
        if not wait_mem(MEM_NEED_GB, dry):
            return 'mem-blocked'
        if not os.path.exists(os.path.join(merged, 'model-00001-of-00001.safetensors')):
            rc = run([PY_TINKER, MERGE, '--base', BASE, '--adapter', adapter,
                      '--out', merged, '--parts', 'attn_experts',
                      '--rounding', 'stochastic', '--seed', '0',
                      '--report', f'{WORK}/merged_{TAG}_step{step}.merge_report.json'],
                     f'step{step} merge', dry)
            if rc != 0:
                log(f'step{step} MERGE FAILED rc={rc}')
                return 'merge-failed'
        if not wait_mem(MEM_NEED_GB, dry):
            return 'mem-blocked'
        rc = run([PY_TINKER, PACK, '--hf', merged, '--out', packout,
                  '--build-tag', f'{TAG.upper()}-STEP{step}'],
                 f'step{step} pack', dry)
        if rc != 0 or (not dry and not os.path.exists(packout)):
            log(f'step{step} PACK FAILED rc={rc}')
            return 'pack-failed'
        if not wait_mem(MEM_NEED_GB, dry):
            return 'mem-blocked'
        rc = run([PY_TINKER, REPACK, '--src', packout, '--out', repackout],
                 f'step{step} repack', dry)
        if rc != 0 or (not dry and not os.path.exists(repackout)):
            log(f'step{step} REPACK FAILED rc={rc}')
            return 'repack-failed'
        if not dry:
            import shutil
            shutil.rmtree(merged, ignore_errors=True)  # merged dir is 19.5GB scratch;
            # repack is the artifact of record (run13: shutil, no shell rm)
        log(f'step{step} pack+repack done')
    atomic_drop(step, build_dropfile(step, repackout), dry)
    return 'accepted'


# ---------------- main loop ----------------

def main():
    global TAG, TRAINLOG, GATELOG
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--once', action='store_true', help='single pass, no polling')
    ap.add_argument('--tag', default=TAG)
    ap.add_argument('--trainlog', default=None)
    ap.add_argument('--gatelog', default=None)
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    dry = args.dry_run
    TAG = args.tag
    TRAINLOG = args.trainlog or f'{WORK}/logs/train_{TAG}.log'
    GATELOG = args.gatelog or f'{WORK}/logs/hidden_gate_{TAG}.jsonl'
    log(f'run13 pipeline started (dry={dry}) tag={TAG} trainlog={TRAINLOG} gatelog={GATELOG}')
    state = {}  # step -> status
    while True:
        if os.path.exists(STOP):
            log('stopped by flag')
            return 1
        ckpts = read_checkpoints(TRAINLOG)
        gate = read_gate(GATELOG)
        pending_pair = False
        done = training_done(TRAINLOG)

        # --- leader decision 2026-12-04: only the LAST gate-passing checkpoint earns
        # merge+pack+acceptance spend. Earlier passing checkpoints are recorded as
        # 'superseded' — their adapters still download-archive through process_step
        # only if they were already in flight; in this implementation they are never
        # started. Failing checkpoints still archive their adapters immediately
        # (cheap, useful for forensics). The acceptance candidate is selected once,
        # when no newer checkpoint can still appear (training done), as the max step
        # with passes=True.
        for step in sorted(ckpts):
            if step in state and state[step] in ('accepted', 'archived-only',
                                                 'merge-failed', 'pack-failed',
                                                 'repack-failed', 'download-failed',
                                                 'superseded'):
                continue
            if step not in gate:
                # verdict not written yet (gate eval runs after the sampler save);
                # wait rather than guess — fail-closed either way
                pending_pair = True
                continue
            verdict = gate[step]
            if not verdict['passes']:
                log(f'step{step}: paired checkpoint+gate passes=False — archive adapter only')
                state[step] = process_step(step, ckpts[step], False, dry)
                log(f'step{step}: status={state[step]}')
                continue
            # passing checkpoint: the acceptance spend decision is NEVER made inside
            # this ordered loop — a newer passing checkpoint may exist later in the
            # same scan. All passing-step processing goes through the done-time
            # resolution below (or defers while training is live); here we only
            # supersede steps already dominated by a paired newer passer.
            newer = [s for s in sorted(ckpts) if s > step]
            newer_passing_paired = any(s in gate and gate[s]['passes'] for s in newer)
            if newer_passing_paired:
                state[step] = 'superseded'
                log(f'step{step}: superseded by newer passing checkpoint {max(s for s in newer if gate.get(s, {}).get("passes"))} — no merge/eval spend')
                continue
            pending_pair = True  # defer the spend decision to done-time resolution
            continue

        # done-time resolution: pick the last passing checkpoint among those still
        # unresolved, supersede the rest
        if done:
            paired_passing = [s for s in sorted(ckpts)
                              if s in gate and gate[s]['passes']
                              and state.get(s) not in ('accepted', 'merge-failed', 'pack-failed',
                                                       'repack-failed', 'download-failed')]
            if len(paired_passing) > 1:
                keep = max(paired_passing)
                for s in paired_passing:
                    if s != keep and state.get(s) in (None, 'mem-blocked'):
                        state[s] = 'superseded'
                        log(f'step{s}: superseded at done-time resolution — step{keep} is the last passing checkpoint')
            if paired_passing:
                keep = max(paired_passing)
                if state.get(keep) in (None, 'mem-blocked'):
                    log(f'step{keep}: last passing checkpoint — processing acceptance')
                    state[keep] = process_step(keep, ckpts[keep], True, dry)
                    log(f'step{keep}: status={state[keep]}')

        # the all-fail alert must not depend on the exit path below: when every gate
        # verdict is already in and training is done, a failing run is a fact NOW —
        # page once even if mem-blocked work would otherwise keep the loop alive
        # (or --once/dry runs exit through the early return).
        if done and ckpts and not os.path.exists(NEEDS_HUMAN):
            all_paired = all(s in gate for s in ckpts)
            any_passing_now = any(gate.get(s, {}).get('passes') for s in ckpts)
            if all_paired and not any_passing_now:
                write_needs_human(
                    'hidden-gate total failure: no checkpoint passed — no run13 acceptance will happen',
                    {'steps': {str(s): gate.get(s, {}).get('passes') for s in sorted(ckpts)}})

        if dry or args.once:
            log(f'pass complete: {json.dumps(state)} done={done} pending_pair={pending_pair}')
            return 0
        if done and not pending_pair:
            unresolved = [s for s in sorted(ckpts) if state.get(s) in (None, 'mem-blocked')]
            if not unresolved:
                log('training done, all checkpoints resolved — pipeline exit')
                return 0
        time.sleep(POLL_S)


def selftest():
    """Synthetic pairing logic test, no filesystem or network."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tl = os.path.join(td, 'train.log')
        gl = os.path.join(td, 'gate.jsonl')
        with open(tl, 'w') as f:
            f.write(json.dumps({'event': 'checkpoint', 'step': 4, 'path': None}) + '\n')
            f.write(json.dumps({'event': 'checkpoint', 'step': 8,
                                'path': 'tinker://x/weights/run13-step8'}) + '\n')
            f.write(json.dumps({'event': 'checkpoint', 'step': 12,
                                'path': 'tinker://x/weights/run13-step12'}) + '\n')
            f.write(json.dumps({'event': 'done'}) + '\n')
        with open(gl, 'w') as f:
            f.write(json.dumps({'event': 'hidden_gate_base', 'step': 0}) + '\n')
            f.write(json.dumps({'event': 'hidden_gate', 'step': 8, 'passes': True}) + '\n')
            f.write(json.dumps({'event': 'hidden_gate_eval_error', 'step': 12,
                                'passes': False}) + '\n')
        ckpts = read_checkpoints(tl)
        gate = read_gate(gl)
        assert 4 not in ckpts, 'null-path step must not be a candidate'
        assert ckpts[8].endswith('step8') and ckpts[12].endswith('step12')
        assert gate[8]['passes'] is True
        assert gate[12]['passes'] is False and gate[12].get('eval_error')
        assert training_done(tl)
        # dropfile shape matches the orchestrator contract (same keys as 02c chain)
        payload = build_dropfile(8, '/x/y.strata')
        for leg in payload['legs']:
            for k in ('name', 'cmd', 'env', 'out', 'planned_n', 'cap_min', 'kind'):
                assert k in leg, f'missing dropfile key {k}'
        assert '--timecap' not in payload['legs'][2]['cmd'], 'ifeval must not carry --timecap'
        assert '--timecap 9600' in payload['legs'][0]['cmd'], 'gsm8k must carry --timecap'
        print('SELFTEST PASS: pairing fail-closed, null-path exclusion, dropfile schema')
        return 0


if __name__ == '__main__':
    sys.exit(main())
