#!/usr/bin/env python3
"""Recover completed IFEval rows from an INK_TRAJ_LOG JSONL file.

Why this exists: the pre-2026-12-04 ifeval harness wrote its canonical JSON only
at process exit. A timeout kill erased hundreds of completed rows even though
the engine trajectory log already contained every generated token in `gen_ids`.
This tool reconstructs the same recovery format that the patched harness writes,
so `ifeval_eval.py --analyze-progress` can score the salvage offline.

The trajectory file may contain multiple concatenated runs. We select the latest
run by locating the newest initial-batch low request ids (`if0`..`if3`) after
the previous high-water mark, then taking rows from the earliest of those
restarted ids onward. This preserves the first four completions even when their
finish order is not the submission order.
"""
import argparse, json, os, time


def numeric_rid(rid):
    if isinstance(rid, str) and rid.startswith('if') and rid[2:].isdigit():
        return int(rid[2:])
    return None


def latest_run_rows(rows, initial_width=4):
    # Find the final reset into the low initial batch. In-order completion is
    # not guaranteed inside a parallel window, so use all if0..ifN-1 and take
    # the earliest line among their latest occurrences.
    initials = [f'if{i}' for i in range(initial_width)]
    latest_pos = {}
    for pos, rec in enumerate(rows):
        rid = rec.get('req_id')
        if rid in initials:
            latest_pos[rid] = pos
    if len(latest_pos) < len(initials):
        # No restart/low batch found; assume the whole file is one run.
        return rows, 0
    start = min(latest_pos.values())
    return rows[start:], start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--traj', required=True)
    ap.add_argument('--out-progress', required=True)
    ap.add_argument('--model', default=os.environ.get('IFEVAL_MODEL', '/Users/sonder/dageno-modelbench/sq10.strata'))
    ap.add_argument('--gen', type=int, default=1280)
    ap.add_argument('--chat', type=float, default=0.9)
    ap.add_argument('--rows', type=int, default=541)
    ap.add_argument('--initial-width', type=int, default=4)
    args = ap.parse_args()

    rows = []
    with open(args.traj) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    run_rows, start = latest_run_rows(rows, args.initial_width)
    done = {}
    skipped_no_ids = 0
    for rec in run_rows:
        rid = rec.get('req_id')
        if numeric_rid(rid) is None or rid in done:
            continue
        ids = rec.get('gen_ids')
        if not isinstance(ids, list):
            skipped_no_ids += 1
            continue
        done[rid] = ids

    sig = json.dumps({'model': args.model, 'gen': args.gen, 'chat': args.chat,
                      'rows': args.rows}, sort_keys=True, separators=(',', ':'))
    tmp = args.out_progress + '.tmp'
    with open(tmp, 'w') as f:
        f.write(json.dumps({'type': 'meta', 'sig': sig, 'started_at': time.time(),
                            'recovered_from': args.traj, 'traj_start_row': start},
                           separators=(',', ':')) + '\n')
        for rid in sorted(done, key=lambda x: numeric_rid(x)):
            f.write(json.dumps({'rid': rid, 'tokens': done[rid], 'done_at': time.time()},
                               separators=(',', ':')) + '\n')
    os.replace(tmp, args.out_progress)
    print('recovered %d rows from %s (start row %d, skipped_no_ids %d) -> %s' %
          (len(done), args.traj, start, skipped_no_ids, args.out_progress))


if __name__ == '__main__':
    main()
