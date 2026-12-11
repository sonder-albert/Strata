#!/usr/bin/env python3
"""report_table_fill.py - fill the mainstream bench table in release/COMMUNITY-REPORT.md §10.

Reads the mainstream-sweep eval jsons (mc_eval/math500/humaneval harness outputs),
renders a small markdown table (rows = bench with protocol annotation, columns =
sq10-base / unbound-v3 / run10-step12 / run11-step16), and replaces the content
between <!-- mainstream-table-start --> / <!-- mainstream-table-end --> inside
the `## 10.` section. Everything else in the report is byte-preserved.

Usage:
  report_table_fill.py            # fill mode: update the report in place
  report_table_fill.py --check    # report which inputs are ready / missing / low coverage
  report_table_fill.py --scan-dir DIR --report PATH   # fixture/testing overrides

Metric rules (harness contracts, verified against tools/mc_eval.py etc.):
  mc_eval (mmlu):  acc over n; coverage = (n - noparse) / n  (noparse rows never produced
                   a gradeable answer - mostly termination failures at gen 768).
  math500:         acc over completed n; coverage field native (not_run rows excluded).
  humaneval:       pass1 over n; coverage assumed 1.0 (compile-exec is deterministic).
  coverage < 0.95  -> cell renders LOW-COV instead of a number (never quote thin data).
  Missing file     -> PENDING.
Footnotes: mc legs with noparse/n > 5% or cap_hit/n > 5% get a footnote carrying the
exact counts - the termination pathology (§8 of the report) makes these numbers
load-bearing, they must not hide inside a bare percentage.
"""
import argparse
import json
import os
import re
import sys

SCAN_DIR = '/tmp'
REPORT = os.path.expanduser('~/dageno-modelbench/release/COMMUNITY-REPORT.md')
SECTION_RE = re.compile(r'^## 10\.', re.M)
NEXT_SECTION_RE = re.compile(r'^## ', re.M)
MARK_START = '<!-- mainstream-table-start -->'
MARK_END = '<!-- mainstream-table-end -->'
LOW_COV = 0.95

COLUMNS = ['sq10-base', 'unbound-v3', 'run10-step12', 'run11-step16']

# (bench, column) -> input json basename (under scan dir). Cells without an entry
# are structurally absent (no such leg is queued) and render PENDING.
INPUTS = {
    # MMLU-500 (mc_eval: n500 chat0.9 reasoning gen768 seed 1234)
    ('mmlu', 'sq10-base'):   'mmlu_sq10_n500.json',
    ('mmlu', 'unbound-v3'):  'mmlu_unbound-v3-sq10-sq10repack_n500.json',
    ('mmlu', 'run10-step12'): 'mmlu_run10-format-step12-sq10repack_n500.json',
    ('mmlu', 'run11-step16'): 'mmlu_run11-constraints-step16-sq10repack_n500.json',
    # MATH-500 (math500_eval: n500 gen4096 temp0.6 seed42 chat0.9)
    ('math500', 'run10-step12'): 'math500_run10-format-step12-sq10repack.json',
    ('math500', 'run11-step16'): 'math500_run11-constraints-step16-sq10repack.json',
    # HumanEval-164 (humaneval_eval: n164 gen4096 chat0.9 temp0.6)
    ('humaneval', 'run10-step12'): 'humaneval_run10-format-step12-sq10repack.json',
    ('humaneval', 'run11-step16'): 'humaneval_run11-constraints-step16-sq10repack.json',
}

BENCH_ROWS = [
    ('mmlu',      'MMLU-500 (mc, gen 768, chat 0.9)'),
    ('math500',   'MATH-500 (gen 4096, temp 0.6)'),
    ('humaneval', 'HumanEval-164 pass@1 (gen 4096, temp 0.6)'),
]


def load_cell(scan_dir, bench, col):
    """-> dict(status, value, coverage, notes) for one table cell."""
    name = INPUTS.get((bench, col))
    if not name:
        return {'status': 'absent'}
    path = os.path.join(scan_dir, name)
    if not os.path.exists(path):
        return {'status': 'missing', 'path': path}
    try:
        d = json.load(open(path))
    except Exception as e:
        return {'status': 'corrupt', 'path': path, 'err': str(e)[:80]}

    if bench == 'mmlu':
        n = d.get('n') or 0
        noparse = d.get('noparse') or 0
        cap_hit = d.get('cap_hit') or 0
        cov = (n - noparse) / n if n else 0.0
        return {
            'status': 'ok', 'path': path, 'value': d.get('acc'), 'n': n,
            'coverage': cov, 'noparse': noparse, 'cap_hit': cap_hit,
            'termination_rate': d.get('termination_rate'),
        }
    if bench == 'math500':
        return {
            'status': 'ok', 'path': path, 'value': d.get('acc'), 'n': d.get('n'),
            'coverage': d.get('coverage', 1.0), 'total_jobs': d.get('total_jobs'),
        }
    # humaneval
    return {
        'status': 'ok', 'path': path, 'value': d.get('pass1'), 'n': d.get('n'),
        'coverage': d.get('coverage', 1.0),
    }


def render_cell(cell):
    if cell['status'] in ('absent', 'missing', 'corrupt'):
        return 'PENDING'
    if cell['coverage'] is not None and cell['coverage'] < LOW_COV:
        return 'LOW-COV'
    if cell['value'] is None:
        return 'PENDING'
    return '%.1f%%' % (cell['value'] * 100)


def render_table(cells):
    lines = []
    hdr = '| bench (protocol) | ' + ' | '.join(COLUMNS) + ' |'
    sep = '|---|' + '|'.join(['---'] * len(COLUMNS)) + '|'
    lines.append(hdr)
    lines.append(sep)
    footnotes = []
    for bench, label in BENCH_ROWS:
        row = [label]
        for col in COLUMNS:
            cell = cells.get((bench, col), {'status': 'absent'})
            txt = render_cell(cell)
            if cell.get('status') == 'ok':
                n = cell.get('n') or 0
                noparse = cell.get('noparse') or 0
                cap_hit = cell.get('cap_hit') or 0
                if n and (noparse / n > 0.05 or cap_hit / n > 0.05):
                    idx = len(footnotes) + 1
                    txt += ' †%d' % idx
                    footnotes.append(
                        '†%d %s/%s: noparse=%d/%d, cap_hit=%d/%d, termination_rate=%.2f — answer-extraction failures dominate this cell; compare like-for-like, not against a healthy-termination frame'
                        % (idx, bench, col, noparse, n, cap_hit, n, cell.get('termination_rate') or 0.0))
                elif cell['coverage'] < LOW_COV:
                    idx = len(footnotes) + 1
                    txt += ' †%d' % idx
                    footnotes.append(
                        '†%d %s/%s: coverage %.3f — LOW-COV cell, number withheld'
                        % (idx, bench, col, cell['coverage']))
            row.append(txt)
        lines.append('| ' + ' | '.join(row) + ' |')
    if footnotes:
        lines.append('')
        lines.extend(footnotes)
    return '\n'.join(lines)


def check_mode(cells):
    rows = []
    for (bench, col), name in sorted(INPUTS.items()):
        cell = cells[(bench, col)]
        if cell['status'] == 'missing':
            rows.append('MISSING   %-9s %-13s %s' % (bench, col, name))
        elif cell['status'] == 'corrupt':
            rows.append('CORRUPT   %-9s %-13s %s (%s)' % (bench, col, name, cell.get('err')))
        else:
            cov = cell.get('coverage', 1.0)
            tag = 'LOW-COV   ' if cov < LOW_COV else 'READY     '
            rows.append('%s %-9s %-13s acc/pass=%s cov=%.3f n=%s' %
                        (tag, bench, col,
                         ('%.4f' % cell['value']) if cell.get('value') is not None else '?',
                         cov, cell.get('n')))
    print('\n'.join(rows))
    n_ready = sum(1 for c in cells.values() if c.get('status') == 'ok' and c.get('coverage', 1) >= LOW_COV)
    print('---\n%d/%d inputs ready at full coverage' % (n_ready, len(INPUTS)))


def update_report(report_path, table_md):
    src = open(report_path).read()
    m = SECTION_RE.search(src)
    if not m:
        raise SystemExit('no ## 10. section in ' + report_path)
    nxt = NEXT_SECTION_RE.search(src, m.end())
    sec_end = nxt.start() if nxt else len(src)
    section = src[m.start():sec_end]

    block = MARK_START + '\n' + table_md + '\n' + MARK_END
    if MARK_START in section and MARK_END in section:
        pre = section[:section.index(MARK_START)]
        post = section[section.index(MARK_END) + len(MARK_END):]
        new_section = pre + block + post
    else:
        # insert the marker pair at the end of the section (before trailing whitespace)
        stripped = section.rstrip('\n')
        new_section = stripped + '\n\n' + block + '\n'
    out = src[:m.start()] + new_section + src[sec_end:]
    open(report_path, 'w').write(out)
    return MARK_START not in section  # True if we inserted fresh markers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--scan-dir', default=SCAN_DIR)
    ap.add_argument('--report', default=REPORT)
    args = ap.parse_args()

    cells = {}
    for bench, _label in BENCH_ROWS:
        for col in COLUMNS:
            cells[(bench, col)] = load_cell(args.scan_dir, bench, col)

    if args.check:
        check_mode(cells)
        return 0

    table = render_table(cells)
    inserted = update_report(args.report, table)
    print('mainstream table written to %s %s' %
          (args.report, '(markers inserted fresh at §10 end)' if inserted else '(existing markers replaced)'))
    print('---')
    print(table)
    return 0


if __name__ == '__main__':
    sys.exit(main())
