#!/usr/bin/env python3
"""Deterministic line-protocol stand-in for strata-inkling --serve, used ONLY
by opd_a_smoke.py --cpu-smoke. No weights, no GPU: the "target" is a crc32
hash of the context and the "draft" is a self-conditioned hash chain that
agrees with the target ~70% of the time. It implements just enough of the
native protocol for the OPD-A driver:

  READY <nctx> stop hold holdb          (printed immediately, ignoring argv)
  GENERATE <req_id> <max_new> <ids>     (k=v options ignored; processed inline)
  T <req_id> <tok>                      per emitted token
  DONE <req_id> <gen> <plen> <pms> <dms> <finish> <acc> <off> <reused>
  QUIT

Verify windows are emulated with nd=4 draft positions; rows are appended to
the INK_VERROW_DUMP file (schema identical to ink_serve.h) up to and including
the first rejection, exactly like the real merged-verify consumption loop.
"""
import json
import os
import sys
import zlib

ND = 4
VOCAB = 32000


def h(*xs):
    c = 0
    for x in xs:
        c = zlib.crc32(str(x).encode(), c)
    return c


def target_token(context):
    return h('t', *context) % VOCAB


def draft_token(context, prev_draft):
    """Self-conditioned draft chain: depends on the context AND on the draft's
    own previous proposal, mimicking the Markov draft."""
    if h('coin', *context, prev_draft) % 10 < 7:
        return target_token(context)
    return (target_token(context) + 1 + h('off', prev_draft) % 5) % VOCAB


def generate(req_id, max_new, ids, verrow, slot):
    prompt_len = len(ids)
    context = list(ids)
    emitted = []
    acc = 0
    off = 0
    fin = 'length'
    row = 0
    while len(emitted) < max_new:
        sp0 = len(emitted)
        ctx = list(context)
        prev_draft = -1
        i = 0
        while len(emitted) < max_new and i <= ND:
            tok = target_token(ctx)
            has_draft = i < ND
            if has_draft:
                dft = draft_token(ctx, prev_draft)
                off += 1
            else:
                dft = -1
            ok = bool(has_draft and dft == tok)
            if verrow:
                verrow.write(json.dumps({
                    'slot': slot, 'row': row,
                    'pos': prompt_len + sp0 + i, 'i': i,
                    'draft': dft, 'tok': tok, 'ok': 1 if ok else 0,
                }) + '\n')
                row += 1
            emitted.append(tok)
            context.append(tok)
            print('T %s %d' % (req_id, tok), flush=True)
            if ok:
                acc += 1
                prev_draft = dft
                ctx.append(tok)
                i += 1
                continue
            break
    print('DONE %s %d %d 1.0 2.0 %s %d %d 0' % (
        req_id, len(emitted), prompt_len, fin, acc, off), flush=True)


def main():
    print('READY 4096 stop hold holdb', flush=True)
    vpath = os.environ.get('INK_VERROW_DUMP', '')
    verrow = open(vpath, 'a') if vpath else None
    nreq = 0
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            if line == 'QUIT':
                break
            w = line.split()
            if w[0] != 'GENERATE' or len(w) < 4:
                print('ERR unknown command', flush=True)
                continue
            req_id = w[1]
            max_new = int(w[2])
            ids = [int(x) for x in w[-1].split(',') if x]
            # rounds are synchronized pairs submitted back-to-back; first of a
            # pair lands in slot 0, second in slot 1, matching the real engine's
            # lowest-free-slot rule
            generate(req_id, max_new, ids, verrow, nreq % 2)
            nreq += 1
    finally:
        if verrow:
            verrow.close()


if __name__ == '__main__':
    main()
