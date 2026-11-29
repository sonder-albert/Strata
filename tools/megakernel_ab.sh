#!/bin/zsh
# megakernel v2 (INK_MOE_FUSE) A/B validation - run AFTER GPU recovers.
# A: INK_MOE_FUSE=0 (separate gu/dn)  B: INK_MOE_FUSE=1 (fused megakernel)
# Gate 1: bit-exact generated tokens + identical logits hashes (determinism).
# Gate 2: tok/s comparison via wall time of fixed-gen runs (small prompts first).
set -u
EXE=/Users/sonder/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling
MODEL=/Users/sonder/dageno-modelbench/sq10.strata
OUT=/tmp/megakernel_ab; mkdir -p $OUT
PROMPT="200002,200004,100,200010,200000,200004,101,200010,200001,200004"

run() { # $1=fuse 0|1  $2=tag
  local t0=$(python3 -c 'import time;print(time.time())')
  INK_MOE_FUSE=$1 INK_LOGITS_HASH=1 INK_FUSE_DEBUG=1 \
    $EXE --native $MODEL --prompt-ids "$PROMPT" --gen 64 --draft off \
    > $OUT/tokens_$2.txt 2> $OUT/log_$2.txt
  local t1=$(python3 -c 'import time;print(time.time())')
  echo "$2 wall=$(python3 -c "print(f'{$t1-$t0:.2f}s')") rc=$?"
}

run 0 unfused
run 1 fused

echo "=== token diff ==="
diff $OUT/tokens_unfused.txt $OUT/tokens_fused.txt && echo "TOKENS IDENTICAL"
echo "=== logits hash diff ==="
grep logits-hash $OUT/log_unfused.txt > $OUT/h0.txt
grep logits-hash $OUT/log_fused.txt > $OUT/h1.txt
diff $OUT/h0.txt $OUT/h1.txt && echo "LOGITS BIT-EXACT"
echo "=== fuse debug (last lines) ==="
grep FUSEDBG $OUT/log_fused.txt | tail -3

# copy-prop A/B (feature landed 2026-11-29, gated on this A/B passing bitwise)
# only meaningful on a prompt with a repeated >=5-token suffix; use the same
# prompt for both legs (the matcher fires on rq.gen_ids).
echo "=== copy-prop A/B (INK_COPY_PROP) ==="
EXE2=/Users/sonder/dageno-modelbench/strata-ink67-fp8/strata-inkling-metal
CP_PROMPT="1,2,3,4,5, 10,11,12,13,14, 1,2,3,4,5"   # trailing 5-token repeat
run2() { # $1=copy 0|1  $2=tag
  local t0=$(python3 -c 'import time;print(time.time())')
  INK_COPY_PROP=$1 INK_LOGITS_HASH=1 \
    $EXE2 --native $MODEL --prompt-ids "$CP_PROMPT" --gen 32 --draft dspark \
    > $OUT/cp_tokens_$2.txt 2> $OUT/cp_log_$2.txt
  local t1=$(python3 -c 'import time;print(time.time())')
  echo "$2 wall=$(python3 -c "print(f'{$t1-$t0:.2f}s')")"
}
run2 0 cp_off
run2 1 cp_on
diff $OUT/cp_tokens_cp_off.txt $OUT/cp_tokens_cp_on.txt && echo "COPY TOKENS IDENTICAL"
grep logits-hash $OUT/cp_log_cp_off.txt > $OUT/cp_h0.txt
grep logits-hash $OUT/cp_log_cp_on.txt > $OUT/cp_h1.txt
diff $OUT/cp_h0.txt $OUT/cp_h1.txt && echo "COPY LOGITS BIT-EXACT"
grep -i 'copy\|drafts' $OUT/cp_log_cp_on.txt | tail -5
