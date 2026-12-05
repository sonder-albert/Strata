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

# copy-prop A/B (feature landed 2026-11-29, gated on this A/B passing bitwise).
# copy_spec_step_greedy only exists in the SERVE backend (ink_metal_backend.mm);
# the bench CLI (strata-inkling-metal) never calls it, so the old EXE2 leg was
# vacuous. This drives --serve via stdin protocol.
echo "=== copy-prop A/B (INK_COPY_PROP, serve protocol) ==="
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
/opt/anaconda3/envs/pytorch_venv/bin/python "$SCRIPT_DIR/cp_ab_driver.py" copy_ab
