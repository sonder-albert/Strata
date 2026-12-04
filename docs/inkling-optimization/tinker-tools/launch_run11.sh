#!/bin/zsh
# run11-constraints: constraint-rumination repair round.
# Pre-registered in RUN11-PREP-DRAFT.md. DO NOT LAUNCH before:
#   1. run10 acceptance verdict (decides base checkpoint / resume-state below)
#   2. gate-reference decision pinned (vs base ckpt vs previous ckpt — see spec §5)
#   3. effort-sweep ifeval result read (recalibrates expected gain)
cd /Users/sonder/dageno-modelbench/tinker-run8
VENV=/Users/sonder/dageno-modelbench/tinker-prime/.venv/bin/python
export TINKER_API_KEY=$(cat ~/.tinker/api_key 2>/dev/null)

# TODO: fill after run10 verdict — run10 best ckpt trainer state if accepted,
# else run9-adam-step28 (same as run10's resume-state).
# Known trainer-state paths (harvest log, 2026-12-04):
#   step12: tinker://cc83afae-0d8b-54b1-9a8c-034f16033221:train:0/weights/run10-format-step12
#   step16: tinker://cc83afae-0d8b-54b1-9a8c-034f16033221:train:0/weights/run10-format-step16
#   fallback: tinker://54f2730b-a2f2-54ed-9b9f-8864d5779e7f:train:0/weights/run9-adam-step28
# Decision rule (RUN11-PREP-DRAFT §0): pick the run10 ckpt that passes canonical
# acceptance; step16 preferred if tied (trailing reward step13 0.5445 vs step12 0.4286).
RESUME_STATE="tinker://cc83afae-0d8b-54b1-9a8c-034f16033221:train:0/weights/run10-format-step12"
if [ "$RESUME_STATE" = "FILL_ME_AFTER_RUN10_VERDICT" ]; then
  echo "run11 not armed: fill RESUME_STATE after run10 acceptance verdict" >&2
  exit 1
fi

exec $VENV train_run11.py \
  --tag run11-constraints --optimizer adam --lr 1e-4 --arm run11-constraints \
  --steps 16 --start-step 0 \
  --resume-state "$RESUME_STATE" \
  > logs/launch_run11-constraints.out 2>&1
