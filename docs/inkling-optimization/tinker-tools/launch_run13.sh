#!/bin/zsh
# run13-stall: stall-triggered idle-spin penalty round.
# Pre-registered in research/run13-preregistration.md (2026-12-06).
# Base: run11-step16 (same chain as run12, single-variable attribution).
# Single variable: stall-ratio penalty on the thinking segment, lambda 0.5,
# correct-only gated, cap-hit rows always eat it.
cd /Users/sonder/dageno-modelbench/tinker-run13
VENV=/Users/sonder/dageno-modelbench/tinker-prime/.venv/bin/python
export TINKER_API_KEY=$(cat ~/.tinker/api_key 2>/dev/null)

# run11-step16 trainer state — resolved from harvest logs 2026-12-04.
# run11 hidden-gate final: release candidate = step16 (last of 4/4 passing checkpoints).
#   sampler path (for reference): tinker://959f71c2-.../sampler_weights/run11-constraints-step16
#   trainer state (resume):       tinker://959f71c2-.../weights/run11-constraints-step16
RESUME_STATE="tinker://959f71c2-31a9-551a-882e-3b1f17829604:train:0/weights/run11-constraints-step16"
if [ -z "$RESUME_STATE" ]; then
  echo "run13 not armed: RESUME_STATE empty" >&2
  exit 1
fi

exec $VENV train_run13.py \
  --tag run13-stall --optimizer adam --lr 1e-4 --arm run13-stall \
  --steps 16 --start-step 0 \
  --resume-state "$RESUME_STATE" \
  > logs/launch_run13-stall.out 2>&1
