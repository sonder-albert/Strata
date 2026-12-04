#!/bin/zsh
# run12-constraints: constraint-spec-diversity second round.
# Pre-registered in research/run12-preregistration.md (2026-12-04).
# DO NOT LAUNCH before leader decision (Tinker balance + queue window).
# Base: run11-step16 — leader ruling 2026-12-04 (same chain, single-variable attribution).
cd /Users/sonder/dageno-modelbench/tinker-run8
VENV=/Users/sonder/dageno-modelbench/tinker-prime/.venv/bin/python
export TINKER_API_KEY=$(cat ~/.tinker/api_key 2>/dev/null)

# run11-step16 trainer state — resolved from harvest logs 2026-12-04.
# run11 hidden-gate final: release candidate = step16 (last of 4/4 passing checkpoints).
#   sampler path (for reference): tinker://959f71c2-.../sampler_weights/run11-constraints-step16
#   trainer state (resume):       tinker://959f71c2-.../weights/run11-constraints-step16
RESUME_STATE="tinker://959f71c2-31a9-551a-882e-3b1f17829604:train:0/weights/run11-constraints-step16"
if [ -z "$RESUME_STATE" ]; then
  echo "run12 not armed: RESUME_STATE empty" >&2
  exit 1
fi

exec $VENV train_run12.py \
  --tag run12-constraints --optimizer adam --lr 1e-4 --arm run12-constraints \
  --steps 16 --start-step 0 \
  --resume-state "$RESUME_STATE" \
  > logs/launch_run12-constraints.out 2>&1
