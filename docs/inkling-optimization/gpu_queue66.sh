#!/bin/zsh
# GPU queue 66: Top-and-KLD float64 protocol — first real measurement (after q65).
# wave42 top-3 action #3. Verdict keys pre-registered:
#   self-check drift != 0        -> engine SCORE path or protocol is broken: INVALID, investigate before any use
#   sq10-vs-hfbf16 kld           -> first quantitative SQ10 distribution-drift measurement;
#                                   expect 1e-4..1e-2 territory for 6-dom; thinkchain/longctx split is the wave42 blind-spot probe
#   coverage.teacher/student     -> if mean < 0.9 the sparse-mode numbers are soft; report with the bound, do not upgrade claims
#   truncation.mass_corr_absmax  -> if > 1e-4 the absolute kld headline needs anchor-mode calibration before publication
# Anchor leg (k=1024, 4 rows incl 1 longctx) calibrates the sparse floor; full-vocab transport is
# documented impractical in kld_eval.py docstring (days per eval) and NOT attempted.
set -u
cd /Users/sonder/dageno-modelbench
PY=/opt/anaconda3/envs/pytorch_venv/bin/python
while [ ! -f /tmp/gpu_queue65_done ] || ls /tmp/gpu_queue65_done.invalid* >/dev/null 2>&1; do sleep 120; done
while pgrep -f "strata-inkling" > /dev/null 2>&1 || pgrep -f "llama-server" > /dev/null 2>&1; do sleep 20; done
sleep 5
export STRATA_METAL_KEEPALIVE_MS=0
LOG=/tmp/gpu_queue66.log
echo "queue66 start $(date)" > $LOG
KLD=/Users/sonder/dageno-modelbench/strata-fork/tools/kld_eval.py
PROMPTS=/Users/sonder/dageno-modelbench/strata-fork/tools/kld_prompts_v2.json
RES=/Users/sonder/dageno-modelbench/research/kld-wave42
mkdir -p $RES /tmp/kld-teachercache

# leg 0: engine-vs-engine identical-file self-check (fast, GPU-only, vacuity gate)
# student = teacher = sq10.strata through the same SCORE channel: drift must be exactly 0
# (bit-identical weights, bit-identical engine) — any nonzero KL means the channel lies.
$PY $KLD --provider strata \
  --teacher /Users/sonder/dageno-modelbench/sq10.strata \
  --student /Users/sonder/dageno-modelbench/sq10.strata \
  --self-check --prompts $PROMPTS --rows-per-domain 1 --rows 4 \
  --topk 64 --out $RES/leg0_selfcheck.json >> $LOG 2>&1
echo "leg0 rc=$? $(date)" >> $LOG
while pgrep -f "strata-inkling" > /dev/null 2>&1; do sleep 10; done

# leg 1: teacher reference generation — torch hf-bf16 CPU, chunked, cached fp16.
# LONG (hours): the 26GB bf16 teacher on CPU. kld_eval prints the memory plan first;
# teacher cache makes this cost one-time for every future student comparison.
$PY $KLD --teacher-provider torch --teacher /Users/sonder/dageno-modelbench/hf-bf16 \
  --student-provider strata --student /Users/sonder/dageno-modelbench/sq10.strata \
  --teacher-cache /tmp/kld-teachercache \
  --prompts $PROMPTS --rows-per-domain 2 \
  --topk 128 --out $RES/leg1_sq10_vs_bf16.json >> $LOG 2>&1
echo "leg1 rc=$? $(date)" >> $LOG
while pgrep -f "strata-inkling" > /dev/null 2>&1; do sleep 10; done

# leg 2: anchor calibration — topk 1024 (full-row fallback via STRATA_INK_NO_CAND inside provider),
# 3 rows incl the longest longctx row available in the cap, sparse-vs-anchor floor comparison.
$PY $KLD --teacher-provider torch --teacher /Users/sonder/dageno-modelbench/hf-bf16 \
  --student-provider strata --student /Users/sonder/dageno-modelbench/sq10.strata \
  --teacher-cache /tmp/kld-teachercache \
  --prompts $PROMPTS --rows 3 \
  --topk 1024 --out $RES/leg2_anchor_k1024.json >> $LOG 2>&1
echo "leg2 rc=$? $(date)" >> $LOG
while pgrep -f "strata-inkling" > /dev/null 2>&1; do sleep 10; done

# validity aggregation
"$PY" - << 'PYEOF' >> $LOG 2>&1
import json, sys, os
res = '/Users/sonder/dageno-modelbench/research/kld-wave42'
problems = []
try:
    leg0 = json.load(open(res + '/leg0_selfcheck.json'))
    ov = leg0.get('overall', {})
    if ov.get('kld', 1) > 1e-9 or ov.get('top1_agree', 0) < 1.0:
        problems.append('leg0 self-check nonzero drift: kld=%s top1=%s — SCORE channel invalid' % (ov.get('kld'), ov.get('top1_agree')))
except Exception as e:
    problems.append('leg0 parse: %s' % e)
try:
    leg1 = json.load(open(res + '/leg1_sq10_vs_bf16.json'))
    ov = leg1.get('overall', {})
    cov = ov.get('coverage', {})
    print('leg1 overall kld=%.6g top1=%.4f top5=%.4f tv=%.6g' % (ov.get('kld', 0), ov.get('top1_agree', 0), ov.get('top5_agree', 0), ov.get('tv', 0)))
    print('leg1 coverage: teacher_mean=%.6f student_mean=%.6f imputed=%.6g' % (cov.get('teacher_mean', 0), cov.get('student_mean', 0), cov.get('imputed_mass_mean', 0)))
    trunc = ov.get('truncation', {})
    print('leg1 truncation: mass_corr_absmax=%.3g kld_mass_corrected=%.6g' % (trunc.get('mass_corr_absmax', 0), trunc.get('kld_mass_corrected', 0)))
    for d, dr in sorted((leg1.get('by_domain') or {}).items()):
        print('  domain %-13s kld=%.6g top1=%.4f n=%d' % (d, dr.get('kld', 0), dr.get('top1_agree', 0), dr.get('n_tokens', 0)))
    if not ov.get('n_tokens'):
        problems.append('leg1 zero tokens — vacuous')
except Exception as e:
    problems.append('leg1 parse: %s' % e)
try:
    leg2 = json.load(open(res + '/leg2_anchor_k1024.json'))
    ov2 = leg2.get('overall', {})
    print('leg2 anchor k1024: kld=%.6g coverage_student_mean=%.8f' % (ov2.get('kld', 0), (ov2.get('coverage') or {}).get('student_mean', 0)))
except Exception as e:
    problems.append('leg2 parse: %s' % e)
for p in problems:
    print('INVALID:', p)
sys.exit(1 if problems else 0)
PYEOF
if [ $? -eq 0 ] && [ -s $RES/leg1_sq10_vs_bf16.json ]; then
  echo done > /tmp/gpu_queue66_done
else
  echo done > /tmp/gpu_queue66_done.invalid
fi
echo "GPU QUEUE66 ALL DONE"
