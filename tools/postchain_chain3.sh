#!/bin/bash
# chain-3: post-megakernel tail of the eval chain.
# chain2 (zsloomchain) fires 88 and exits; this watcher fires 92-sf4check
# after megakernel A/B completes, then validates the A/B actually ran
# (vacuity gate: tokens diff must exist in the log).
# screen -dmS chain3 bash ~/dageno-modelbench/strata-fork/tools/postchain_chain3.sh
M92=/tmp/sf4check_fired.marker
while true; do
  if [ -f "$M92" ]; then exit 0; fi
  # megakernel A/B complete = token diff section emitted in run log
  if grep -q 'TOKENS IDENTICAL\|differ' /tmp/megakernel_ab_run.log 2>/dev/null \
     && [ -f /tmp/megakernel_ab/tokens_fused.txt ]; then
    cp /tmp/eval_dropdir/hold/92-sf4check-validation.json /tmp/eval_dropdir/92-sf4check-validation.json
    touch "$M92"
    echo "$(date '+%F %T') fired 92-sf4check-validation" >> /tmp/cb_activation_chain.log
    exit 0
  fi
  sleep 300
done
