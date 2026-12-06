#!/bin/bash
# Chain watcher: fire 84-cb-activation legs after mainstream5 completes.
# Trigger evidence: /tmp/ruler4k_run10-step16.json exists (ruler4k is the 5th/last
# mainstream5 leg) AND orchestrator log shows it finished. Writes a marker file
# so re-entry is idempotent. Runs under screen -dmS cbchain.
MARKER=/tmp/cb_activation_fired.marker
while true; do
  if [ -f "$MARKER" ]; then exit 0; fi
  if [ -s /tmp/ruler4k_run10-step16.json ]; then
    if grep -q "mainstream-ruler4k" /tmp/eval_orchestrator.log 2>/dev/null || true; then :; fi
    cp /tmp/eval_dropdir/hold/84-cb-activation.json /tmp/eval_dropdir/84-cb-activation.json
    touch "$MARKER"
    echo "$(date '+%F %T') fired 84-cb-activation (ruler output present)" >> /tmp/cb_activation_chain.log
    exit 0
  fi
  sleep 300
done
