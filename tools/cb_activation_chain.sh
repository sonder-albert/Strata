#!/bin/bash
# Chain watcher: fire 84-cb-activation after mainstream5 completes, then 85-bfcl-gencap
# after the 84 legs land. File-output evidence, idempotent markers. screen -dmS cbchain.
M84=/tmp/cb_activation_fired.marker
M85=/tmp/bfcl_gencap_fired.marker
while true; do
  if [ ! -f "$M84" ]; then
    if [ -s /tmp/ruler4k_run10-step16.json ]; then
      cp /tmp/eval_dropdir/hold/84-cb-activation.json /tmp/eval_dropdir/84-cb-activation.json
      touch "$M84"
      echo "$(date '+%F %T') fired 84-cb-activation (ruler4k output present)" >> /tmp/cb_activation_chain.log
    fi
  elif [ ! -f "$M85" ]; then
    # all three 84 outputs present => 84 group finished
    if [ -s /tmp/cbact_passcomposer.json ] && [ -s /tmp/cbact_batchprefill.json ] && [ -s /tmp/cbact_prefixcache.json ]; then
      cp /tmp/eval_dropdir/hold/85-bfcl-gencap.json /tmp/eval_dropdir/85-bfcl-gencap.json
      touch "$M85"
      echo "$(date '+%F %T') fired 85-bfcl-gencap (cb-activation outputs present)" >> /tmp/cb_activation_chain.log
      exit 0
    fi
  else
    exit 0
  fi
  sleep 300
done
