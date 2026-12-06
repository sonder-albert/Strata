#!/bin/bash
# Chain watcher: 84 after ruler4k; 85 after 84 outputs; 86 after 85 output.
# File-output evidence, idempotent markers. screen -dmS cbchain.
M84=/tmp/cb_activation_fired.marker
M85=/tmp/bfcl_gencap_fired.marker
M86=/tmp/copyprop_fired.marker
fire() { cp "/tmp/eval_dropdir/hold/$1" "/tmp/eval_dropdir/$1"; touch "$2"; echo "$(date '+%F %T') fired $1" >> /tmp/cb_activation_chain.log; }
while true; do
  if [ ! -f "$M84" ]; then
    [ -s /tmp/ruler4k_run10-step16.json ] && fire 84-cb-activation.json "$M84"
  elif [ ! -f "$M85" ]; then
    if [ -s /tmp/cbact_passcomposer.json ] && [ -s /tmp/cbact_batchprefill.json ] && [ -s /tmp/cbact_prefixcache.json ]; then
      fire 85-bfcl-gencap.json "$M85"
    fi
  elif [ ! -f "$M86" ]; then
    [ -s /tmp/bfcl_gen1024_run10-step16.json ] && fire 86-copyprop-activation.json "$M86"
  else
    exit 0
  fi
  sleep 300
done
