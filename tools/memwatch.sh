#!/bin/zsh
# memwatch v4 (2026-12-02): freeze-guard on memory_pressure free-percentage ONLY.
# v1 RSS-only missed wired blowups; v2 vm_stat-free false-positived (macOS file
# cache drives "Pages free" to ~50MB during ANY big load); v3 comp_mb ceiling
# still fired inside 12s on leg launch. v4: memory_pressure pct is the real
# pressure signal (71% idle / 44% one model loaded); 09:02 freeze had pct in
# low single digits. Trigger requires pct < 5% for 3 consecutive 5s samples.
LOG=~/dageno-modelbench/memwatch.log
CEIL_KB=$((18*1024*1024))
PCT_FLOOR=5
STREAK_NEED=3
streak=0
while true; do
  ps -axo pid,rss,comm | awk -v ceil=$CEIL_KB 'NR>1 && $2>ceil {print $1, $2, $3}' | while read pid rss comm; do
    case "$comm" in
      *python*|*strata-inkling*|*torch*)
        echo "$(date '+%F %T') KILL pid=$pid rss_gib=$((rss/1048576)) comm=$comm" >> "$LOG"
        kill -TERM $pid 2>/dev/null; sleep 3; kill -KILL $pid 2>/dev/null
        ;;
    esac
  done
  pct=$(memory_pressure 2>/dev/null | awk '/free percentage/{gsub("%","",$NF); print $NF}')
  if [ -n "$pct" ] && [ "$pct" -lt "$PCT_FLOOR" ]; then
    streak=$((streak+1))
  else
    streak=0
  fi
  if [ "$streak" -ge "$STREAK_NEED" ]; then
    ps -axo pid,comm | awk '$2 ~ /strata-inkling|gsm8k_eval|mc_eval|lb_fullbench/ {print $1, $2}' | while read pid comm; do
      echo "$(date '+%F %T') FREEZE-GUARD kill pid=$pid comm=$comm pct=$pct streak=$streak" >> "$LOG"
      kill -TERM $pid 2>/dev/null; sleep 3; kill -KILL $pid 2>/dev/null
    done
    streak=0
  fi
  sleep 5
done
