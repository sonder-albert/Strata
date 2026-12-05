#!/bin/zsh
# throttle v2 (2026-12-02): PAUSE-dont-KILL guard for heavy CPU/IO background jobs.
# v1 failed: PAUSE_PCT=18 was far too late -- by 18% free the compressor is already
# saturated and swap is thrashing; machine beachballs before the guard ever fires
# (throttle.log shows zero PAUSE events during the 13:10+ freeze incidents).
# v2: pause EARLY (free<40%), resume late (>55% x3 samples), fast 2s polling,
# plus a hard RSS ceiling per worker.
LOG=~/dageno-modelbench/throttle.log
PAUSE_PCT=40
RESUME_PCT=55
RESUME_STREAK=3
RSS_CAP_MB=8000
streak=0
stopped_file=/tmp/throttle_stopped_pids
: > "$stopped_file"

echo "$(date '+%F %T') throttle v2 start pause<$PAUSE_PCT resume>$RESUME_PCT rsscap=${RSS_CAP_MB}MB" >> "$LOG"

while true; do
  pct=$(memory_pressure 2>/dev/null | awk '/free percentage/{gsub("%","",$NF); print $NF}')
  [ -z "$pct" ] && pct=100

  # collect heavy workers: merge/pack python jobs
  workers=$(ps -axo pid,stat,rss,command | awk '/merge_adapter|pack_unbound/ && !/awk/ {print $1, $2, $3}')

  pause_now=0
  [ "$pct" -lt "$PAUSE_PCT" ] && pause_now=1

  echo "$workers" | while read pid stat rss; do
    [ -z "$pid" ] && continue
    case "$stat" in T*) continue ;; esac
    over_rss=0
    [ -n "$rss" ] && [ "$rss" -gt $((RSS_CAP_MB*1024)) ] && over_rss=1
    if [ "$pause_now" -eq 1 ] || [ "$over_rss" -eq 1 ]; then
      if ! grep -q "^$pid\$" "$stopped_file" 2>/dev/null; then
        echo "$(date '+%F %T') PAUSE pid=$pid pct=$pct rss_kb=$rss over_rss=$over_rss" >> "$LOG"
        kill -STOP "$pid" 2>/dev/null && echo "$pid" >> "$stopped_file"
      fi
    fi
  done

  if [ "$pct" -lt "$PAUSE_PCT" ]; then
    streak=0
  elif [ "$pct" -gt "$RESUME_PCT" ]; then
    if [ -s "$stopped_file" ]; then
      streak=$((streak+1))
      if [ "$streak" -ge "$RESUME_STREAK" ]; then
        while read pid; do
          if kill -0 "$pid" 2>/dev/null; then
            # only resume if not over rss cap
            rss=$(ps -o rss= -p "$pid" 2>/dev/null | tr -d ' ')
            if [ -n "$rss" ] && [ "$rss" -le $((RSS_CAP_MB*1024)) ]; then
              echo "$(date '+%F %T') RESUME pid=$pid pct=$pct rss_kb=$rss" >> "$LOG"
              kill -CONT "$pid" 2>/dev/null
            else
              echo "$(date '+%F %T') RESUME pid=$pid pct=$pct (over-cap resume anyway)" >> "$LOG"
              kill -CONT "$pid" 2>/dev/null
            fi
          fi
        done < "$stopped_file"
        : > "$stopped_file"
        streak=0
      fi
    else
      streak=0
    fi
  else
    streak=0
  fi
  sleep 2
done
