#!/bin/zsh
# Master watchdog (screen-survivable, reboot-resilient via LaunchAgent).
# Arms: gpu-watch -> megakernel A/B + mzk engine bench; kaggle loopgate push;
# engram fetch+eval; dspark fetch+eval. Each leg waits its own dep and exits.
cd $HOME/dageno-modelbench
LOG=/tmp/watchdog.log
say(){ echo "$(date +%m-%d\ %H:%M:%S) $1" >> $LOG; }
say "watchdog start pid $$"

# leg 1: GPU recovery -> strata A/B -> mzk engine bench
(
  while :; do
    out=$(timeout 20 /tmp/gpu_status 2>&1 | grep 'status=3' | head -1)
    [ -n "$out" ] && break; sleep 60
  done
  say "GPU up -> megakernel A/B"
  ./tools/megakernel_ab.sh > /tmp/megakernel_ab/result.txt 2>&1
  say "A/B done -> mzk engine bench"
  ./mk-venv/bin/python tools/mkengine_bench.py 128 > /tmp/mkengine_bench.log 2>&1
  say "mzk bench done"
) &

# leg 2: loopgate push when a kaggle slot frees
(
  TOKEN=$(cat ~/.kaggle/access_token)
  while :; do
    DS=$(curl -s -m 15 -H "Authorization: Bearer $TOKEN" "https://www.kaggle.com/api/v1/kernels/status?kernelSlug=inkling-dspark-distill&userName=canhun2026")
    EG=$(curl -s -m 15 -H "Authorization: Bearer $TOKEN" "https://www.kaggle.com/api/v1/kernels/status?kernelSlug=inkling-engram-graft&userName=canhun2026")
    LG=$(curl -s -m 15 -H "Authorization: Bearer $TOKEN" "https://www.kaggle.com/api/v1/kernels/status?kernelSlug=inkling-loopgate-adapt&userName=canhun2026")
    OCC=0
    [[ "$DS" == *running* || "$DS" == *queued* ]] && OCC=$((OCC+1))
    [[ "$EG" == *running* || "$EG" == *queued* ]] && OCC=$((OCC+1))
    if [[ $OCC -lt 2 && "$LG" != *running* && "$LG" != *queued* ]]; then
      /opt/anaconda3/envs/pytorch_venv/bin/python - <<PY >> $LOG 2>&1
import sys; sys.path.insert(0,'$HOME/dageno-modelbench/kaggle-rest')
from kaggle_rest import api_post
r = api_post('/api/v1/kernels/push', {'slug':'canhun2026/inkling-loopgate-adapt','title':'inkling-loopgate-adapt','newTitle':'inkling-loopgate-adapt','language':'python','kernelType':'script','text':open('$HOME/dageno-modelbench/kaggle-loopgate/kernel.py').read(),'isPrivate':True,'enableGpu':True,'enableInternet':True,'kernelExecutionType':'SAVE_AND_RUN_ALL','machineShape':'NvidiaTeslaT4'})
print('loopgate push', r.status_code, r.text[:200])
PY
      break
    fi
    [[ "$LG" == *running* ]] && { say "loopgate already running"; break; }
    sleep 120
  done
) &

# leg 3: engram adapter fetch -> local PPL eval (cpu)
(
  TOKEN=$(cat ~/.kaggle/access_token)
  while :; do
    ST=$(curl -s -m 20 -H "Authorization: Bearer $TOKEN" "https://www.kaggle.com/api/v1/kernels/status?kernelSlug=inkling-engram-graft&userName=canhun2026")
    echo "$ST" | grep -q '"status":"complete"' && break
    echo "$ST" | grep -q '"status":"error"\|"status":"failed"\|"status":"cancel' && { say "engram failed: $ST"; exit 1; }
    sleep 300
  done
  say "engram complete, fetching"
  /opt/anaconda3/envs/pytorch_venv/bin/python tools/fetch_kernel.py inkling-engram-graft >> $LOG 2>&1
  ADPT=$(find kaggle-out/inkling-engram-graft -name 'engram_adapter_seed*.pt' | head -1)
  [ -f "$ADPT" ] || { say "no engram adapter"; exit 1; }
  say "engram adapter $ADPT -> PPL eval"
  /opt/anaconda3/envs/pytorch_venv/bin/python tools/engram_eval_local.py \
    --adapter "$ADPT" --tables engram-tables-fp16 --ckpt hf-bf16 \
    --texts $HOME/dageno-modelbench/engram_heldout.jsonl --seq-len 256 --max-samples 8 \
    > /tmp/engram_eval.log 2>&1
  say "engram eval done"
) &

# leg 4: dspark mtp_ft fetch -> AFTER acceptance eval
(
  TOKEN=$(cat ~/.kaggle/access_token)
  while :; do
    ST=$(curl -s -m 20 -H "Authorization: Bearer $TOKEN" "https://www.kaggle.com/api/v1/kernels/status?kernelSlug=inkling-dspark-distill&userName=canhun2026")
    echo "$ST" | grep -q '"status":"complete"' && break
    echo "$ST" | grep -q '"status":"error"\|"status":"failed"\|"status":"cancel' && { say "dspark failed: $ST"; exit 1; }
    sleep 300
  done
  say "dspark complete, fetching"
  /opt/anaconda3/envs/pytorch_venv/bin/python tools/fetch_kernel.py inkling-dspark-distill >> $LOG 2>&1
  MTP=$(find kaggle-out/inkling-dspark-distill -name 'mtp_ft.safetensors' | head -1)
  [ -f "$MTP" ] || { say "no mtp_ft"; exit 1; }
  say "dspark mtp_ft $MTP -> after eval"
  /opt/anaconda3/envs/pytorch_venv/bin/python tools/dspark_accept_eval.py \
    --mtp "$MTP" --n-anchors 600 --batch 8 > /tmp/dspark_after_eval.log 2>&1
  say "dspark after-eval done"
) &

say "all 4 legs armed; master sleeping on children"
wait
say "watchdog: all legs finished"
