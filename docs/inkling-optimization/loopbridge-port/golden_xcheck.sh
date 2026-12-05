#!/bin/zsh
# Compare Metal engine LoopBridge output vs transformers CPU golden reference.
# Run after full bench completes. Uses identical prompt + greedy decode.
cd ~/dageno-modelbench
ADAPTER=/Users/sonder/dageno-modelbench/research/loopbridge-port/adapter-3x2-v2-48m/loopbridge_adapter.safetensors
PY=/opt/anaconda3/envs/pytorch_venv/bin/python
EXE=~/dageno-modelbench/strata-fork/engine/build/inkling-mac/src/inkling2/strata-inkling

# prompt ids from the golden meta (verified: [371,151451,149879,151194,149884])
TOK=$($PY -c "
import json
g = json.load(open('/Users/sonder/Documents/ChatGPT/inkling 2 mini魔改/research/loopbridge-port/golden-tokens.json'))
print(','.join(map(str, g['meta']['prompt_ids'])))
" 2>/dev/null)
echo "prompt tokens: $TOK" > /tmp/golden_xcheck.log

# native 3/3 arm
( echo "GENERATE r0 15 $TOK"; sleep 30; echo "QUIT" ) | \
  $EXE --serve --native ~/dageno-modelbench/sq10.strata --draft off --parallel 1 --max-context 2048 \
  > /tmp/xcheck_native33.out 2>/dev/null
grep '^T r0' /tmp/xcheck_native33.out | awk '{print $3}' | tr '\n' ' ' > /tmp/xcheck_native33.toks

# loopbridge 3/2 arm
( echo "GENERATE r0 15 $TOK"; sleep 30; echo "QUIT" ) | \
  env INK_DECODE_PASSES=2 INK_LOOPBRIDGE=$ADAPTER \
  $EXE --serve --native ~/dageno-modelbench/sq10.strata --draft off --parallel 1 --max-context 2048 \
  > /tmp/xcheck_lb32.out 2>/dev/null
grep '^T r0' /tmp/xcheck_lb32.out | awk '{print $3}' | tr '\n' ' ' > /tmp/xcheck_lb32.toks

# compare with golden reference (real key names: runs.native_3_3 / runs.loopbridge_3_2)
$PY /dev/stdin <<'PYEOF' | tee -a /tmp/golden_xcheck.log
import json, sys

def read_metal(path):
    txt = open(path).read().strip().split()
    return [int(x) for x in txt if x]

g = json.load(open('/Users/sonder/Documents/ChatGPT/inkling 2 mini魔改/research/loopbridge-port/golden-tokens.json'))
gold33 = [e['token_id'] for e in g['runs']['native_3_3']]
goldlb = [e['token_id'] for e in g['runs']['loopbridge_3_2']]
meta33 = read_metal('/tmp/xcheck_native33.toks')
metlb  = read_metal('/tmp/xcheck_lb32.toks')

def cmp(name, golden, metal):
    n = min(len(golden), len(metal))
    if n == 0:
        print(f'{name}: NO METAL TOKENS captured — engine run failed')
        return False
    matches = sum(1 for i in range(n) if golden[i] == metal[i])
    div = next((i for i in range(n) if golden[i] != metal[i]), None)
    print(f'{name}: {matches}/{n} positions match (len gold={len(golden)} metal={len(metal)})')
    print(f'  golden: {golden[:n]}')
    print(f'  metal:  {metal[:n]}')
    if div is not None:
        print(f'  first divergence at pos {div}: gold={golden[div]} metal={metal[div]}')
    return div is None or div >= 3

ok33 = cmp('native33', gold33, meta33)
oklb = cmp('lb32', goldlb, metlb)
print()
print('VERDICT NOTES: fp32-transformers-CPU vs SQ10-Metal is NOT expected to be bitwise —')
print('quantization alone perturbs logits. Meaningful bars:')
print('  native33: high agreement expected (same weights); first-3-token match minimum')
print('  lb32: divergence at pos>=3 consistent with probe observation (pos5 in golden itself)')
print(f'native33 soft-pass: {ok33} | lb32 soft-pass: {oklb}')
print(f'XC-VERDICT: {"PASS" if ok33 and oklb else "REVIEW"}')
PYEOF
echo done > /tmp/golden_xcheck_done
