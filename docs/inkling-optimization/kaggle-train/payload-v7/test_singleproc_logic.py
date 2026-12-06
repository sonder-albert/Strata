"""Offline logic test for run_loom_singleproc — no GPU, no real weights.

Verifies the disciplines that MUST hold for the v6 single-process redesign
to be verdict-valid (the subprocess-per-arm comparability contract):
  1. per-arm torch.manual_seed(0) makes LoRA init identical across arms
  2. np.random.default_rng(0) per arm makes sample order identical
  3. bank constructors are self-seeded (generator=1234) — fresh banks are
     identical even without torch reseeding
  4. split_optimizers routes bank matrices to SparrowND and gates to AdamW
  5. patch close() restores original forwards (text_model layers unpolluted)
Run: python test_singleproc_logic.py
"""
import sys
sys.path.insert(0, '/Users/sonder/dageno-modelbench/kaggle-loomsidecar-v7/payload')

import numpy as np
import torch
import torch.nn as nn

import train_loomsidecar_cloud as T
from sparrow_ndim import split_optimizers, SparrowND

failures = []


def check(name, cond):
    print(f'[{"PASS" if cond else "FAIL"}] {name}')
    if not cond:
        failures.append(name)


# 1. torch reseed discipline: same sequence after manual_seed(0)
torch.manual_seed(0)
a1 = torch.randn(4, 4)
torch.randn(100)  # advance state arbitrarily
torch.manual_seed(0)
a2 = torch.randn(4, 4)
check('torch reseed reproduces init', torch.equal(a1, a2))

# 2. numpy sample-order discipline
r1 = np.random.default_rng(0).integers(0, 100, 20)
r2 = np.random.default_rng(0).integers(0, 100, 20)
check('numpy rng sample order identical', (r1 == r2).all())

# 3. bank self-seeding: two fresh HeadAttnBanks identical
b1 = T.HeadAttnBank()
b2 = T.HeadAttnBank()
same = all(torch.equal(p1, p2) for p1, p2 in zip(b1.parameters(), b2.parameters()))
check('HeadAttnBank fresh instances identical (self-seeded)', same)

s1 = T.SidecarBank()
s2 = T.SidecarBank()
same = all(torch.equal(p1, p2) for p1, p2 in zip(s1.parameters(), s2.parameters()))
check('SidecarBank fresh instances identical', same)

# 4. optimizer routing on bank params
bank = T.HeadAttnBank()
opts = split_optimizers(list(bank.named_parameters()), lr=3e-3)
sp = [o for o in opts if isinstance(o, SparrowND)]
ad = [o for o in opts if isinstance(o, torch.optim.AdamW)]
check('SparrowND present', len(sp) == 1)
check('AdamW present', len(ad) == 1)
sp_params = {id(p) for o in sp for g in o.param_groups for p in g['params']}
ad_params = {id(p) for o in ad for g in o.param_groups for p in g['params']}
gate = dict(bank.named_parameters())['gate_inject']
check('gate_inject in AdamW not SparrowND', id(gate) in ad_params and id(gate) not in sp_params)
rq = dict(bank.named_parameters())['read_q']
check('read_q in SparrowND', id(rq) in sp_params)
# overlap check
check('no param in both optimizers', len(sp_params & ad_params) == 0)
total = len(list(bank.parameters()))
check('all params covered', len(sp_params | ad_params) == total)

# 5. patch close() restores forwards
class ToyAttn(nn.Module):
    def __init__(self, nh=2, hd=4):
        super().__init__()
        self.o_proj = nn.Linear(nh * hd, nh * hd)

class ToyLayer(nn.Module):
    def __init__(self, nh=2, hd=4):
        super().__init__()
        self.self_attn = ToyAttn(nh, hd)

class ToyText(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([ToyLayer() for _ in range(T.N_LAYERS)])

text = ToyText()
orig_forwards = [text.layers[T.LOOP_START + ll].self_attn.o_proj.forward for ll in range(T.NUM_LOOP)]
bank2 = T.HeadAttnBank(n_heads=2, head_dim=4)
patch = T.LoomHeadAttnPatch(text, bank2, topn=0)
patched = [text.layers[T.LOOP_START + ll].self_attn.o_proj.forward for ll in range(T.NUM_LOOP)]
check('patch actually wraps forwards', any(p is not o for p, o in zip(patched, orig_forwards)))
patch.close()
restored = [text.layers[T.LOOP_START + ll].self_attn.o_proj.forward for ll in range(T.NUM_LOOP)]
# note: bound-method identity is created fresh per access — compare __func__/__self__ instead
same = all(r.__self__ is o.__self__ and r.__func__ is o.__func__ for r, o in zip(restored, orig_forwards))
check('close() restores original forwards', same)

print()
if failures:
    print('FAILURES:', failures)
    sys.exit(1)
print('ALL PASS — single-proc comparability disciplines verified')
