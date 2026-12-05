"""Parity test: paddle InklingTextModel vs transformers torch reference, tiny random config.

Run with the venv that has both torch 2.x CPU and paddlepaddle CPU:
  /tmp/paddleport-venv/bin/python test_parity.py
"""
import numpy as np
import torch
import paddle

torch.manual_seed(0)
np.random.seed(0)
paddle.seed(0)

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

import paddle_inkling as pi
from convert_weights import load_into_paddle

LAYER_TYPES = ['hybrid_sliding', 'hybrid_sliding', 'hybrid',
               'hybrid_sliding', 'hybrid_sliding', 'hybrid']

tcfg = Inkling2LoopTextConfig(
    hidden_size=64, num_hidden_layers=6, vocab_size=256, unpadded_vocab_size=250,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
    sliding_window_size=8, d_rel=4, rel_extent=8,
    layer_types=LAYER_TYPES,
    conv_kernel_size=4, moe_intermediate_size=32, n_routed_experts=8, num_experts_per_tok=2,
    n_layers_per_attn_res_block=2, loop_layer_index_start=2, loop_layer_index_end=4,
    loop_num_passes=3, loop_gate_rank=16,
)
tcfg._attn_implementation = 'eager'
torch_model = Inkling2LoopForCausalLM(tcfg).eval()

pcfg = pi.default_tiny_config()
pcfg['layer_types'] = LAYER_TYPES
paddle_model = pi.InklingTextModel(pcfg)

# --- convert weights
sd = torch_model.state_dict()
report = load_into_paddle(paddle_model, sd)
print('missing-in-convert (unloaded paddle params):', report['missing'][:6], '...' if len(report['missing']) > 6 else '')
print('mismatched:', report['mismatched'][:6])
print('unexpected (torch keys without paddle target):', report['unexpected'][:6], '...' if len(report['unexpected']) > 6 else '')
if report['mismatched']:
    raise SystemExit('shape mismatch — fix converter first')

# --- forward parity
B, T = 2, 12
rng = np.random.default_rng(1)
ids = rng.integers(0, 250, size=(B, T)).astype('int64')

with torch.no_grad():
    out_t = torch_model(input_ids=torch.tensor(ids), use_cache=False)
logits_t = out_t.logits.float().numpy()

ids_p = paddle.to_tensor(ids)
logits_p = paddle_model(ids_p).astype('float32').numpy()

print('torch logits shape', logits_t.shape, 'paddle', logits_p.shape)
diff = np.abs(logits_t - logits_p)
rel = diff.max() / (np.abs(logits_t).max() + 1e-9)
print(f'max abs diff: {diff.max():.3e}  max rel: {rel:.3e}  mean abs diff: {diff.mean():.3e}')
ok = diff.max() < 1e-3
print('PARITY:', 'PASS' if ok else 'FAIL')
