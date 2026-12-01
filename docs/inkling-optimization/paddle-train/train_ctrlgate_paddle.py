"""ctrlgate per-pass-bias training — PaddlePaddle port of train_ctrlgate_cloud.py.

Same protocol: additive per-pass biases on the model's own message-gate logits,
2-rollout last-KV swap, CE on next-token gold, AdamW on the bias bank only.

Differences from the torch original (documented, deliberate):
  - prefill-only forward; no HF cache object. KV capture/substitution uses the
    same virtual-layer-id numbering.
  - conv-state substitution is NOT wired (see paddle-port-report.md): in prefill
    the torch trainer's conv-swap replaces each conv's input by a (kernel-1)
    wide stored window, dropping the fresh left context for every position > 0.
    The KV swap carries the protocol's effect; use --gate-only for the clean
    ablation identical to the original.
  - fp32 master weights with fp16/bf16 autocast is NOT implemented; the model
    runs in float32 by default. On V100 use --dtype float16 (params cast once).

Usage (AI Studio):
  python train_ctrlgate_paddle.py --checkpoint /home/aistudio/work/hf-bf16/model.safetensors \
      --data /home/aistudio/work/train.jsonl --steps 1500 --dtype float16
"""
import argparse
import functools
import json
import time
import os

import numpy as np
print = functools.partial(print, flush=True)  # stream logs through nohup
import paddle
import paddle.nn.functional as F

import paddle_inkling as pi
from load_real import load_real_checkpoint


def log(*a):
    print(*a, flush=True)


def real_config():
    """Inkling-2-Mini text config (from hf-orig/config.json text_config)."""
    n_layers = 24
    return dict(
        hidden_size=2304, num_hidden_layers=n_layers, vocab_size=201024,
        unpadded_vocab_size=200058,
        num_attention_heads=24, num_key_value_heads=8, head_dim=128,
        swa_num_attention_heads=24, swa_num_key_value_heads=8, swa_head_dim=128,
        sliding_window_size=1024, d_rel=16, rel_extent=1024,
        log_scaling_n_floor=8192, log_scaling_alpha=0.1,
        layer_types=['hybrid' if (i + 1) % 6 == 0 else 'hybrid_sliding'
                     for i in range(n_layers)],
        rms_norm_eps=1e-6, conv_kernel_size=4,
        moe_intermediate_size=1152, n_routed_experts=128, num_experts_per_tok=8,
        route_scale=8.0,
        qk_l2_clip_threshold=22.627416997969522, rel_l2_clip_threshold=8.0,
        n_layers_per_attn_res_block=6,
        mlp_gate_softcap=4.0, mlp_up_softcap=25.0, final_logit_softcapping=30.0,
        loop_layer_index_start=6, loop_layer_index_end=18,
        loop_num_passes=3, loop_gate_rank=64,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default=None, help='bf16 model.safetensors path')
    ap.add_argument('--data', default=None, help='jsonl with {"text": ...} per line')
    ap.add_argument('--tokenizer', default=None, help='tokenizer.json dir (default: checkpoint dir)')
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--seq-len', type=int, default=512)
    ap.add_argument('--batchsize', type=int, default=4)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--eval-every', type=int, default=50)
    ap.add_argument('--out', default='ctrlgate_adapter.pdparams')
    ap.add_argument('--dtype', default='float16', choices=['float32', 'float16', 'bfloat16'])
    ap.add_argument('--kv-prob', type=float, default=1.0)
    ap.add_argument('--gate-only', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='tiny random-config dry run, no checkpoint')
    args = ap.parse_args()

    if not args.smoke and (not args.checkpoint or not args.data):
        ap.error('--checkpoint and --data are required unless --smoke')
    if args.dtype == 'bfloat16':
        # numpy has no bfloat16: the memmap/dequant staging pipeline (STReader,
        # expert dequant) physically cannot produce bf16 arrays. fp16 storage is
        # strictly more precise in mantissa and CUDA-native; use it instead.
        log('NOTE: bfloat16 requested but numpy cannot stage bf16 — using float16 storage')
        args.dtype = 'float16'
    devs = paddle.device.get_available_device()
    gpu_dev = next((d for d in (devs if isinstance(devs, list) else [devs]) if 'gpu' in str(d)), None)
    if gpu_dev:
        paddle.set_device(gpu_dev)
        log('device:', gpu_dev)
    else:
        paddle.set_device('cpu')
        log('device: cpu')
    t0 = time.time()
    cfg = pi.default_tiny_config() if args.smoke else real_config()
    # see gpu_smoke.py: model.to() does not recast explicitly-fp32 create_parameter
    # tensors; create under the target default dtype instead.
    paddle.set_default_dtype(args.dtype)
    model = pi.InklingTextModel(cfg)
    if not args.smoke:
        log('loading checkpoint...')
        report = load_real_checkpoint(model, args.checkpoint, cfg, dtype=args.dtype)
        if report['mismatched']:
            log('FATAL shape mismatches:', report['mismatched'][:5])
            return 1
        if report['missing']:
            log('WARNING unloaded params:', report['missing'][:10])
        if report['unexpected']:
            log('WARNING unexpected keys:', report['unexpected'][:10])
    for p in model.parameters():
        p.stop_gradient = True
    log(f'model ready in {time.time() - t0:.0f}s dtype={args.dtype}')

    nloop = cfg['loop_layer_index_end'] - cfg['loop_layer_index_start']
    bank = pi.PassBiasBank(nloop, cfg['loop_num_passes'], cfg['hidden_size'])
    opt = paddle.optimizer.AdamW(learning_rate=args.lr, parameters=[bank.bias])
    start_step = 0
    if args.resume and os.path.exists(args.out + '.ckpt'):
        ck = paddle.load(args.out + '.ckpt')
        bank.bias.set_value(ck['pass_bias'])
        start_step = ck['step']
        log(f'resumed from step {start_step}')

    if args.smoke:
        samples = [list(np.random.randint(0, cfg['unpadded_vocab_size'], size=40))
                   for _ in range(32)]
        eos = 0
    else:
        texts = []
        with open(args.data) as f:
            for line in f:
                try:
                    texts.append(json.loads(line)['text'])
                except Exception:
                    texts.append(line.strip())
        log(f'{len(texts)} texts')
        from tokenizers import Tokenizer
        import os
        tokdir = args.tokenizer or os.path.dirname(args.checkpoint)
        tk = Tokenizer.from_file(os.path.join(tokdir, 'tokenizer.json'))
        eos = 200006
        samples = []
        for t in texts:
            ids = tk.encode(t).ids[:args.seq_len + 1]
            if len(ids) > 33:
                samples.append(ids)
            if len(samples) >= args.batchsize * 200:
                break
        log(f'{len(samples)} samples')

    L = cfg['num_hidden_layers']
    ls = cfg['loop_layer_index_start']
    npass = cfg['loop_num_passes']
    last_ids = set(range(L + (npass - 2) * nloop, L + (npass - 1) * nloop))

    rng = np.random.default_rng(0)
    tlosses = []
    log('training...')
    for step in range(start_step, args.steps):
        bi = rng.integers(0, len(samples), args.batchsize)
        maxlen = max(len(samples[i]) for i in bi)
        ids = np.full((args.batchsize, maxlen), eos, dtype='int64')
        for j, i in enumerate(bi):
            ids[j, :len(samples[i])] = samples[i]
        ids = paddle.to_tensor(ids)
        inp, gold = ids[:, :-1], ids[:, 1:]

        use_kv = (not args.gate_only) and (rng.random() < args.kv_prob)
        remap = {}
        if use_kv:
            kv_store = {}
            with paddle.no_grad():
                model(inp, kv_store=kv_store)
            stored = {k: v for k, v in kv_store.items() if k in last_ids}
            for lid, kv in stored.items():
                ll = lid - (L + (npass - 2) * nloop)
                remap[ls + ll] = kv
                remap[L + ll] = kv
                remap[lid] = kv

        logits = model(inp, kv_subst=remap if use_kv else None, bias_bank=bank)
        loss = F.cross_entropy(
            logits.reshape([-1, logits.shape[-1]]).astype('float32'),
            gold.reshape([-1]), ignore_index=eos, reduction='mean')
        loss.backward()
        opt.step()
        opt.clear_grad()
        tlosses.append(float(loss))
        if step % args.eval_every == 0:
            recent = tlosses[-args.eval_every:]
            bmax = float(bank.bias.abs().max())
            log(f'step {step}: loss {np.mean(recent):.4f} |bias|max {bmax:.4f} '
                f'kv={"on" if use_kv else "off"}')
        if (step + 1) % 100 == 0:
            paddle.save({'pass_bias': bank.bias.numpy(), 'step': step + 1,
                         'config': {k: cfg[k] for k in ('loop_layer_index_start', 'loop_layer_index_end',
                                                        'loop_num_passes', 'hidden_size')}},
                        args.out + '.ckpt')
            log(f'checkpoint saved at step {step + 1}')

    paddle.save({'pass_bias': bank.bias.numpy(),
                 'config': {k: cfg[k] for k in ('loop_layer_index_start', 'loop_layer_index_end',
                                                'loop_num_passes', 'hidden_size')}},
                args.out)
    log(f'saved {args.out}; wall {(time.time() - t0) / 60:.0f} min')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
