"""Engram graft adapter training — PaddlePaddle port.

Protocol mirrors train_engram_cloud.py (torch):
  - backbone frozen, injection after layer 3 (pre-loop region)
  - next-token CE through the frozen downstream (real autograd)
  - Sparrow for 2-D adapter matrices (lr 3e-3), AdamW for vectors/scalars (lr 3e-4)
  - checkpoint every 20 steps (atomic write) with full optimizer-resumable state
  - acceptance: loss descends from ~6.5 toward <5.5 over 2000 steps; |params|max leaves zero

Differences from ctrlgate trainer (documented):
  - no KV-swap curriculum — engram graft is a plain injection training
  - embed construction (donor-token alignment) is numpy-side per sample, cached
    between steps (samples are reused; aligned embeds don't depend on training state)
"""
import argparse
import functools
import json
import os
import time

import numpy as np
print = functools.partial(print, flush=True)
import paddle
import paddle.nn.functional as F

import paddle_inkling as pi
from load_real import load_real_checkpoint
from engram_adapter_paddle import EngramAdapter, SparrowPaddle
from engram_tables import EngramTablesFp16, aligned_emb

INSERT_AFTER = 3


def log(*a):
    print(*a, flush=True)


def real_config():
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


def save_checkpoint(path, adapter, step, loss, mean20, sparrow=None, adamw=None):
    tmp = path + '.tmp'
    state = {k: v.numpy() for k, v in adapter.named_parameters()}
    if sparrow is not None:
        state['_sparrow'] = sparrow.state_dict()
    if adamw is not None:
        state['_adamw'] = {k: (v.numpy() if hasattr(v, 'numpy') else v)
                           for k, v in adamw.state_dict().items()}
    state['_step'] = np.int64(step)
    state['_loss'] = np.float32(loss)
    state['_mean20'] = np.float32(mean20)
    paddle.save(state, tmp)
    os.replace(tmp, path)
    json.dump({'step': step, 'loss': loss, 'mean20': mean20, 'time': time.time()},
              open(path + '.state.json', 'w'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default=None, help='bf16/fp16 model.safetensors path')
    ap.add_argument('--data', default=None)
    ap.add_argument('--tables', default=None, help='fp16 tables dir')
    ap.add_argument('--hy4-tokenizer', default=None)
    ap.add_argument('--id2cid', default=None, help='hy4_id2cid.npy path')
    ap.add_argument('--tokenizer', default=None)
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--seq-len', type=int, default=512)
    ap.add_argument('--batchsize', type=int, default=4)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--seed-layer', type=int, default=2)
    ap.add_argument('--eval-every', type=int, default=20)
    ap.add_argument('--out', default='engram_adapter.pdparams')
    ap.add_argument('--dtype', default='float16', choices=['float32', 'float16', 'bfloat16'])
    ap.add_argument('--smoke', action='store_true', help='tiny random-config CPU dry run')
    ap.add_argument('--no-recompute', action='store_true', help='disable activation recompute (memory-heavy)')
    args = ap.parse_args()

    if not args.smoke and not all([args.checkpoint, args.data, args.tables, args.hy4_tokenizer, args.id2cid]):
        ap.error('--checkpoint/--data/--tables/--hy4-tokenizer/--id2cid required unless --smoke')
    if args.dtype == 'bfloat16':
        log('NOTE: numpy cannot stage bf16 - using float16 storage')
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
    for p in model.parameters():
        p.stop_gradient = True
    log(f'model ready in {time.time() - t0:.0f}s dtype={args.dtype}')

    adapter = EngramAdapter(cfg['hidden_size'], 1536)
    mat_params = [p for p in adapter.parameters() if len(p.shape) == 2]
    vec_params = [p for p in adapter.parameters() if len(p.shape) < 2]
    sparrow = SparrowPaddle(mat_params, lr=args.lr)
    adamw = paddle.optimizer.AdamW(learning_rate=args.lr * 0.1, parameters=vec_params)

    start_step = 0
    if os.path.exists(args.out):
        try:
            state = paddle.load(args.out)
            step0 = int(state.pop('_step'))
            state.pop('_loss'); state.pop('_mean20')
            sp_state = state.pop('_sparrow', None)
            aw_state = state.pop('_adamw', None)
            for k, v in adapter.named_parameters():
                if k in state:
                    v.set_value(state[k])
            if sp_state is not None:
                sparrow.load_state_dict(sp_state)
            if aw_state is not None:
                adamw.set_state_dict(aw_state)
            start_step = step0
            log(f'resumed from step {start_step} (optimizer state restored)')
        except Exception as e:
            log(f'resume failed ({e}); fresh start')

    # ---- data + engram embeds ----
    if args.smoke:
        eos = 0
        samples = [(list(np.random.randint(0, cfg['unpadded_vocab_size'], size=40)),
                    np.random.randn(40, 1536).astype(np.float32) * 0.02)
                   for _ in range(32)]
    else:
        texts = []
        with open(args.data) as f:
            for line in f:
                try:
                    texts.append(json.loads(line)['text'])
                except Exception:
                    texts.append(line.strip())
        log(f'{len(texts)} texts')
        tables = EngramTablesFp16(args.tables)
        tables.bind_multipliers(args.seed_layer)
        id2cid = np.load(args.id2cid)
        from tokenizers import Tokenizer
        inkt = Tokenizer.from_file(args.tokenizer or os.path.join(os.path.dirname(args.checkpoint), 'tokenizer.json'))
        hy4t = Tokenizer.from_file(args.hy4_tokenizer)
        eos = 200006
        log('tokenizing + aligning embeds...')
        samples = []
        for t in texts:
            ids = inkt.encode(t).ids[:args.seq_len + 1]
            if len(ids) < 33:
                continue
            # donor retokenize + position alignment (same logic as torch trainer)
            eh = hy4t.encode(t)
            cids = id2cid[np.array(eh.ids, dtype=np.int64)]
            # alignment by character offsets: use simple end-position matching
            # (inkling python tokenizer lacks offset mapping; approximate via
            # proportional position scaling — documented approximation)
            donor_len = len(eh.ids)
            pos_map = []
            for i in range(len(ids)):
                j = int(round(i * max(0, donor_len - 1) / max(1, len(ids) - 1)))
                pos_map.append(j if donor_len else -1)
            emb = aligned_emb(cids, pos_map, tables)
            samples.append((ids, emb))
            if len(samples) >= args.batchsize * 200:
                break
        log(f'{len(samples)} samples ready')

    rng = np.random.default_rng(0)
    tlosses = []
    log('training...')
    for step in range(start_step, args.steps):
        bi = rng.integers(0, len(samples), args.batchsize)
        maxlen = max(len(samples[i][0]) for i in bi)
        ids = np.full((args.batchsize, maxlen), eos, dtype='int64')
        embs = np.zeros((args.batchsize, maxlen, 1536), dtype=np.float32)
        for j, i in enumerate(bi):
            s_ids, s_emb = samples[i]
            ids[j, :len(s_ids)] = s_ids
            embs[j, :len(s_ids)] = s_emb[:len(s_ids)]
        ids = paddle.to_tensor(ids)
        emb = paddle.to_tensor(embs)
        inp, gold = ids[:, :-1], ids[:, 1:]

        logits = model(inp, engram_adapter=adapter, engram_embeds=emb[:, :-1],
                       engram_insert_after=min(INSERT_AFTER, cfg['loop_layer_index_start'] - 1),
                       use_recompute=not args.no_recompute)
        loss = F.cross_entropy(
            logits.reshape([-1, logits.shape[-1]]).astype('float32'),
            gold.reshape([-1]), ignore_index=eos, reduction='mean')
        loss.backward()
        sparrow.step()
        sparrow.clear_grad()
        adamw.step()
        adamw.clear_grad()
        tlosses.append(float(loss))
        if step % args.eval_every == 0:
            recent = tlosses[-max(1, min(args.eval_every, len(tlosses))):]
            pmax = max(float(p.abs().max()) for p in adapter.parameters())
            dt = (time.time() - t0) / max(1, step - start_step + 1)
            log(f'step {step}: loss {np.mean(recent):.4f} |param|max {pmax:.4f} {dt:.2f}s/step')
        if (step + 1) % 20 == 0:
            save_checkpoint(args.out, adapter, step + 1, float(loss), float(np.mean(tlosses[-20:])), sparrow, adamw)

    save_checkpoint(args.out, adapter, args.steps, tlosses[-1], float(np.mean(tlosses[-20:])), sparrow, adamw)
    log(f'final: loss {tlosses[0]:.3f} -> {np.mean(tlosses[-20:]):.3f}; wall {(time.time() - t0) / 60:.0f} min')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
