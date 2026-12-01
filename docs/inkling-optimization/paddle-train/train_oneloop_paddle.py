#!/usr/bin/env python3
"""one-loop adapter training (2611.37142 adaptation for Inkling message-passing loop).

Design entry: docs/inkling-optimization/arch-adaptation-design.md §6.
Predicts the pass-3 message inputs (a per-(layer, query) convex combination of the
pass-1-exit loop blocks) directly from the pass-0/1-boundary states, so the middle
pass can be skipped at inference. Loss = MSE(m_hat, m_true) + w_ce * CE(final logits
with substituted messages) — the paper's key ablation: task-output term required,
state-MSE alone degrades.

Pre-registered acceptance gates (arch-adaptation-design.md §6):
  GSM8K <=2pp drop, ARC-C <=1.5pp drop, tok/s >=1.25x on canonical traffic,
  KLD vs baseline <= noise floor.
"""
import argparse
import json
import os
import time

import numpy as np
import paddle
import paddle.nn as nn
import paddle.nn.functional as F

import paddle_inkling as pi
from load_real import load_real_checkpoint


def log(*a):
    print(*a, flush=True)


def real_config():
    from train_ctrlgate_paddle import real_config as rc
    return rc()


class MessagePredictor(nn.Layer):
    """attention keys are a fixed projection of the stacked
    blocks; queries come from token features. Output = convex combination of the
    same stacked values, plus a zero-init residual delta on the messages."""

    def __init__(self, hidden, num_loop, rank=128, blocks=2):
        super().__init__()
        self.hidden = hidden
        self.num_loop = num_loop
        self.feat = nn.Linear(hidden * 2, rank)
        self.mix = nn.LayerList([
            nn.TransformerEncoderLayer(
                d_model=rank, nhead=4, dim_feedforward=rank * 2,
                dropout=0.0, activation='gelu', normalize_before=True)
            for _ in range(blocks)])
        self.key_proj = nn.Linear(hidden, rank, bias_attr=False)
        self.q_head = nn.Linear(rank, num_loop * 4 * rank, bias_attr=False)
        self.delta = nn.Linear(rank, num_loop * 4 * hidden, bias_attr=False)
        self.delta.weight.set_value(paddle.zeros_like(self.delta.weight))

    def forward(self, blocks, hidden, attn_bias=None):
        """blocks [B,T,nblk,H], hidden [B,T,H].
        attn_bias [B,T,nk] optional causal/time bias added to attention logits —
        for loop blocks every position's block-state is the same token's, so a
        softmax over blocks needs no causal mask (each block entry is per-token).
        Returns {ll: [B,T,4,H]}."""
        B, T, nblk, H = blocks.shape
        stacked = paddle.concat([blocks.astype('float32'),
                                 hidden.astype('float32').unsqueeze(-2)], axis=-2)
        nk = stacked.shape[-2]
        snorm = pi.rmsnorm_unweighted(stacked)                          # [B,T,nk,H]
        tok_feat = paddle.concat(
            [hidden.astype('float32'), blocks.mean(axis=-2).astype('float32')], axis=-1)
        z = self.feat(tok_feat)                                         # [B,T,rank]
        for blk in self.mix:
            Tlen = z.shape[1]
            mask = paddle.triu(paddle.full([Tlen, Tlen], float('-inf')), diagonal=1)
            z = blk(z, src_mask=mask)                                   # [B,T,rank]
        keys = self.key_proj(snorm)                                     # [B,T,nk,rank]
        q = self.q_head(z).reshape([B, T, self.num_loop, 4, -1])        # [B,T,nl,4,rk]
        # attention logits: [B,T,nl,4,nk]
        logits = paddle.einsum('btlqr,btkr->btlqk', q, keys) * (keys.shape[-1] ** -0.5)
        attn = F.softmax(logits, axis=-1)
        base = paddle.einsum('btlqk,btkh->btlqh', attn, snorm)          # [B,T,nl,4,H]
        delta = self.delta(z).reshape([B, T, self.num_loop, 4, H])
        out = base + delta
        return {ll: out[:, :, ll] for ll in range(self.num_loop)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--data', default=None)
    ap.add_argument('--tokenizer', default=None)
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--seq-len', type=int, default=384)
    ap.add_argument('--batchsize', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--mse-weight', type=float, default=1.0)
    ap.add_argument('--ce-weight', type=float, default=1.0)
    ap.add_argument('--rank', type=int, default=128)
    ap.add_argument('--eval-every', type=int, default=50)
    ap.add_argument('--out', default='oneloop_adapter.pdparams')
    ap.add_argument('--dtype', default='float16')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()

    if not args.smoke and (not args.checkpoint or not args.data):
        ap.error('--checkpoint and --data are required unless --smoke')
    if args.dtype == 'bfloat16':
        log('NOTE: numpy cannot stage bf16 — using float16 storage')
        args.dtype = 'float16'
    devs = paddle.device.get_available_device()
    gpu_dev = next((d for d in (devs if isinstance(devs, list) else [devs]) if 'gpu' in str(d)), None)
    paddle.set_device(gpu_dev if gpu_dev else 'cpu')
    log('device:', gpu_dev or 'cpu')
    t0 = time.time()

    cfg = pi.default_tiny_config() if args.smoke else real_config()
    if args.smoke:
        # boundary-aligned tiny: boundaries at 2/4 inside loop 2-6, mirroring the
        # real 6/12 inside 6-18, so pass-boundary blocks are non-empty and the
        # one-loop capture path is genuinely exercised.
        cfg['num_hidden_layers'] = 8
        cfg['loop_layer_index_start'] = 2
        cfg['loop_layer_index_end'] = 6
        cfg['n_layers_per_attn_res_block'] = 2
        cfg['layer_types'] = ['hybrid_sliding'] * 7 + ['hybrid']
    paddle.set_default_dtype(args.dtype)
    model = pi.InklingTextModel(cfg)
    if not args.smoke:
        log('loading checkpoint...')
        report = load_real_checkpoint(model, args.checkpoint, cfg, dtype=args.dtype)
        if report['mismatched']:
            log('FATAL mismatches:', report['mismatched'][:5])
            return 1
        if report['missing']:
            log('WARNING missing:', report['missing'][:10])
    for p in model.parameters():
        p.stop_gradient = True
    log(f'model ready in {time.time() - t0:.0f}s')

    nloop = cfg['loop_layer_index_end'] - cfg['loop_layer_index_start']
    npass = cfg['loop_num_passes']
    assert npass == 3, 'one-loop design assumes exactly 3 passes'
    pred = MessagePredictor(cfg['hidden_size'], nloop, rank=args.rank)
    opt = paddle.optimizer.AdamW(learning_rate=args.lr, parameters=pred.parameters())
    nparams = sum(int(np.prod(p.shape)) for p in pred.parameters())
    log(f'predictor params: {nparams / 1e6:.2f}M')

    if args.smoke:
        samples = [list(np.random.randint(0, cfg['unpadded_vocab_size'], size=40))
                   for _ in range(16)]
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

    rng = np.random.default_rng(0)
    losses_mse, losses_ce = [], []
    log('training...')
    for step in range(args.steps):
        bi = rng.integers(0, len(samples), args.batchsize)
        maxlen = max(len(samples[i]) for i in bi)
        ids = np.full((args.batchsize, maxlen), eos, dtype='int64')
        for j, i in enumerate(bi):
            ids[j, :len(samples[i])] = samples[i]
        ids = paddle.to_tensor(ids)
        inp, gold = ids[:, :-1], ids[:, 1:]

        # 1) native forward with capture: true pass-2 messages + pass-0/1 boundary
        #    states. model frozen — boundary states detached inside capture.
        capture = {}
        with paddle.no_grad():
            model(inp, capture=capture)
        p01 = capture[1]                       # boundary feeding pass 1
        targets = capture['msg'][npass - 1]    # true pass-2 messages, per ll

        # 2) predictor forward on detached inputs
        mhat = pred(p01['blocks'], p01['hidden'])
        mse = sum(F.mse_loss(mhat[ll].astype('float32'),
                             targets[ll].astype('float32'))
                  for ll in range(nloop)) / nloop

        # 3) recompute pass-2-only tail with substituted messages for the CE term.
        #    full reforward is required because pass-3 logits depend on the
        #    predicted messages through attention/conv state, not just the input.
        msg_subst = {(npass - 1, ll): mhat[ll] for ll in range(nloop)}
        logits = model(inp, msg_subst=msg_subst)
        ce = F.cross_entropy(
            logits.reshape([-1, logits.shape[-1]]).astype('float32'),
            gold.reshape([-1]), ignore_index=eos, reduction='mean')

        loss = args.mse_weight * mse + args.ce_weight * ce
        loss.backward()
        opt.step()
        opt.clear_grad()
        losses_mse.append(float(mse))
        losses_ce.append(float(ce))
        if step % args.eval_every == 0:
            log(f'step {step}: mse {np.mean(losses_mse[-args.eval_every:]):.5f} '
                f'ce {np.mean(losses_ce[-args.eval_every:]):.4f}')

    paddle.save({'predictor': pred.state_dict(),
                 'arch': {'hidden': cfg['hidden_size'], 'num_loop': nloop,
                          'rank': args.rank},
                 'config': {k: cfg[k] for k in ('loop_layer_index_start',
                                                'loop_layer_index_end',
                                                'loop_num_passes', 'hidden_size')}},
                args.out)
    log(f'saved {args.out}; wall {(time.time() - t0) / 60:.0f} min')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
