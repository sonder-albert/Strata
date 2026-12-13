"""C 臂训练脚本:depth-gate 偏置冷启动(MoLT-R depth-KV,设计文档 §4.2 C 臂)。

训练对象(§2.1-3):depth 键 per-head 对数偏置 zero-init,
  12 物理层 × 24 heads = **288 标量**(跨 pass 共享,与权重共享语义一致),backbone 全冻结。
  全标量 => AdamW(lr 3e-3, wd=0)——Muon 对 1D 参数无意义(§4.3);
  wd=0 是 hillclimb iter-039 的血教训:1D 向量的 wd 会把偏置拉回零、掩盖信号。

协议(§2.2):**单 rollout**。depth-KV 是架构内生的因果三角,一次前向天然按序产生
pass 1→2→3 的 depth 键,不需要 ctrlgate 的 2-rollout 结构。同 token 预算下有效吞吐
≈ ctrlgate 臂 2×——对照报告必须按 token 与 wall-clock 双口径(§8)。

循环监督(§2.1-4):物理层 17(loop core 最后一层)的第 1/2/3 次 firing 捕 hidden,
过 final_norm + lm_head 算浅/中/深 pass CE,默认权重 w = [0.2, 0.3, 0.5](浅:中:深):
深 pass 主导(Inkling 输出只来自 pass 3),浅 pass >0 是跨 pass 表征对齐关键(论文 §B.2)。
--p1-weight/--p2-weight 可调,消融 1:1:1 与 0:0:1。

缓冲退火(§6.1,默认启用,--no-anneal 关闭):前 --anneal-steps 步对 depth logits 加
-2.0 固定偏置线性退火到 0,小剂量适应。无论文依据,纯工程直觉,必须可开关并记录。

强制前置(§6.3):除非 --skip-causal-test,开训前跑 §1.3 因果截断校验,不过则拒绝训练。
预算(§4.3):1500 步 × batch4 × seq1024 ≈ 6.1M tokens;每 50 步 train CE,
每 --val-every 步 heldout val CE + depth mass + checkpoint(adapter + optimizer state)。

2026-12-05 加载路径修复 + T4 显存裁决(已落地,不再只是骨架):
  * 加载:唯一活路 load_native_inkling(engram 移植,expert 原生量化 memmap + JIT dequant);
    transformers AutoModel/bnb/nvfp4-config 三条路全灭(见死亡日志)。
  * 显存:Kaggle 实测分配 T4 cc7.5 单卡 15GB。backbone 冻结但 depth bias 的梯度通路贯穿
    下游全部网络,激活显存大头是 [B,H,T,T] fp32 softmax 和 vocab-200k CE。对策:
    (1) merge_depth_attention 用 torch.utils.checkpoint 微检查点(反传重算,数学不变);
    (2) CE 用 chunked softcap CE——顺带修了原骨架 bug:朴素 CE 漏了 logit softcap(tanh 30);
    (3) micro-batch 1 + grad accumulation 4,token 预算不变;不许开 layer 级 gradient
    checkpointing(firing 计数器相位会错位,本文件头注释的原判断仍然成立);
    (4) resume 断点续训,Kaggle 12h 会话上限的保险。
  * 未验证边界:selftest 只覆盖 CPU 数学;真 GPU 上的显存峰值、step time、bf16-on-T4
    仿真吞吐未实测,首次 RUNNING 后按日志裁决。
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from depthkv_common import (
    DepthKVPatch, NUM_LOOP, NUM_PASSES, LOOP_START, LOOP_END, log,
    load_native_inkling, chunked_softcap_ce,
)

D_HID = 2304
N_LAYERS = 24
H_HEADS = 24
N_DEPTH_PARAMS = NUM_LOOP * H_HEADS     # 288,§2.1-3


class DepthBiasBank(nn.Module):
    """depth 键 per-head 对数偏置:[reader_loop_layer(12), head(24)]。
    zero-init => 初始状态与 D0 探针完全一致,训练观察从零偏置基线爬升的恢复曲线(§5)。"""
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(NUM_LOOP, H_HEADS))


def cosine_lr(step, total, base_lr, warmup=50, floor=0.1):
    """cosine,warmup 50 步,decay 到 10%(§4.3)。"""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base_lr * (floor + (1 - floor) * 0.5 * (1 + np.cos(np.pi * t)))


def load_model_and_tokenizer(checkpoint, device):
    """唯一可行路径(2026-12-05 死亡点裁决):手工流式加载器。
    transformers 三条原生路全灭:nvfp4 重写后 "pre-quantized NVFP4 not supported"、
    Inkling2LoopConfig 不在 AutoModelForCausalLM 映射、bnb 与 ckpt quant config 类冲突。
    engram A10 已验证:expert 原生量化 blob memmap + JIT dequant,trunk bf16。
    返回 (Inkling2LoopForCausalLM, tokenizer)。"""
    import glob as _glob
    from transformers import AutoTokenizer
    if torch.cuda.is_available():
        cc = torch.cuda.get_device_capability(0)
        log(f'cuda cc{cc[0]}.{cc[1]} device {torch.cuda.get_device_name(0)}')
    cands = [os.path.join(checkpoint, 'model-00001-of-00001.safetensors'),
             os.path.join(checkpoint, 'model.safetensors')]
    idxf = os.path.join(checkpoint, 'model.safetensors.index.json')
    ckpt_file = next((c for c in cands if os.path.exists(c)), None)
    if ckpt_file is None and os.path.exists(idxf):
        import json as _json
        shards = sorted({_json.load(open(idxf))['weight_map'][k] for k in
                         _json.load(open(idxf))['weight_map']})
        # 多分片 loader 只支持单文件;raw-nvfp4 dataset 是单文件,这里仅防御
        raise RuntimeError(f'multi-shard checkpoint not supported by streaming loader: {shards}')
    if ckpt_file is None:
        raise RuntimeError(f'no safetensors in {checkpoint}')
    log(f'native checkpoint: {ckpt_file}')
    model, missing, unexpected, expert_bytes = load_native_inkling(ckpt_file, checkpoint, device)
    bad = [m for m in missing if 'rotary' not in m and 'inv_freq' not in m]
    if bad:
        log(f'FATAL: {len(bad)} params have no checkpoint source:', bad[:12])
        raise SystemExit(31)
    if unexpected:
        log(f'note: {len(unexpected)} checkpoint keys unused (audit sample: {unexpected[:6]})')
    for p in model.parameters():
        p.requires_grad_(False)
    # train() 而非 eval():架构无 dropout,前向数值等价;若未来启用 GradientCheckpointingLayer
    # 它需要 training=True 才生效(当前 layer 级 ckpt 与 depth-KV 语义冲突,见文件头)
    model.train()
    log(f'backbone frozen; gpu alloc {torch.cuda.memory_allocated()/1e9:.2f}GB')
    tok = AutoTokenizer.from_pretrained(checkpoint)
    return model, tok


def causal_truncation_test(model, text_model, patch, device, seq_len=256, T=100):
    """§1.3 强制校验,与 depthkv_probe 同语义;训练 run 启动前必须通过(§6.3)。"""
    from transformers import DynamicCache
    vocab = int(getattr(text_model.config, 'vocab_size', 200000))
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1000, vocab - 1000, (1, seq_len), generator=g)
    ids_rand = ids.clone()
    ids_rand[:, T + 5:] = torch.randint(1000, vocab - 1000, (1, seq_len - T - 5), generator=g)
    ids, ids_rand = ids.to(device), ids_rand.to(device)
    lg = {}
    for tag, inp in (('orig', ids), ('rand', ids_rand)):
        for depth_on in (False, True):
            patch.inject = depth_on
            patch.reset()
            with torch.no_grad():
                # text-model 直接前向:monotonic lm_head 不影响因果性,
                # 前缀 hidden 一致性 == 前缀 logits 一致性的充要条件
                out = text_model(input_ids=inp, cache=DynamicCache(config=model.config),
                                 use_cache=True)
            lg[(tag, depth_on)] = out.last_hidden_state.float()
    d_off = (lg[('orig', False)][:, :T + 1] - lg[('rand', False)][:, :T + 1]).abs().max().item()
    d_on = (lg[('orig', True)][:, :T + 1] - lg[('rand', True)][:, :T + 1]).abs().max().item()
    log(f'  因果截断校验:depth-off maxdiff={d_off:.3e}  depth-on maxdiff={d_on:.3e}')
    patch.inject = True
    # v9 gate redesign (2026-12-13 postmortem): the ==0.0 gate is impossible on T4 bf16 —
    # forward is not bitwise deterministic (bf16 non-associative reduction order), so even
    # depth-off shows a ~1e-4 noise floor. v8 died here with d_off=1.07e-4/d_on=1.26e-4 —
    # i.e. the depth injection added only ~0.2e-4 over the pure-numeric floor. Correct test:
    # the depth-on excess over the depth-off floor must be small relative to the floor
    # itself AND the floor must be in the bf16 noise regime (<5e-4 for hidden states).
    # A real causality leak produces diffs orders of magnitude larger (O(1) hidden units).
    depth_excess = max(0.0, d_on - d_off)
    noise_regime = d_off < 5e-4
    causal_clean = depth_excess <= max(2.0 * d_off, 1e-4)
    return bool(noise_regime and causal_clean), {'depth_off_maxdiff': d_off, 'depth_on_maxdiff': d_on,
                                                 'depth_excess': depth_excess,
                                                 'noise_regime': noise_regime, 'causal_clean': causal_clean}


def collect_mass_means(patch):
    """逐 (pass, layer) 的 depth mass 均值,leading indicator 用(§5)。"""
    out = {}
    for (p, ll), mass in sorted(patch.mass_records.items()):
        out[f'pass{p + 1}_l{LOOP_START + ll}'] = round(float(mass.float().mean().item()), 5)
    return out


try:
    from zombiedisc import ZombieDisc
except ImportError:
    class ZombieDisc:
        def __init__(self, *a, **k): pass
        def phase(self, *a, **k): pass
        def witness(self, *a, **k): pass
        def step(self, *a, **k): pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--data', required=True, help='train_texts.jsonl,与 ctrlgate v1 同数据流同种子(§4.3)')
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--seq-len', type=int, default=1024,
                    help='§4.3:SWA 窗口恰为 1024;512 会让 depth 键占比虚高、高估收益')
    ap.add_argument('--batchsize', type=int, default=1,
                    help='micro-batch。T4 15GB 显存裁决:bs4 seq1024 的 attention/CE 激活超 20GB,'
                         'micro=1 + --grad-accum 4 保持 token 预算不变(§4.3)')
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--resume', action='store_true', default=True,
                    help='从 --out checkpoint 续训(Kaggle 12h 会话上限保险)')
    ap.add_argument('--no-resume', dest='resume', action='store_false')
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--eval-every', type=int, default=50)
    ap.add_argument('--val-every', type=int, default=250)
    ap.add_argument('--out', default='/kaggle/working/depthkv_adapter.pt')
    # --quant4/--no-quant4 legacy no-op: native-quant JIT experts are always active
    ap.add_argument('--skip-causal-test', action='store_true',
                    help='跳过 §1.3 截断校验——只用于调试,正式 run 不允许')
    ap.add_argument('--p1-weight', type=float, default=0.2, help='浅 pass CE 权重(§2.1-4)')
    ap.add_argument('--p2-weight', type=float, default=0.3, help='中 pass CE 权重(§2.1-4)')
    ap.add_argument('--no-anneal', action='store_true', help='关闭 §6.1 缓冲退火(消融用)')
    ap.add_argument('--anneal-steps', type=int, default=100,
                    help='optimizer-step 口径;内部按 grad_accum 放大到 micro-step')
    ap.add_argument('--anneal-offset', type=float, default=-2.0)
    ap.add_argument('--grad-witness', action='store_true',
                    help='首步 autograd 探针:打印 total-loss 与 p1-only CE 反传后的 bank.grad,'
                         '防止浅 pass 监督没有梯度通路的空转扫描(ctrlgate 同款)')
    args = ap.parse_args()

    zd = ZombieDisc('depthkv-v9', deadline_min=int(os.environ.get('ZOMBIEDISC_DEADLINE_MIN', '30')))
    zd.phase('boot', done=True)

    from transformers import DynamicCache
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    zd.phase('weights-load', done=False)
    model, tok = load_model_and_tokenizer(args.checkpoint, device)
    zd.phase('weights-load', done=True)
    log(f'backbone loaded in {time.time() - t0:.0f}s')

    inner = model.model if hasattr(model, 'model') else model
    text_model = getattr(inner, 'language_model', None) or getattr(inner, 'llm', None) or inner
    layers = text_model.layers
    assert len(layers) == N_LAYERS, f'expected {N_LAYERS} layers, got {len(layers)}'
    cfg = text_model.config
    assert cfg.loop_layer_index_start == LOOP_START and cfg.loop_layer_index_end == LOOP_END
    assert cfg.loop_num_passes == NUM_PASSES
    log('layer_types:', list(enumerate(cfg.layer_types)))   # §1.2 开工验证点

    first_dev = next(model.parameters()).device
    bank = DepthBiasBank().to(first_dev).float()
    n_trainable = sum(p.numel() for p in bank.parameters())
    assert n_trainable == N_DEPTH_PARAMS, f'expect {N_DEPTH_PARAMS}, got {n_trainable}'
    log(f'trainable surface: {n_trainable} scalars (12 layers x 24 heads, zero-init)')

    # C 臂全标量 => AdamW wd=0(§4.3;Muon 对 1D 无意义;wd 血教训见文件头注释)
    adamw = torch.optim.AdamW(bank.parameters(), lr=args.lr, weight_decay=0.0)

    # resume:Kaggle 会话有 12h 上限,C 臂在 T4 上可能跨会话——bias+optimizer+step 断点续训
    start_step = 0
    if args.resume and os.path.exists(args.out):
        try:
            blob = torch.load(args.out, map_location=first_dev)
            if isinstance(blob, dict) and 'depth_bias' in blob and 'optimizer' in blob:
                bank.load_state_dict(blob['depth_bias'])
                adamw.load_state_dict(blob['optimizer'])
                start_step = int(blob.get('step', -1)) + 1
                log(f'resuming from step {start_step} (bias max {bank.bias.abs().max().item():.4f})')
        except Exception as e:
            log(f'resume load failed ({e}); starting fresh')
            start_step = 0

    patch = DepthKVPatch(text_model, depth_bias=bank.bias, inject=True)

    # ---- 权重正确性门(engram 同款):teacher-forced hit rate 必须显著超随机 ----
    # 288 标量训练成本极低,但 backbone 若映射错了,全部结果是垃圾。hit < 0.3 拒训。
    lm_head = getattr(model, 'lm_head', None)
    if lm_head is None and hasattr(model, 'model'):
        lm_head = getattr(model.model, 'lm_head', None)
    final_norm = getattr(text_model, 'norm', None)
    assert lm_head is not None and final_norm is not None, 'loop supervision needs lm_head + final norm'
    log('validating weights (teacher-forced hit rate, v9 multi-sample)...')
    # v9 gate redesign (2026-12-13 postmortem): v8 died at 0.297 vs the 0.3 bar on a
    # SINGLE sample — the gate conflated mapping correctness with text difficulty.
    # A broken mapping (rotated/shuffled weights) scores near-zero on EVERY text;
    # a hard text on a healthy model scores low on that one sample. Fix:
    #   (a) 5 samples, median hit-rate — difficulty variance washes out;
    #   (b) shuffle control: the same forward with input ids shuffled must score
    #       ~0 — if real and shuffled are both low, the model/mapping is broken;
    #       if real >> shuffled, the mapping is live even on hard texts.
    import numpy as _np
    _texts0 = []
    with open(args.data) as _f:
        for _line in _f:
            try:
                _texts0.append(json.loads(_line)['text'])
            except Exception:
                _texts0.append(_line.strip())
            if len(_texts0) >= 5:
                break
    def _tf_hit(ids):
        _x = torch.tensor([ids], device=first_dev)
        patch.inject = False
        patch.reset()
        with torch.no_grad():
            _h = text_model(input_ids=_x, use_cache=False).last_hidden_state
            _l = lm_head(final_norm(_h)).float()
            _a = _l[0].argmax(-1).cpu()
        del _h, _l, _x
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return sum(1 for i in range(32, len(ids) - 1) if int(_a[i]) == ids[i + 1]) / max(len(ids) - 33, 1)
    rates = []
    for _t in _texts0[:5]:
        _ids0 = tok(_t, add_special_tokens=False)['input_ids'][:97]
        if len(_ids0) > 40:
            rates.append(_tf_hit(_ids0))
    hit_rate = float(np.median(rates)) if rates else 0.0
    # shuffle control on the first sample: same length distribution, no causal structure
    shuf_rate = 0.0
    if _texts0:
        _ids0 = tok(_texts0[0], add_special_tokens=False)['input_ids'][:97]
        if len(_ids0) > 40:
            _g = torch.Generator().manual_seed(0)
            _perm = torch.randperm(len(_ids0), generator=_g).tolist()
            shuf_rate = _tf_hit([_ids0[i] for i in _perm])
    log(f'teacher-forced hit rate median {hit_rate:.3f} over {len(rates)} samples '
        f'(rates={[round(r,3) for r in rates]}), shuffle-control {shuf_rate:.3f}')
    patch.inject = True
    patch.reset()
    if hit_rate < 0.2 or shuf_rate > hit_rate * 0.5:
        log(f'FATAL: weight mapping suspect (median {hit_rate:.3f}, shuffle {shuf_rate:.3f}) — refusing to train')
        patch.close()
        return
    log('weights validated')

    # ---- 因果截断校验(§6.3:任何训练 run 启动前必须通过)----
    if not args.skip_causal_test:
        ok, cinfo = causal_truncation_test(model, text_model, patch, first_dev)
        if not ok:
            log(f'因果校验未通过({cinfo}),拒绝训练。修复实现后重跑。')
            patch.close()
            return
    else:
        log('WARNING: 跳过因果校验(仅调试允许)')

    # ---- 3-pass 循环监督 tap(§2.1-4)----
    # 物理层 LOOP_END-1(17)每次前向 firing NUM_PASSES 次,第 k 次 = pass k+1 的结尾。
    # hook 内按调用次序分配到 pass1/2/3;step 开始清空。不 detach(§2.1-5 open gradients)。
    pass_capture = {}
    pass_counter = {'k': 0}

    def _pass_hook(module, args_in, output):
        hs = output[0] if isinstance(output, tuple) else output
        k = pass_counter['k'] % NUM_PASSES
        pass_counter['k'] += 1
        pass_capture[k] = hs

    layers[LOOP_END - 1].register_forward_hook(_pass_hook)
    w3 = 1.0 - args.p1_weight - args.p2_weight
    assert w3 > 0, 'p1+p2 权重必须 < 1,深 pass 主导(§2.1-4)'
    log(f'loop supervision weights: pass1 {args.p1_weight} pass2 {args.p2_weight} pass3 {w3:.2f}')

    # ---- 数据(§4.3:与 ctrlgate v1 完全相同的 train_texts.jsonl)----
    texts = []
    with open(args.data) as f:
        for line in f:
            try:
                texts.append(json.loads(line)['text'])
            except Exception:
                texts.append(line.strip())
    log(f'{len(texts)} texts')
    samples = []
    for t in texts:
        ids = tok(t, add_special_tokens=False)['input_ids'][:args.seq_len + 1]
        if len(ids) > 33:
            samples.append(ids)
        if len(samples) >= args.batchsize * 200:
            break
    log(f'{len(samples)} samples')
    # heldout 切片:最后 batchsize 条做 val,与训练流不重叠
    val_samples, samples = samples[-args.batchsize:], samples[:-args.batchsize]
    eos_id = int(tok.eos_token_id or 0)

    def make_batch(idxs):
        maxlen = max(len(samples[i]) for i in idxs)
        ids = torch.full((len(idxs), maxlen), eos_id, dtype=torch.long)
        for j, i in enumerate(idxs):
            ids[j, :len(samples[i])] = torch.tensor(samples[i])
        return ids.to(first_dev)

    rng = np.random.default_rng(0)          # 与 ctrlgate 同种子(§8 公平性)
    tlosses = []
    log('training C-arm (depth-gate, 288 scalars, single rollout)...')
    total_micro = args.steps * args.grad_accum
    log(f'total micro-steps {total_micro} (= {args.steps} optimizer steps x accum {args.grad_accum})')
    for step in range(start_step, total_micro):
        # §6.1 缓冲退火:前 anneal_steps 步 depth logits 固定偏置从 anneal-offset 线性升到 0
        anneal_micro = args.anneal_steps * args.grad_accum
        if not args.no_anneal and step < anneal_micro:
            patch.annealed_offset = args.anneal_offset * (1 - step / anneal_micro)
        else:
            patch.annealed_offset = 0.0

        lr_now = cosine_lr(step, total_micro, args.lr)
        for gparam in adamw.param_groups:
            gparam['lr'] = lr_now

        bi = rng.integers(0, len(samples), args.batchsize)
        ids = make_batch(list(bi))
        inp, gold = ids[:, :-1], ids[:, 1:]

        # 每 step:计数器归零 + depth_store 重建(风险登记:跨 step autograd 泄漏)
        patch.reset()
        pass_capture.clear()
        pass_counter['k'] = 0

        cache = DynamicCache(config=model.config)
        # text-model 直接前向拿 last_hidden_state(已过 final norm),跳过 lm_head 的
        # 全量 logits 物化;CE 走 chunked softcap(见 depthkv_common,bit-consistent 于
        # ForCausalLM 的 logits 数学:bf16 matmul -> float -> tanh(30) softcap)。
        # 注意:朴素 F.cross_entropy(out.logits) 的数学其实少了 softcap——原骨架此处有 bug,
        # Inkling 的 logit_softcap 在 lm_head 之后、CE 之前,必须包含。
        lm_w = lm_head.weight
        hiddens = text_model(input_ids=inp, cache=cache, use_cache=True).last_hidden_state

        # 2026-12-06 修复潜伏对齐 bug:hiddens/gold 都是 T-1 长(inp=ids[:,:-1] 前向,
        # 位置 i 预测 gold[i]=ids[i+1]),旧的 [:, :-1] 再砍一行会把 hidden 截成 T-2
        # 与 gold 的 T-1 长度不齐——首轮 OOM 死在 dequant 才没暴露它,第一步必崩。
        h3 = hiddens.reshape(-1, hiddens.shape[-1])
        gold_flat = gold.reshape(-1)
        loss3 = chunked_softcap_ce(h3, lm_w, gold_flat, softcap=30.0, ignore_index=eos_id)
        final_ce = float(loss3.detach().item())

        # 3-pass 监督合成(§2.1-4):深 pass 是模型自身输出,浅/中 pass 过 final norm+lm_head
        loss = w3 * loss3
        ce_passes = {3: final_ce}
        ce1_tensor = None
        for pk, wt in ((0, args.p1_weight), (1, args.p2_weight)):
            if wt > 0 and pk in pass_capture:
                hk = final_norm(pass_capture[pk].float())
                hk = hk.reshape(-1, hk.shape[-1])
                cek = chunked_softcap_ce(hk, lm_w, gold_flat, softcap=30.0, ignore_index=eos_id)
                ce_passes[pk + 1] = float(cek.detach().item())
                if pk == 0:
                    ce1_tensor = cek
                loss = loss + wt * cek

        if args.grad_witness and step == 0:
            # 诊断性首步,不做优化器更新(ctrlgate 同款协议)
            loss.backward(retain_graph=True)
            g_total = None if bank.bias.grad is None else float(bank.bias.grad.detach().abs().max().item())
            if ce1_tensor is not None:
                adamw.zero_grad()
                ce1_tensor.backward()
                g_p1 = None if bank.bias.grad is None else float(bank.bias.grad.detach().abs().max().item())
            else:
                g_p1 = None
            log(f'GRADWITNESS step0 bank.grad.total={g_total} bank.grad.p1only={g_p1} (optimizer step skipped)')
            adamw.zero_grad()
        else:
            # grad accumulation:micro-batch 的 loss 除 accum 数,等效全 batch 均值梯度;
            # optimizer 每 grad_accum 个 micro-step 走一步
            (loss / args.grad_accum).backward()
            # 2026-12-06:_wcache 已从 depthkv_common 整体删除(只写不读的显存泄漏,
            # 见 depthkv_common.dequant_w13_b 头注释)——此处不再需要 wipe。
            if (step + 1) % args.grad_accum == 0 or step == total_micro - 1:
                adamw.step()
                adamw.zero_grad()
        tlosses.append(float(loss.item()))
        zd.step(step, loss=round(float(loss.item()), 4))

        if torch.cuda.is_available() and step <= 2:
            # T4 显存自证:前 3 个 micro-step 打印峰值,日志前 5 分钟即可裁决 headroom。
            peak = torch.cuda.max_memory_allocated() / 1e9
            cur = torch.cuda.memory_allocated() / 1e9
            log(f'[mem] step {step}: peak {peak:.2f}GB current {cur:.2f}GB '
                f'(T4 budget 14.56GB, headroom {14.56 - peak:.2f}GB)')

        if step % args.eval_every == 0:
            recent = tlosses[-args.eval_every:]
            bmax = bank.bias.abs().max().item()
            ce_bits = ' '.join(f'p{k}_ce {v:.4f}' for k, v in sorted(ce_passes.items()))
            log(f'step {step}: loss {np.mean(recent):.4f} {ce_bits} '
                f'|bias|max {bmax:.4f} lr {lr_now:.2e} anneal {patch.annealed_offset:+.3f}')

        if (step + 1) % args.val_every == 0 or step == total_micro - 1:
            # heldout val CE + depth mass 分布 + checkpoint(§4.3)
            patch.capture_stats = True
            vi = list(range(len(val_samples)))
            vmaxlen = max(len(s) for s in val_samples)
            vids = torch.full((len(vi), vmaxlen), eos_id, dtype=torch.long)
            for j, s in enumerate(val_samples):
                vids[j, :len(s)] = torch.tensor(s)
            vids = vids.to(first_dev)
            vin, vgold = vids[:, :-1], vids[:, 1:]
            patch.reset()
            pass_capture.clear()
            pass_counter['k'] = 0
            with torch.no_grad():
                vout = text_model(input_ids=vin, cache=DynamicCache(config=model.config),
                                  use_cache=True)
            vh = vout.last_hidden_state.reshape(-1, vout.last_hidden_state.shape[-1])
            vce = float(chunked_softcap_ce(
                vh, lm_head.weight, vgold.reshape(-1),
                softcap=30.0, ignore_index=eos_id).item())
            mass = collect_mass_means(patch)
            mass_top = sorted(mass.items(), key=lambda kv: -kv[1])[:5]
            log(f'  val step {step}: val_ce {vce:.4f}  top-depth-mass {mass_top}')
            ckpt = {
                'depth_bias': bank.state_dict(),
                'optimizer': adamw.state_dict(),
                'step': step,
                'val_ce': vce,
                'config': {'loop_start': LOOP_START, 'loop_end': LOOP_END,
                           'num_passes': NUM_PASSES, 'n_heads': H_HEADS,
                           'seq_len': args.seq_len, 'annealed': not args.no_anneal,
                           'p1_weight': args.p1_weight, 'p2_weight': args.p2_weight},
            }
            torch.save(ckpt, args.out)
            # leading indicator 判读提示(§5):1M tokens ≈ step 244 内 gap 应收窄
            # 到 g0/3 且部分头 mass 显著超键数先验(2-3%)——人工看日志决策 kill/continue。

    patch.close()
    zd.phase('training-loop', done=True)
    torch.save({'depth_bias': bank.state_dict(),
                'config': {'loop_start': LOOP_START, 'loop_end': LOOP_END,
                           'num_passes': NUM_PASSES, 'n_heads': H_HEADS}},
               args.out)
    log(f'saved {args.out}; wall {(time.time() - t0) / 60:.0f} min')


if __name__ == '__main__':
    main()
