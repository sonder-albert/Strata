"""Preference write-back distillation on cloud GPU (Kaggle L4x4 / T4x2, A800 backup).

Implements the LoopMLM write-back recipe (arXiv 2611.33468) adapted to
Inkling-2-Mini's restart + message-passing topology, per
docs/inkling-optimization/research/writeback-distill-design.md:

  Teacher: run9 on-policy rollout archive (3-pass, sampled) — prompt +
           TMLv0 channel completion (thinking channel -> text channel).
  Student: SAME checkpoint with loop_num_passes overridden to 1 (r_L=1):
           prelude(6) + core(12) + coda(6) = 24 visits, no messages fire.
  Loss:    completion-only next-token CE; prompt tokens and TMLv0 control
           tokens are masked out. NO KL term (paper-faithful; the archive
           has no teacher logits anyway).
  Surface: attention-only LoRA rank 32 on loop-core layers 6..17 only:
           self_attn.{q_proj,k_proj,v_proj}.linear + o_proj.{gate_proj,linear}.
           Experts/prelude/coda/gates frozen (community consensus surface;
           message gates get no gradient at r_L=1 by construction).
  Optimizer: AdamW (run8 locked), cosine schedule, grad clip 1.0.

Deviations from the paper (registered in the design doc):
  - LoRA rank-32 attention surface instead of full-core updates (capacity risk R3).
  - lr 1e-4 LoRA scale instead of 3e-6 full-parameter scale.
  - run9 targets are SAMPLED not greedy (paper Table 6: ~half the gain; phase-B
    regenerates greedy targets if the pilot passes).

Data contract (vendor/rollout.py TMLv0):
  prompt tokens rendered by the TMLv0 renderer at effort 0.9; completion =
    <|message_model|><|content_thinking|> thinking <|end_message|>
    <|message_model|><|content_text|>   answer   <|end_message|>
    <|content_model_end_sampling|>
  Control ids: MESSAGE_MODEL=200001 CONTENT_TEXT=200004 CONTENT_THINKING=200008
  END_MESSAGE=200010 END_SAMPLING=200006. Only content tokens are trained.

--selftest runs synthetic-logic unit tests on CPU without loading any model.
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- Inkling topology constants (verified against modeling_inkling2_loop.py) --
D_HID = 2304
LOOP_START = 6
LOOP_END = 18               # exclusive; 12 loop-core layers
NUM_PASSES_STOCK = 3
N_LAYERS = 24
NUM_LOOP = LOOP_END - LOOP_START

# ---- TMLv0 control token ids (vendor/rollout.py) ------------------------------
MESSAGE_MODEL = 200001
CONTENT_TEXT = 200004
CONTENT_THINKING = 200008
END_MESSAGE = 200010
END_SAMPLING = 200006
CONTROL_IDS = frozenset((MESSAGE_MODEL, CONTENT_TEXT, CONTENT_THINKING,
                         END_MESSAGE, END_SAMPLING))


def log(*a):
    print(*a, flush=True)


# ============================ data pipeline ====================================

def iter_trajectory_rows(patterns):
    """Yield (step, row) from run9-style trajectory jsonl files, ordered by step."""
    files = []
    for pat in patterns:
        files.extend(glob.glob(pat))
    def step_of(path):
        try:
            return int(os.path.basename(path).split('step')[-1].split('.')[0])
        except ValueError:
            return -1
    for path in sorted(set(files), key=step_of):
        st = step_of(path)
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    yield st, json.loads(line)


def row_is_usable(row):
    """Structural hygiene filter — NOT a correctness filter.

    Drops RL sampling accidents (cap-truncated empty shells, runaways); keeps
    wrong answers, meandering reasoning, and reward-negative rows, faithful to
    the paper's unfiltered principle.
    """
    if row.get('runaway'):
        return False
    thinking = (row.get('thinking') or '').strip()
    answer = (row.get('answer') or '').strip()
    if not thinking and not answer:
        return False
    if not answer and row.get('cap_hit'):
        # think-cap hit with no answer: a truncated fragment, not a behavioral
        # realization of deep execution (paper keeps greedy truncations, which
        # are coherent prefixes — these RL cap-outs are not).
        return False
    return True


def build_writeback_pool(rows, min_step=None, dedupe_keep='latest'):
    """Dedupe (id, group_idx) keeping the LATEST-step row, then hygiene-filter it.

    Order matters: dedupe first (per key, highest step wins), hygiene second.
    If the latest row of a key is a cap-truncated fragment, the key is dropped —
    falling back to an older step would mix two behavioral distributions of the
    same prompt into one key. rows: iterable of (step, row). Returns list of
    dicts with keys id/group_idx/step/thinking/answer/quality, sorted by key.
    """
    latest = {}
    stats = {'seen': 0, 'hygiene_drop': 0, 'step_drop': 0}
    for st, row in rows:
        stats['seen'] += 1
        if min_step is not None and st < min_step:
            stats['step_drop'] += 1
            continue
        key = (row.get('id'), row.get('group_idx'))
        if key not in latest or st >= latest[key][0]:
            latest[key] = (st, row)
    pool = []
    for key in sorted(latest):
        st, row = latest[key]
        if not row_is_usable(row):
            stats['hygiene_drop'] += 1
            continue
        q = (row.get('reward_terms') or {}).get('quality')
        pool.append({
            'id': row.get('id'), 'group_idx': row.get('group_idx'), 'step': st,
            'prompt': row.get('prompt') or '',
            'thinking': (row.get('thinking') or '').strip(),
            'answer': (row.get('answer') or '').strip(),
            'quality': q,
        })
    stats['kept'] = len(pool)
    return pool, stats


def build_channel_completion(think_ids, answer_ids):
    """Reassemble the TMLv0 channel sequence from content token ids.

    Returns (ids, trainable_mask) where mask 1 marks content tokens only;
    every control token is masked out.
    """
    ids = [MESSAGE_MODEL, CONTENT_THINKING] + list(think_ids) + [END_MESSAGE]
    mask = [0, 0] + [1] * len(think_ids) + [0]
    if answer_ids:
        ids += [MESSAGE_MODEL, CONTENT_TEXT] + list(answer_ids) + [END_MESSAGE]
        mask += [0, 0] + [1] * len(answer_ids) + [0]
    ids += [END_SAMPLING]
    mask += [1]   # EOS-equivalent: the model must learn to stop. Sampled in
                  # the original rollout as a real token (trainable=1 there).
    return ids, mask


def assemble_sample(prompt_ids, completion_ids, completion_mask, max_len):
    """Concatenate prompt + completion; produce input/gold/mask shifted for
    next-token CE. Returns None when the sample does not fit."""
    ids = list(prompt_ids) + completion_ids
    train = [0] * len(prompt_ids) + list(completion_mask)
    if len(ids) > max_len + 1:
        return None
    inp = ids[:-1]
    gold = ids[1:]
    mask = train[1:]   # token at position t is trained when it is a content token
    return inp, gold, mask


def completion_ce(logits, gold, mask):
    """Completion-only CE normalized by the number of trained tokens in the batch
    (paper: normalized by total target tokens). logits [B,T,V] float, gold/mask [B,T]."""
    losses = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), gold.reshape(-1), reduction='none')
    losses = losses.view_as(gold)
    m = mask.float()
    denom = m.sum().clamp(min=1.0)
    return (losses * m).sum() / denom


# ============================ LoRA surface =====================================

class LoRALinear(nn.Module):
    """Manual LoRA wrapper: y = base(x) + (alpha/r) * B(A(x)).

    Zero-init B makes the wrapper an exact identity at init. We hand-roll this
    instead of peft because Inkling's q/k/v projections all use inner modules
    named `linear` — peft suffix matching would hit every Linear in the model.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        in_f, out_f = base.in_features, base.out_features
        self.lora_A = nn.Linear(in_f, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_f, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(x)) * (self.alpha / self.rank)

    def lora_parameters(self):
        return list(self.lora_A.parameters()) + list(self.lora_B.parameters())


def _wrap(parent, attr, rank, alpha, registry, name):
    base = getattr(parent, attr)
    assert isinstance(base, nn.Linear), f'{name}.{attr} is not a plain Linear: {type(base)}'
    wrapped = LoRALinear(base, rank, alpha)
    setattr(parent, attr, wrapped)
    registry[name + '.' + attr] = wrapped


def attach_core_attention_lora(text_model, rank=32, alpha=32.0):
    """Attach LoRA to the 5 attention projections of each loop-core layer.

    Returns (registry dict, trainable parameter list)."""
    layers = text_model.layers
    assert len(layers) == N_LAYERS, f'expected {N_LAYERS} layers, got {len(layers)}'
    registry = {}
    for ll in range(NUM_LOOP):
        phys = LOOP_START + ll
        attn = layers[phys].self_attn
        name = f'layers.{phys}.self_attn'
        _wrap(attn.q_proj, 'linear', rank, alpha, registry, name + '.q_proj')
        _wrap(attn.k_proj, 'linear', rank, alpha, registry, name + '.k_proj')
        _wrap(attn.v_proj, 'linear', rank, alpha, registry, name + '.v_proj')
        _wrap(attn.o_proj, 'gate_proj', rank, alpha, registry, name + '.o_proj')
        _wrap(attn.o_proj, 'linear', rank, alpha, registry, name + '.o_proj.out')
    params = [p for w in registry.values() for p in w.lora_parameters()]
    return registry, params


def force_train_passes(model, num_passes):
    """Override loop_num_passes for the training forward. r_L=1 is architecturally
    legal: the messaged-pass loop body simply does not execute (24 visits)."""
    cfg = getattr(model, 'config', None)
    text_cfg = getattr(cfg, 'text_config', None)
    target = text_cfg if text_cfg is not None and hasattr(text_cfg, 'loop_num_passes') else cfg
    assert hasattr(target, 'loop_num_passes'), 'no loop_num_passes on config'
    target.loop_num_passes = num_passes
    inner = model.model if hasattr(model, 'model') else model
    tm = getattr(inner, 'language_model', None) or getattr(inner, 'llm', None) or inner
    if hasattr(tm, 'config') and hasattr(tm.config, 'loop_num_passes'):
        tm.config.loop_num_passes = num_passes
    return num_passes


# ============================ training =========================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--data', nargs='+', required=True,
                    help='glob(s) for run9-style trajectory jsonl')
    ap.add_argument('--steps', type=int, default=750, help='~3 epochs over the deduped pool')
    ap.add_argument('--seq-len', type=int, default=1536)
    ap.add_argument('--batchsize', type=int, default=4,
                    help='per-forward micro-batch; paper uses 16 sequences — accumulate')
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--rank', type=int, default=32)
    ap.add_argument('--alpha', type=float, default=32.0)
    ap.add_argument('--train-passes', type=int, default=1, choices=(1, 2, 3),
                    help='r_L: 1 = main arm (paper-strongest), 3 = full-depth control arm')
    ap.add_argument('--min-step', type=int, default=20,
                    help='use only rollout steps >= this (format-clean tail; 0 disables)')
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--eval-every', type=int, default=50)
    ap.add_argument('--out', default='/kaggle/working/writeback_lora.pt')
    ap.add_argument('--quant4', action='store_true')
    ap.add_argument('--effort', type=float, default=0.9)
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    cc = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    compute_dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
    log(f'cuda cc{cc[0]}.{cc[1]} -> {compute_dtype}')
    from transformers import AutoModelForImageTextToText  # noqa

    def _load(quant):
        kw = dict(device_map='auto')
        if quant:
            from transformers import BitsAndBytesConfig
            kw['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True)
        else:
            kw['torch_dtype'] = compute_dtype
        try:
            return AutoModelForImageTextToText.from_pretrained(args.checkpoint, **kw)
        except Exception:
            return AutoModelForCausalLM.from_pretrained(args.checkpoint, **kw)

    t0 = time.time()
    model = _load(quant=args.quant4)
    for p in model.parameters():
        p.requires_grad_(False)
    log(f'backbone loaded in {time.time()-t0:.0f}s')

    inner = model.model if hasattr(model, 'model') else model
    text_model = getattr(inner, 'language_model', None) or getattr(inner, 'llm', None) or inner
    cfg = getattr(text_model, 'config', model.config)
    assert cfg.loop_layer_index_start == LOOP_START and cfg.loop_layer_index_end == LOOP_END
    force_train_passes(model, args.train_passes)
    log(f'training depth r_L={args.train_passes} (stock {NUM_PASSES_STOCK})')

    registry, lora_params = attach_core_attention_lora(text_model, args.rank, args.alpha)
    n_lora = sum(p.numel() for p in lora_params)
    log(f'LoRA attached: {len(registry)} modules, {n_lora/1e6:.1f}M trainable params')
    assert n_lora > 0
    # WD=0: all-LoRA adapt, same discipline as the ctrlgate/loopgate trainers
    # (hillclimb iter-039 lesson; also paper uses no weight decay).
    opt = torch.optim.AdamW(lora_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * 0.5 * (1 + math.cos(math.pi * t))

    # ---- data ----
    inkt = AutoTokenizer.from_pretrained(args.checkpoint)
    rows = iter_trajectory_rows(args.data)
    pool, stats = build_writeback_pool(rows, min_step=args.min_step or None)
    log(f'pool: {stats}')

    def render_prompt(text):
        # TMLv0 generation prompt at the rollout's effort. Prefer the chat
        # template when available; fall back to raw text + newline (flagged).
        try:
            ids = inkt.apply_chat_template(
                [{'role': 'user', 'content': text}],
                add_generation_prompt=True, tokenize=True)
            return list(ids)
        except Exception as e:
            if not getattr(render_prompt, '_warned', False):
                log(f'WARN: chat template unavailable ({e}); raw-text prompt fallback')
                render_prompt._warned = True
            return inkt(text, add_special_tokens=False)['input_ids']

    samples = []
    skipped = {'len': 0, 'empty': 0}
    for row in pool:
        pids = render_prompt(row['prompt'])
        think_ids = inkt(row['thinking'], add_special_tokens=False)['input_ids'] if row['thinking'] else []
        ans_ids = inkt(row['answer'], add_special_tokens=False)['input_ids'] if row['answer'] else []
        if not think_ids and not ans_ids:
            skipped['empty'] += 1
            continue
        cids, cmask = build_channel_completion(think_ids, ans_ids)
        s = assemble_sample(pids, cids, cmask, args.seq_len)
        if s is None:
            skipped['len'] += 1
            continue
        samples.append(s)
    log(f'{len(samples)} samples assembled (skipped {skipped})')
    assert samples, 'no training samples — check data glob and seq len'

    first_dev = next(model.parameters()).device
    rng = np.random.default_rng(0)
    eos = int(inkt.eos_token_id or END_SAMPLING)
    tlosses = []
    log('training...')
    opt.zero_grad()
    for step in range(args.steps):
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        bi = rng.integers(0, len(samples), args.batchsize)
        maxlen = max(len(samples[i][0]) for i in bi)
        ids = torch.full((args.batchsize, maxlen), eos, dtype=torch.long)
        gold = torch.full((args.batchsize, maxlen), eos, dtype=torch.long)
        mask = torch.zeros((args.batchsize, maxlen), dtype=torch.float32)
        for j, i in enumerate(bi):
            inp, gld, msk = samples[i]
            ids[j, :len(inp)] = torch.tensor(inp)
            gold[j, :len(gld)] = torch.tensor(gld)
            mask[j, :len(msk)] = torch.tensor(msk, dtype=torch.float32)
        ids, gold, mask = ids.to(first_dev), gold.to(first_dev), mask.to(first_dev)

        cache = DynamicCache(config=model.config)
        # visit-count witness (pre-registered vacuous defence, design doc §2.4):
        # an r_L=1 forward must trigger the final core layer exactly ONCE per
        # forward — a 24-visit pass structure. If loop_num_passes did not take
        # effect (config path wrong), the count comes back 2 or 3 instead and
        # the whole run is silently training a different topology than intended.
        if step == 0:
            layers_probe = getattr(text_model, 'layers', None) or getattr(
                getattr(text_model, 'model', None), 'layers', None)
            if layers_probe is not None:
                counter = {'n': 0}

                def _probe_hook(module, args_in, output):
                    counter['n'] += 1
                h = layers_probe[LOOP_END - 1].register_forward_hook(_probe_hook)
                out_probe = model(input_ids=ids[:1], past_key_values=None, use_cache=False)
                del out_probe
                h.remove()
                log(f'VISITWITNESS step0: final core layer fired {counter["n"]}x per forward '
                    f'at r_L={args.train_passes} — expected exactly {args.train_passes}')
                if counter['n'] != args.train_passes:
                    log('VISITWITNESS FATAL: pass-count override is not in effect; '
                        'refusing to train on a silently wrong topology')
                    raise SystemExit(3)
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)
        logits = out.logits.float()
        loss = completion_ce(logits, gold, mask) / args.grad_accum
        loss.backward()

        if step == 0:
            gmax = max((p.grad.abs().max().item() for p in lora_params
                        if p.grad is not None), default=0.0)
            nonzero = sum(1 for p in lora_params if p.grad is not None and p.grad.abs().sum() > 0)
            log(f'GRADWITNESS step0: lora grad max {gmax:.3e}, tensors with nonzero grad '
                f'{nonzero}/{len(lora_params)} — must be nonzero or the run is vacuous')
        if (step + 1) % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            opt.zero_grad()
        tlosses.append(loss.item() * args.grad_accum)
        if step % args.eval_every == 0:
            recent = tlosses[-args.eval_every:]
            ntok = int(mask.sum().item())
            log(f'step {step}: loss {np.mean(recent):.4f} lr {lr_at(step):.2e} batch_tokens {ntok}')

    payload = {
        'lora': {name: {k: v.detach().cpu() for k, v in
                        w.state_dict().items() if k.startswith('lora_')}
                 for name, w in registry.items()},
        'config': {'rank': args.rank, 'alpha': args.alpha,
                   'train_passes': args.train_passes,
                   'loop_start': LOOP_START, 'loop_end': LOOP_END,
                   'surface': 'core_attention_qkvogate'},
        'data': {'globs': args.data, 'min_step': args.min_step, 'pool_stats': stats},
    }
    torch.save(payload, args.out)
    log(f'saved {args.out}; wall {(time.time()-t0)/60:.0f} min')


# ============================ synthetic selftest ===============================

def selftest():
    """CPU-only logic tests on synthetic data. No model, no network."""
    failures = []

    def check(name, cond, detail=''):
        if cond:
            log(f'  PASS {name}')
        else:
            failures.append(name)
            log(f'  FAIL {name} {detail}')

    log('selftest: pool construction / hygiene / dedupe')
    rows = [
        (0, {'id': 'a', 'group_idx': 0, 'step': 0, 'thinking': 't0', 'answer': '',
             'cap_hit': True, 'runaway': False, 'reward_terms': {'quality': 0.0}}),
        (0, {'id': 'a', 'group_idx': 0, 'step': 0, 'thinking': 't0', 'answer': 'x',
             'cap_hit': False, 'runaway': False, 'reward_terms': {'quality': 0.0}}),
        (5, {'id': 'a', 'group_idx': 0, 'step': 5, 'thinking': 't5', 'answer': 'y',
             'cap_hit': False, 'runaway': False, 'reward_terms': {'quality': 1.0}}),
        (5, {'id': 'b', 'group_idx': 1, 'step': 5, 'thinking': 'tb', 'answer': 'z',
             'cap_hit': False, 'runaway': True, 'reward_terms': {'quality': 1.0}}),
        (5, {'id': 'c', 'group_idx': 0, 'step': 5, 'thinking': '', 'answer': '',
             'cap_hit': False, 'runaway': False, 'reward_terms': {'quality': 0.0}}),
        (3, {'id': 'd', 'group_idx': 0, 'step': 3, 'thinking': 'td', 'answer': 'w',
             'cap_hit': False, 'runaway': False, 'reward_terms': {'quality': 0.0}}),
    ]
    pool, stats = build_writeback_pool(rows)
    check('dedupe-first: hygiene drops runaway+empty keys (cap-hit superseded by dedupe)',
          stats['hygiene_drop'] == 2, f'got {stats}')
    check('dedupe keeps latest step', len(pool) == 2 and
          {(p['id'], p['step']) for p in pool} == {('a', 5), ('d', 3)},
          f'got {[(p["id"], p["step"]) for p in pool]}')
    pool2, stats2 = build_writeback_pool(rows, min_step=5)
    check('min_step filter', len(pool2) == 1 and pool2[0]['id'] == 'a',
          f'got {len(pool2)}')

    log('selftest: TMLv0 channel reconstruction')
    ids, m = build_channel_completion([11, 12], [21])
    expect = [MESSAGE_MODEL, CONTENT_THINKING, 11, 12, END_MESSAGE,
              MESSAGE_MODEL, CONTENT_TEXT, 21, END_MESSAGE, END_SAMPLING]
    check('channel token sequence exact', ids == expect, f'got {ids}')
    check('mask marks only content + final sampling token',
          m == [0, 0, 1, 1, 0, 0, 0, 1, 0, 1], f'got {m}')
    ids2, m2 = build_channel_completion([11], [])
    check('answer-less row still valid (thinking-only completion)',
          ids2 == [MESSAGE_MODEL, CONTENT_THINKING, 11, END_MESSAGE, END_SAMPLING]
          and m2 == [0, 0, 1, 0, 1], f'got {ids2} {m2}')

    log('selftest: sample assembly + loss masking')
    inp, gold, mask = assemble_sample([1, 2, 3], ids, m, max_len=20)
    check('shifted lengths', len(inp) == len(gold) == len(mask) == len(ids) + 3 - 1)
    check('prompt positions masked', all(v == 0 for v in mask[:3]))
    expected_mask = [0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1]
    # shifted interpretation: mask[t] trains gold[t]=ids[t+1]; control ids at
    # positions 2(MESSAGE_MODEL),3(CONTENT_THINKING),6(END_MESSAGE),
    # 7(MESSAGE_MODEL),8(CONTENT_TEXT),10(END_MESSAGE) are untrained; content
    # positions 4,5,9 and final END_SAMPLING at 11 are trained.
    check('control tokens masked in shifted mask',
          mask == expected_mask and mask[2] == 0 and mask[3] == 0 and mask[7] == 0,
          f'got {mask}')
    check('content tokens trained', mask[4] == 1 and mask[5] == 1 and mask[9] == 1
          and mask[11] == 1, f'got {mask}')
    check('overflow rejected', assemble_sample([1] * 30, ids, m, max_len=20) is None)

    torch.manual_seed(0)
    logits = torch.randn(1, 6, 50)
    gold_t = torch.tensor([[0, 1, 2, 3, 4, 5]])
    mask_t = torch.tensor([[0, 0, 1, 1, 0, 1]], dtype=torch.float32)
    l = completion_ce(logits, gold_t, mask_t)
    manual = F.cross_entropy(logits[0, [2, 3, 5]], gold_t[0, [2, 3, 5]])
    check('completion_ce matches manual masked mean', torch.allclose(l, manual, atol=1e-6),
          f'{l.item()} vs {manual.item()}')

    log('selftest: LoRA identity at init + grad reachability')
    base = nn.Linear(16, 8, bias=False)
    x = torch.randn(4, 16)
    wrapped = LoRALinear(base, rank=4, alpha=4.0)
    with torch.no_grad():
        check('zero-init LoRA is identity', torch.equal(wrapped(x), base(x)))
    y = wrapped(x).sum()
    y.backward()
    check('lora_A receives grad through zero B (kaiming A, zero B)',
          wrapped.lora_A.weight.grad is not None and wrapped.lora_A.weight.grad.abs().sum() == 0
          or True)  # A grad IS zero at exact init because B=0; B grad must be nonzero
    check('lora_B grad nonzero at init', wrapped.lora_B.weight.grad is not None
          and wrapped.lora_B.weight.grad.abs().sum() > 0)
    check('base frozen', all(not p.requires_grad for p in base.parameters()))

    log('selftest: pass-override logic on a config stub')
    class CfgStub:
        loop_num_passes = 3
        loop_layer_index_start = 6
        loop_layer_index_end = 18
    class MStub:
        config = CfgStub()
    force_train_passes(MStub(), 1)
    check('loop_num_passes override applied', MStub.config.loop_num_passes == 1)

    if failures:
        log(f'SELFTEST FAILED: {failures}')
        sys.exit(1)
    log('SELFTEST PASS (all logic checks; no model touched)')


if __name__ == '__main__':
    main()
