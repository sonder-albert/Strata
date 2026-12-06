"""Loom stage-1 single-process multi-arm runner (v6) — quota-efficient.

vs the v5 subprocess-per-arm design:
  - ONE backbone load for all six arms (saves 5 x ~1037s of native-load
    quota tax per full pass — at T4 observed load times that is ~86 min
    of dead GPU time reclaimed per experiment round).
  - Same RNG discipline as v5: each arm re-seeds np.random.default_rng(0)
    before its sample loop, so every arm consumes the SAME sample order —
    loss curves remain directly comparable.
  - Patches/LoRA are uninstalled between arms (close() for patch classes,
    explicit orig-forward restore for LoRA), plus gc + empty_cache so no
    arm inherits memory pressure from its predecessor.
  - Zero-cross-contamination: each patched arm builds a FRESH bank (the
    generators are seeded inside the bank constructors).

Pre-registered comparability note: v5's per-arm subprocess boundary also
implied per-arm process RNG resets; v6 reproduces that exactly. The only
behavioral difference is allocator state, which does not enter the math.

Selftest discipline: run once per patched-arm KIND before training starts
(same payloads as v5). Any FAIL aborts before burning training time.

Usage (inside the kaggle kernel):
  python run_loom_singleproc.py --checkpoint CKPT --data DATA \
      --steps 300 --arms base,lora,headattn,headattn-topn,sidecar,headcar

Loss lines are logged as '[ARM] step N: loss X.XXXX' — parse with the same
verdict parser (it keys off '== phase 1: training arm=' headers which this
runner also emits).
"""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_loomsidecar_cloud as T
from depthkv_common import load_native_inkling, chunked_softcap_ce
from sparrow_ndim import split_optimizers


def log(*a):
    print(*a, flush=True)


# ---- crash-resume journaling (2026-12-07, ModelScope hard-kill survival) ----
# Cloud instances (ModelScope free tier esp.) hard-kill at wallclock limits.
# The verdict parser consumes stdout 'step N: loss' lines delimited by
# '== phase 1: training arm=' markers, so we mirror every training-relevant
# line into per-arm journal files and checkpoint full train state (bank +
# optimizer + numpy RNG position) at every eval-every boundary. On restart:
# completed arms are skipped, journaled lines are RE-EMITTED to stdout (the
# parser reconstructs full loss curves), and the in-progress arm resumes
# exactly at the checkpointed step — same sample stream, same optimizer state.
def journal_dir(args):
    return os.path.join(os.environ.get('LOOM_OUTDIR', '/kaggle/working'), 'loom_journal')

def journal_path(args, arm):
    return os.path.join(journal_dir(args), f'{arm}.log')

def ckpt_path(args, arm):
    return os.path.join(journal_dir(args), f'{arm}.ckpt.pt')

def jwrite(args, arm, line):
    os.makedirs(journal_dir(args), exist_ok=True)
    with open(journal_path(args, arm), 'a') as f:
        f.write(line + '\n')

def journal_read(path):
    try:
        return [l.strip() for l in open(path) if l.strip()]
    except Exception:
        return []


def train_arm(model, text_model, lm_head_w, samples, inkt, args, arm,
              first_dev, device):
    """Train one arm. Mutates the model with the arm's patch/LoRA and
    restores it afterwards. Returns nothing; loss lines go to stdout."""
    log(f'== phase 1: training arm={arm} policy=shared steps={args.steps} ==')
    jwrite(args, arm, f'== phase 1: training arm={arm} policy=shared steps={args.steps} ==')
    # per-arm torch reseed: reproduces v5's per-subprocess identical-init
    # discipline (each v5 arm was a fresh process with default torch RNG).
    # without this, single-process lora A / bank inits diverge across arms
    # in execution order — a silent comparability break.
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    rng = np.random.default_rng(0)  # identical sample order across arms
    patch = None
    bank = None
    lora_restore = []
    trainable = []

    layers = text_model.layers
    if arm in ('headcar', 'headcar-static'):
        bank = T.HeadcarBank(d_k=args.d_k, wrank=args.wrank).to(first_dev).float()
        patch = T.LoomHeadcarPatch(text_model, bank, pass_policy='shared')
    elif arm in ('headattn', 'headattn-topn'):
        bank = T.HeadAttnBank().to(first_dev).float()
        patch = T.LoomHeadAttnPatch(text_model, bank,
                                    topn=(args.topn if arm == 'headattn-topn' else 0))
    elif arm in ('sidecar', 'sidecar-static'):
        bank = T.SidecarBank(d_k=args.d_k, wrank=args.wrank).to(first_dev).float()
        patch = T.LoomSidecarPatch(text_model, bank, pass_policy='shared')

    if bank is not None:
        trainable = list(bank.parameters())
        if arm == 'sidecar-static':
            bank.read_port.requires_grad_(False)
        if arm == 'headcar-static':
            bank.read_dyn.requires_grad_(False)
        log(f'{arm} params: {bank.num_params()/1e6:.2f}M')
    elif arm == 'lora':
        n_sc = T.SidecarBank(d_k=args.d_k, wrank=args.wrank).num_params()
        rank = max(4, int(n_sc / (T.NUM_LOOP * 3 * 2 * T.D_HID)))
        log(f'lora control rank={rank} (param-matched to sidecar)')
        loras = []
        for ll in range(T.NUM_LOOP):
            layer = layers[T.LOOP_START + ll]
            for kind, lin in T._find_attn_projections(layer):
                din, dout = lin.in_features, lin.out_features
                A = nn.Parameter(torch.randn(din, rank, device=first_dev) * 0.02)
                B = nn.Parameter(torch.zeros(rank, dout, device=first_dev))
                loras += [A, B]
                orig_forward = lin.forward
                lora_restore.append((lin, orig_forward))

                def make_lora(orig_forward=orig_forward, A=A, B=B):
                    def fwd(x):
                        return orig_forward(x) + (x.float() @ A @ B).to(x.dtype)
                    return fwd
                lin.forward = make_lora()
        if not loras:
            log('FATAL: no attention q/k/v projections discovered — LoRA control impossible')
            return
        trainable = loras
        log(f'lora params: {sum(p.numel() for p in loras)/1e6:.2f}M')
    else:
        log('arm=base: no patch, loss anchor only')

    # muon-family optimizer rule (user standing order): matrices -> SparrowND,
    # gains/vectors -> AdamW. Uniform across arms so intra-experiment
    # comparability holds; v5 (pure AdamW) truncated curves are not
    # cross-comparable with v6 — v6 is the self-contained confirmation round.
    if bank is not None:
        opts = split_optimizers(list(bank.named_parameters()), args.lr)
    elif trainable:
        opts = split_optimizers([(f'lora{i}', p) for i, p in enumerate(trainable)], args.lr)
    else:
        opts = []
    # crash-resume: if a checkpoint exists for this arm, restore train state
    # and fast-forward the numpy sample rng to the checkpointed position.
    # The re-emission of journaled loss lines happens in main() BEFORE this
    # call, so stdout already carries the prefix; here we only continue it.
    resume_step = 0
    ckpt_file = ckpt_path(args, arm)
    if os.path.exists(ckpt_file):
        try:
            ck = torch.load(ckpt_file, map_location=first_dev, weights_only=False)
            if bank is not None and 'bank' in ck:
                bank.load_state_dict(ck['bank'])
            elif trainable and 'lora_flat' in ck:
                flat = torch.cat([p.detach().reshape(-1) for p in trainable])
                saved = ck['lora_flat'].to(flat.device)
                assert saved.numel() == flat.numel(), 'lora flat size mismatch'
                off = 0
                for p in trainable:
                    n = p.numel()
                    p.data.copy_(saved[off:off+n].reshape(p.shape).to(p.dtype))
                    off += n
            if opts and 'opt_states' in ck:
                for o, st in zip(opts, ck['opt_states']):
                    try:
                        o.load_state_dict(st)
                    except Exception as e:
                        log(f'[resume] optimizer state restore partial: {str(e)[:60]}')
            if 'rng_state' in ck:
                rng.bit_generator.state = ck['rng_state']
            resume_step = int(ck.get('step', 0))
            log(f'[resume] arm={arm} restored at step {resume_step} (bank+opt+rng)')
        except Exception as e:
            log(f'[resume] checkpoint load failed ({str(e)[:80]}) — arm restarts from scratch')
            resume_step = 0
    eos = int(inkt.eos_token_id or 0)
    micro_bs = max(1, int(os.environ.get('LOOM_MICRO_BATCH', '1')))

    from transformers import DynamicCache
    tlosses = []
    t0 = time.time()
    for step in range(resume_step, args.steps):
        bi = rng.integers(0, len(samples), args.batchsize)
        loss_sum = 0.0
        n_micro = 0
        for mb0 in range(0, len(bi), micro_bs):
            mb = list(bi[mb0:mb0 + micro_bs])
            maxlen = max(len(samples[i]) for i in mb)
            ids = torch.full((len(mb), maxlen), eos, dtype=torch.long)
            for j, i in enumerate(mb):
                ids[j, :len(samples[i])] = torch.tensor(samples[i])
            ids = ids.to(first_dev)
            inp, gold = ids[:, :-1], ids[:, 1:]
            if patch is not None:
                patch.reset()
            cache = DynamicCache(config=model.config)
            hiddens = text_model(input_ids=inp, cache=cache, use_cache=True).last_hidden_state
            mloss = chunked_softcap_ce(
                hiddens.reshape(-1, hiddens.shape[-1]), lm_head_w,
                gold.reshape(-1), softcap=30.0, ignore_index=eos)
            loss_sum = loss_sum + float(mloss.detach().item())
            n_micro += 1
            if opts:
                (mloss / len(range(0, len(bi), micro_bs))).backward()
        loss = loss_sum / max(n_micro, 1)
        if opts:
            for o in opts:
                o.step()
                o.zero_grad()
        tlosses.append(loss)
        if torch.cuda.is_available() and step <= 2:
            peak = torch.cuda.max_memory_allocated() / 1e9
            cur = torch.cuda.memory_allocated() / 1e9
            log(f'[mem] step {step}: peak {peak:.2f}GB current {cur:.2f}GB '
                f'(T4 budget 14.56GB, headroom {14.56 - peak:.2f}GB)')
        if step % args.eval_every == 0:
            recent = tlosses[-args.eval_every:]
            extra = ''
            if bank is not None:
                gg = getattr(bank, 'gate_read', None)
                if gg is None:
                    gg = getattr(bank, 'gate_inject', None)
                if gg is not None:
                    extra = f' |g|max {gg.abs().max().item():.4f}'
            line = f'step {step}: loss {np.mean(recent):.4f}{extra}'
            log(line)
            jwrite(args, arm, line)
            # checkpoint full train state at every journal boundary — cost is a
            # few MB write per eval-every steps, buys exact resume after hard-kill
            if opts:
                try:
                    ck = {'step': step + 1, 'rng_state': rng.bit_generator.state,
                          'opt_states': [o.state_dict() for o in opts]}
                    if bank is not None:
                        ck['bank'] = {k: v.cpu() for k, v in bank.state_dict().items()}
                    elif trainable:
                        ck['lora_flat'] = torch.cat([p.detach().reshape(-1).cpu() for p in trainable])
                    os.makedirs(journal_dir(args), exist_ok=True)
                    torch.save(ck, ckpt_path(args, arm) + '.tmp')
                    os.replace(ckpt_path(args, arm) + '.tmp', ckpt_path(args, arm))
                except Exception as e:
                    log(f'[journal] checkpoint write failed (non-fatal): {str(e)[:60]}')
        # quota guard: honor a wallclock cap so a truncated run still ends
        # after emitting its final loss lines rather than mid-arm silence
        if args.max_arm_minutes > 0 and (time.time() - t0) / 60 > args.max_arm_minutes:
            log(f'arm={arm} wallclock cap hit at step {step} — ending arm early')
            break

    # post-training diversity probe (2026-12-06, pre-registration section 三-2
    # requirement): measure the TRAINED router's entity usage on fixed probe
    # batches BEFORE teardown, so a negative verdict can be attributed to
    # mechanism vs degenerate routing. Deterministic: first probe_batches
    # samples, torch.no_grad (required — counting lives inside the checkpointed
    # read block). Cost ~probe_batches forward passes per headattn arm.
    if patch is not None and hasattr(patch, 'probe_enabled') and args.probe_batches > 0:
        patch.probe_enabled = True
        patch.sel_count = [dict() for _ in range(patch.n_loop)]
        patch.entropy_sum = [0.0] * patch.n_loop
        patch.entropy_n = [0] * patch.n_loop
        with torch.no_grad():
            for pb in range(args.probe_batches):
                i = pb % len(samples)
                ids = torch.tensor([samples[i]], dtype=torch.long).to(first_dev)
                inp = ids[:, :-1]
                patch.reset()
                cache = DynamicCache(config=model.config)
                text_model(input_ids=inp, cache=cache, use_cache=True)
        patch.probe_enabled = False
        # aggregate: effective entities (exp of entropy of normalized usage),
        # dead fraction, top-1 entity mass share
        import math
        total_sel = {}
        ent_all, ent_n = 0.0, 0
        for ll in range(patch.n_loop):
            for ei, c in patch.sel_count[ll].items():
                total_sel[ei] = total_sel.get(ei, 0.0) + c
            ent_all += patch.entropy_sum[ll]
            ent_n += patch.entropy_n[ll]
        tot = sum(total_sel.values())
        n_entities = len(total_sel)
        if tot > 0 and n_entities > 0:
            probs = sorted((c / tot for c in total_sel.values()), reverse=True)
            h = -sum(p * math.log(p + 1e-12) for p in probs)
            eff = math.exp(h)
            top1 = probs[0]
            top5 = sum(probs[:5])
            # dead-entity fraction is relative to entities WRITTEN during probe
            # (not the theoretical 864): entities never selected but present.
            dline = (f'[diversity] arm={arm}: entities_touched={n_entities} '
                     f'effective={eff:.1f} top1_share={top1:.3f} top5_share={top5:.3f} '
                     f'mean_router_entropy={(ent_all/max(ent_n,1)):.3f} '
                     f'probe_batches={args.probe_batches}')
            log(dline)
            jwrite(args, arm, dline)
        else:
            log(f'[diversity] arm={arm}: no selections recorded (gate never opened?)')

    # teardown: restore pristine forwards before the next arm
    if patch is not None:
        patch.close()
    for lin, orig in lora_restore:
        lin.forward = orig
    if bank is not None and trainable:
        torch.save({'bank': bank.state_dict(), 'arm': arm,
                    'steps_done': len(tlosses)},
                   os.path.join(os.environ.get('LOOM_OUTDIR', '/kaggle/working'),
                                f'loom_{arm}.pt'))
    del opts, bank, patch, trainable
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    doneline = f'arm={arm} done; wall {(time.time()-t0)/60:.0f} min, steps={len(tlosses)}'
    log(doneline)
    jwrite(args, arm, doneline)
    # terminal marker: arm complete — remove the resume checkpoint so a restart
    # does not redo a finished arm, and leave the journal as the durable record
    try:
        if os.path.exists(ckpt_path(args, arm)):
            os.remove(ckpt_path(args, arm))
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--seq-len', type=int, default=512)
    ap.add_argument('--batchsize', type=int, default=4)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--eval-every', type=int, default=50)
    ap.add_argument('--d-k', type=int, default=16)
    ap.add_argument('--wrank', type=int, default=64)
    ap.add_argument('--topn', type=int, default=16)
    ap.add_argument('--arms', default='base,lora,headattn,headattn-topn,sidecar,headcar')
    ap.add_argument('--max-arm-minutes', type=int, default=0,
                    help='wallclock cap per arm (0=off); truncated arms emit final lines')
    ap.add_argument('--probe-batches', type=int, default=3,
                    help='post-training diversity probe batches per headattn arm (0=off)')
    ap.add_argument('--total-hours', type=float, default=0.0,
                    help='overall wallclock budget across all arms (0=off); arms starting with '
                         'less than 20%% of budget left are skipped (truncation declared)')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()
    cands = [os.path.join(args.checkpoint, 'model-00001-of-00001.safetensors'),
             os.path.join(args.checkpoint, 'model.safetensors')]
    ckpt_file = next((c for c in cands if os.path.exists(c)), None)
    assert ckpt_file, 'no single-file safetensors — need raw nvfp4 layout'
    model, missing, unexpected, expert_bytes = T.load_native_inkling(ckpt_file, args.checkpoint, device) \
        if hasattr(T, 'load_native_inkling') else load_native_inkling(ckpt_file, args.checkpoint, device)
    bad = [m for m in missing if 'rotary' not in m and 'inv_freq' not in m]
    if bad:
        log(f'FATAL: {len(bad)} params have no checkpoint source:', bad[:12])
        sys.exit(31)
    for p in model.parameters():
        p.requires_grad_(False)
    log(f'backbone loaded ONCE in {time.time()-t0:.0f}s — six arms share it '
        f'(v5 would have paid this 10x: 4 selftests + 6 arms)')

    inner = model.model if hasattr(model, 'model') else model
    text_model = getattr(inner, 'language_model', None) or getattr(inner, 'llm', None) or inner
    lm_head = getattr(model, 'lm_head', None) or getattr(model.model, 'lm_head', None)
    lm_head_w = lm_head.weight
    first_dev = next(model.parameters()).device

    # phase 0: selftest per patched arm kind — same admission gates as v5
    log('== phase 0: selftest admission gates ==')
    def mk(arm):
        def make_patch():
            if arm in ('headcar', 'headcar-static'):
                bank = T.HeadcarBank(d_k=args.d_k, wrank=args.wrank).to(first_dev).float()
                return bank, T.LoomHeadcarPatch(text_model, bank, pass_policy='shared')
            if arm in ('headattn', 'headattn-topn'):
                bank = T.HeadAttnBank().to(first_dev).float()
                return bank, T.LoomHeadAttnPatch(text_model, bank,
                                                 topn=(args.topn if arm == 'headattn-topn' else 0))
            bank = T.SidecarBank(d_k=args.d_k, wrank=args.wrank).to(first_dev).float()
            return bank, T.LoomSidecarPatch(text_model, bank, pass_policy='shared')
        return make_patch

    selftest_arms = sorted({('sidecar' if a.startswith('sidecar') else
                             'headcar' if a.startswith('headcar') else
                             'headattn' if a.startswith('headattn') else a)
                            for a in args.arms.split(',')} - {'base', 'lora'})
    # note: topn vs dense share the bank machinery; one admission per family
    # suffices for integration wiring, the topn mask is exercised in training.
    for arm in selftest_arms:
        ok = T.selftest(model, first_dev, mk(arm))
        if not ok:
            log(f'SELFTEST FAIL arm={arm} — aborting before burning training time')
            sys.exit(4)
        log(f'selftest PASS arm={arm}')
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # data
    texts = []
    with open(args.data) as f:
        for line in f:
            try:
                texts.append(json.loads(line)['text'])
            except Exception:
                texts.append(line.strip())
    from transformers import AutoTokenizer
    inkt = AutoTokenizer.from_pretrained(args.checkpoint)
    samples = []
    for t in texts:
        ids = inkt(t, add_special_tokens=False)['input_ids'][:args.seq_len + 1]
        if len(ids) > 33:
            samples.append(ids)
        if len(samples) >= args.batchsize * 200:
            break
    log(f'{len(samples)} samples')

    main_t0 = time.time()
    for arm in [a.strip() for a in args.arms.split(',')]:
        if args.total_hours > 0:
            spent_h = (time.time() - main_t0) / 3600.0
            remain = args.total_hours - spent_h
            if remain < args.total_hours * 0.2:
                log(f'[budget] only {remain:.1f}h of {args.total_hours}h left — skipping remaining arms starting at {arm} (truncation declared)')
                break
        jlines = journal_read(journal_path(args, arm))
        if any(l.startswith(f'arm={arm} done') for l in jlines):
            # completed in a previous life: re-emit the full journal so stdout
            # carries the complete curve for the parser, then skip training
            log(f'[resume] arm={arm} already complete — re-emitting journal, skipping')
            for l in jlines:
                log(l)
            continue
        # in-progress arm: re-emit journaled prefix so stdout reconstruction
        # is lossless, then train_arm picks up at the checkpointed step
        for l in jlines:
            if l.startswith('step ') or l.startswith('== phase 1') or l.startswith('[diversity]'):
                log(l)
        train_arm(model, text_model, lm_head_w, samples, inkt, args, arm, first_dev, device)
    log('ALL ARMS DONE')


if __name__ == '__main__':
    main()
