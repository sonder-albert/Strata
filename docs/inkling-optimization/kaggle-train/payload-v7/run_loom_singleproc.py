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


def compute_key_stats(patch):
    """Key-distribution monitor metrics from the CURRENT registry snapshot
    (design 4.3). Computed post-forward OUTSIDE the checkpointed read block —
    call only under no_grad probe conditions. Returns dict of floats."""
    import math
    keys = patch.registry_keys
    owner = patch.registry_owner
    out = {'pairwise_cos': float('nan'), 'effective_rank': float('nan'),
           'xpass_cos': float('nan'), 'n_written': len(keys)}
    if len(keys) < 2:
        return out
    # canonical entity key: mean over batch and token positions
    Kc = torch.stack([k.float().mean(dim=(0, 1)) for k in keys], dim=0)  # [E, kd]
    Kn = torch.nn.functional.normalize(Kc, dim=-1)
    sim = Kn @ Kn.T
    E = sim.shape[0]
    offdiag = (sim.sum() - torch.diag(sim).sum()) / max(E * (E - 1), 1)
    out['pairwise_cos'] = float(offdiag)
    try:
        sv = torch.linalg.svdvals(Kc)
        p = sv / sv.sum().clamp_min(1e-12)
        h = -(p * (p + 1e-12).log()).sum()
        out['effective_rank'] = float(torch.exp(h))
    except Exception:
        pass
    # cross-pass same-position entity cosine (design 4.3 item 5, wave70 list 5):
    # attention entities grouped by (loop_layer, head), cosine across passes
    groups = {}
    for e, (pidx, ll, hh) in enumerate(owner):
        if hh >= 0:
            groups.setdefault((ll, hh), {})[pidx] = e
    cs, cn = 0.0, 0
    for g in groups.values():
        if len(g) >= 2:
            idxs = sorted(g.values())
            sub = Kn[idxs]
            s = sub @ sub.T
            n = len(idxs)
            cs += float((s.sum() - torch.diag(s).sum()) / max(n * (n - 1), 1))
            cn += 1
    if cn:
        out['xpass_cos'] = cs / cn
    return out


def run_probe_passes(patch, model, text_model, samples, first_dev, n_batches):
    """no_grad monitor forward passes over the fixed probe batch (first
    n_batches samples, v6 diversity-probe discipline). Feeds the in-block
    probe counters; training forward itself never counts anything."""
    from transformers import DynamicCache
    patch.probe_enabled = True
    patch.sel_count = [dict() for _ in range(patch.n_loop)]
    patch.entropy_sum = [0.0] * patch.n_loop
    patch.entropy_norm_sum = [0.0] * patch.n_loop
    patch.entropy_n = [0] * patch.n_loop
    with torch.no_grad():
        for pb in range(n_batches):
            i = pb % len(samples)
            ids = torch.tensor([samples[i]], dtype=torch.long).to(first_dev)
            inp = ids[:, :-1]
            patch.reset()
            cache = DynamicCache(config=model.config)
            text_model(input_ids=inp, cache=cache, use_cache=True)
    patch.probe_enabled = False


def diversity_report(patch, arm, probe_batches, step=None):
    """Format the [diversity] line. v6 field order preserved, v7 fields
    appended at the end (design 10.4 backward-compat rule)."""
    import math
    total_sel = {}
    ent_all, entn_all, ent_n = 0.0, 0.0, 0
    for ll in range(patch.n_loop):
        for ei, c in patch.sel_count[ll].items():
            total_sel[ei] = total_sel.get(ei, 0.0) + c
        ent_all += patch.entropy_sum[ll]
        entn_all += patch.entropy_norm_sum[ll]
        ent_n += patch.entropy_n[ll]
    tot = sum(total_sel.values())
    n_entities = len(total_sel)
    stats = compute_key_stats(patch)
    dead = 1.0 - (n_entities / max(stats['n_written'], 1)) if stats['n_written'] else float('nan')
    hbar = entn_all / max(ent_n, 1)
    prefix = f'[diversity] arm={arm}' + (f' step={step}:' if step is not None else ':')
    if tot > 0 and n_entities > 0:
        probs = sorted((c / tot for c in total_sel.values()), reverse=True)
        h = -sum(p * math.log(p + 1e-12) for p in probs)
        eff = math.exp(h)
        line = (f'{prefix} entities_touched={n_entities} '
                f'effective={eff:.1f} top1_share={probs[0]:.3f} top5_share={sum(probs[:5]):.3f} '
                f'mean_router_entropy={(ent_all/max(ent_n,1)):.3f} '
                f'probe_batches={probe_batches} '
                f'hbar_norm={hbar:.3f} dead_fraction={dead:.3f} '
                f'key_pairwise_cos={stats["pairwise_cos"]:.4f} '
                f'key_eff_rank={stats["effective_rank"]:.2f} '
                f'xpass_cos={stats["xpass_cos"]:.4f}')
    else:
        line = f'{prefix} no selections recorded (gate never opened?)'
    return line, hbar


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
    elif arm.startswith('headattn'):
        is_topn = arm in ('headattn-topn', 'headattn-ffn-topn')
        ffn = arm.startswith('headattn-ffn')
        bank = T.HeadAttnBank(ffn_enabled=ffn).to(first_dev).float()
        bank.to_shadow(first_dev)
        sched = T.RouterSchedule(
            warmup=args.warmup_steps, gate_ramp=args.gate_ramp,
            tau0=args.tau0, gumbel0=args.gumbel0,
            temp_restart=args.temp_restart)
        patch = T.LoomHeadAttnPatch(
            text_model, bank,
            topn=(args.topn if is_topn else 0),
            write_keys=args.write_keys,
            key_rmsnorm=not args.no_key_rmsnorm,
            use_pass_emb=not args.no_pass_emb,
            commit_beta=args.commit_beta,
            sched=sched, ffn_enabled=ffn)
        if args.write_keys == 'frozen':
            # frozen-keys control arm: v6 random-projection semantics, write_k
            # explicitly frozen (design 10.3, same discipline as sidecar-static)
            bank.write_k.requires_grad_(False)
        log(f'headattn v7 cfg: write_keys={args.write_keys} rmsnorm={not args.no_key_rmsnorm} '
            f'pass_emb={not args.no_pass_emb} beta={args.commit_beta} '
            f'warmup={args.warmup_steps} ramp={args.gate_ramp} restart={args.temp_restart} ffn={ffn}')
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
        # 2026-12-07 fix: rank solved from DISCOVERED dims — Inkling q is
        # 2304x3072, k/v are 2304x1024; the din==dout formula under-sized
        # the param-matched control by ~13%.
        dim_sum = 0
        n_projs = 0
        for ll in range(T.NUM_LOOP):
            layer = layers[T.LOOP_START + ll]
            for kind, lin in T._find_attn_projections(layer):
                dim_sum += lin.in_features + lin.out_features
                n_projs += 1
        assert n_projs == T.NUM_LOOP * 3, f'lora discovery incomplete: {n_projs}'
        rank = max(4, int(n_sc / dim_sum))
        log(f'lora control rank={rank} (param-matched to sidecar, dim_sum={dim_sum})')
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
        opts = split_optimizers([(n, p) for n, p in bank.named_parameters()
                                 if p.requires_grad], args.lr)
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
            if 'torch_rng_state' in ck:
                torch.set_rng_state(ck['torch_rng_state'].cpu())
                if torch.cuda.is_available() and 'torch_cuda_rng_state' in ck:
                    torch.cuda.set_rng_state(ck['torch_cuda_rng_state'].cpu())
            # v7 crash-resume fields (design 10.2): missing keys fall back to
            # fresh-init semantics — journal format is backward compatible,
            # v6 checkpoints load as a from-scratch schedule.
            if bank is not None and hasattr(bank, 'Wk_shadow') and 'Wk_shadow' in ck:
                bank.Wk_shadow = ck['Wk_shadow'].to(first_dev).float()
                bank.ema_steps_done = int(ck.get('ema_steps_done', resume_step))
            if patch is not None and hasattr(patch, 'sched') and 'sched_state' in ck:
                patch.sched.load_state_dict(ck['sched_state'])
            resume_step = int(ck.get('step', 0))
            extra = '+v7sched' if 'sched_state' in ck else ''
            log(f'[resume] arm={arm} restored at step {resume_step} (bank+opt+rng{extra})')
        except Exception as e:
            log(f'[resume] checkpoint load failed ({str(e)[:80]}) — arm restarts from scratch')
            resume_step = 0
    eos = int(inkt.eos_token_id or 0)
    micro_bs = max(1, int(os.environ.get('LOOM_MICRO_BATCH', '1')))

    from transformers import DynamicCache
    tlosses = []
    t0 = time.time()
    for step in range(resume_step, args.steps):
        if patch is not None and hasattr(patch, 'set_step'):
            patch.set_step(step)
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
                n_mb = len(range(0, len(bi), micro_bs))
                # v7 commitment loss (design 2.2): accumulated per read site
                # during this forward, drained here into the same backward.
                # Only active in ema write mode; frozen mode never appends.
                commit = None
                if patch is not None and hasattr(patch, 'drain_commit'):
                    commit = patch.drain_commit()
                total = mloss if commit is None else (mloss + args.commit_beta * commit)
                (total / n_mb).backward()
        loss = loss_sum / max(n_micro, 1)
        if opts:
            for o in opts:
                o.step()
                o.zero_grad()
            # v7 shadow-EMA tick: post-opt.step, frequency-throttled
            # (design 2.2). In frozen mode the shadow is never consulted.
            if bank is not None and hasattr(bank, 'ema_update') and args.write_keys == 'ema':
                bank.ema_update(args.ema_lambda, args.ema_freq)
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
            # v7 monitor pass at every eval boundary (design 4.3): the ONLY
            # collection channel for the restart-trigger entropy input; all
            # counting happens in no_grad probe passes, training math untouched.
            hbar = None
            if (patch is not None and hasattr(patch, 'entropy_norm_sum')
                    and args.probe_batches > 0):
                run_probe_passes(patch, model, text_model, samples, first_dev,
                                 args.probe_batches)
                entn_all = sum(patch.entropy_norm_sum)
                ent_n = max(sum(patch.entropy_n), 1)
                hbar = entn_all / ent_n
                if hasattr(patch, 'sched'):
                    ev = patch.sched.maybe_restart(step, hbar)
                    if ev == 'restart':
                        rline = (f'[temp-restart] arm={arm} step={step}: Hbar={hbar:.3f} < '
                                 f'{patch.sched.restart_thresh} — restart '
                                 f'{patch.sched.restart_count}/{patch.sched.max_restarts}, '
                                 f'tau reset to {patch.sched.tau0}')
                        log(rline)
                        jwrite(args, arm, rline)
                    elif ev == 'collapse-fail':
                        cline = (f'[collapse-resistant-fail] arm={arm} step={step}: '
                                 f'Hbar={hbar:.3f} after {patch.sched.max_restarts} restarts '
                                 f'— STE mismatch attribution (preregistration 三-3)')
                        log(cline)
                        jwrite(args, arm, cline)
                dline, _ = diversity_report(patch, arm, args.probe_batches, step=step)
                log(dline)
                jwrite(args, arm, dline)
            line = f'step {step}: loss {np.mean(recent):.4f}{extra}'
            log(line)
            jwrite(args, arm, line)
            # checkpoint full train state at every journal boundary — cost is a
            # few MB write per eval-every steps, buys exact resume after hard-kill
            if opts:
                try:
                    ck = {'step': step + 1, 'rng_state': rng.bit_generator.state,
                          'torch_rng_state': torch.get_rng_state(),
                          'opt_states': [o.state_dict() for o in opts]}
                    if torch.cuda.is_available():
                        ck['torch_cuda_rng_state'] = torch.cuda.get_rng_state()
                    if bank is not None:
                        ck['bank'] = {k: v.cpu() for k, v in bank.state_dict().items()}
                        # v7 explicit-serialization fields (design 10.2): the
                        # shadow is not a parameter/buffer, the restart count
                        # is stateful — neither is reconstructible from step.
                        if hasattr(bank, 'Wk_shadow'):
                            ck['Wk_shadow'] = bank.Wk_shadow.cpu()
                            ck['ema_steps_done'] = bank.ema_steps_done
                    elif trainable:
                        ck['lora_flat'] = torch.cat([p.detach().reshape(-1).cpu() for p in trainable])
                    if patch is not None and hasattr(patch, 'sched'):
                        ck['sched_state'] = patch.sched.state_dict()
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

    # post-training diversity probe (v6 discipline, extended v7 fields):
    # fixed probe batch, no_grad, BEFORE teardown. The per-eval-boundary
    # monitor passes already produce stepped [diversity] lines; this final
    # line carries the trained end-state router for the verdict parser.
    if patch is not None and hasattr(patch, 'probe_enabled') and args.probe_batches > 0:
        run_probe_passes(patch, model, text_model, samples, first_dev,
                         args.probe_batches)
        dline, _ = diversity_report(patch, arm, args.probe_batches)
        log(dline)
        jwrite(args, arm, dline)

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
    # ---- v7 stage-2 flags (loom-v7-stage2-design.md). CLI-compat discipline:
    # defaults reproduce v6 bitwise except key RMSNorm (the one declared v7
    # default difference, revertible via --no-key-rmsnorm). --v7-recipe flips
    # the whole design-default router+write recipe on in one flag.
    v7recipe = '--v7-recipe' in sys.argv
    ap.add_argument('--v7-recipe', action='store_true',
                    help='enable the full design-default v7 recipe: warmup 50, gate ramp 20, '
                         'tau0 2.0, gumbel 0.5, commit-beta 0.25, ema write keys, temp-restart')
    ap.add_argument('--write-keys', choices=['frozen', 'ema'],
                    default='ema' if v7recipe else 'frozen',
                    help='write end mode: frozen = v6 random-projection control, '
                         'ema = shadow-EMA throttled trainable keys (design 2.2)')
    ap.add_argument('--ema-lambda', type=float, default=0.999)
    ap.add_argument('--ema-freq', type=int, default=100)
    ap.add_argument('--commit-beta', type=float, default=0.25 if v7recipe else 0.0,
                    help='commitment loss coefficient (design 2.2); live only in ema mode')
    ap.add_argument('--no-key-rmsnorm', action='store_true',
                    help='revert to v6 raw keys (v7 default is RMSNorm keys, design 4.1)')
    ap.add_argument('--no-pass-emb', action='store_true',
                    help='disable the zero-init pass-index embedding (design 5.2 ablation)')
    ap.add_argument('--warmup-steps', type=int, default=50 if v7recipe else 0,
                    help='dense-warmup steps for topn arms (design 3.1); 0 = v6 behavior')
    ap.add_argument('--gate-ramp', type=int, default=20 if v7recipe else 0,
                    help='lambda_open ramp steps (design 3.1); 0 = fully open always (v6)')
    ap.add_argument('--tau0', type=float, default=2.0, help='initial router temperature')
    ap.add_argument('--gumbel0', type=float, default=0.5 if v7recipe else 0.0,
                    help='initial Gumbel noise scale, warmup-only (design 3.1)')
    ap.add_argument('--temp-restart', action='store_true', default=v7recipe,
                    help='temperature-restart collapse escape (design 3.3)')
    ap.add_argument('--no-temp-restart', action='store_false', dest='temp_restart')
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
            if arm.startswith('headattn'):
                is_topn = 'topn' in arm
                ffn = arm.startswith('headattn-ffn')
                bank = T.HeadAttnBank(ffn_enabled=ffn).to(first_dev).float()
                bank.to_shadow(first_dev)
                sched = T.RouterSchedule(
                    warmup=args.warmup_steps, gate_ramp=args.gate_ramp,
                    tau0=args.tau0, gumbel0=args.gumbel0,
                    temp_restart=args.temp_restart)
                return bank, T.LoomHeadAttnPatch(
                    text_model, bank,
                    topn=(args.topn if is_topn else 0),
                    write_keys=args.write_keys,
                    key_rmsnorm=not args.no_key_rmsnorm,
                    use_pass_emb=not args.no_pass_emb,
                    commit_beta=args.commit_beta,
                    sched=sched, ffn_enabled=ffn)
            bank = T.SidecarBank(d_k=args.d_k, wrank=args.wrank).to(first_dev).float()
            return bank, T.LoomSidecarPatch(text_model, bank, pass_policy='shared')
        return make_patch

    selftest_arms = sorted({('sidecar' if a.startswith('sidecar') else
                             'headcar' if a.startswith('headcar') else
                             'headattn-ffn' if a.startswith('headattn-ffn') else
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
