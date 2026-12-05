#!/usr/bin/env python3
"""ctrlgate_fold.py - fold a trained ctrlgate pass-bias adapter into the
Metal engine's sidecar format (safetensors, fp32, one tensor).

Input:  ctrlgate_adapter.pt as saved by train_ctrlgate_cloud.py:
            {'pass_bias': {'bias': fp32 [4,12,2,2,2304]}, 'config': {...}}
Output: safetensors with a single tensor `bias` in the bank's exact
        C-order layout (no reordering needed - the fold is a format
        conversion, not a transpose):

            bias[kind][loop_layer][pass_slot][gate][channel]
            kind       0=q(controllers.attn) 1=k 2=v 3=mlp
            loop_layer 0..11  (physical layers 6..17)
            pass_slot  0=pass-1 messages, 1=pass-2 messages
            gate       0=forget 1=message
            channel    0..2303 (hidden dim, contiguous innermost)

The engine adds bias[slot] to the pre-tanh fp32 logit of each controller
gain/forget pair on messaged passes; see
docs/inkling-optimization/kaggle-train/ctrlgate-engine-integration.md.

Usage:
    ctrlgate_fold.py adapter.pt out.safetensors
    ctrlgate_fold.py --selftest out.safetensors   # synthetic round-trip
"""
import argparse
import json
import struct
import sys

EXPECTED_SHAPE = (4, 12, 2, 2, 2304)
NUMEL = 1
for _d in EXPECTED_SHAPE:
    NUMEL *= _d  # 4*12*2*2*2304 = 442368 fp32 values = 1769472 bytes


def write_safetensors_f32(path, name, shape, raw_bytes):
    """Minimal safetensors writer: one F32 tensor, C-contiguous."""
    nbytes = len(raw_bytes)
    header = {
        name: {
            "dtype": "F32",
            "shape": list(shape),
            "data_offsets": [0, nbytes],
        }
    }
    hj = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # safetensors: header starts with '{', pad with trailing spaces to 8-byte
    # alignment of the data section.
    pad = (8 - (8 + len(hj)) % 8) % 8
    hj += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        f.write(raw_bytes)


def load_adapter_bias(pt_path):
    """Load the adapter .pt and return (fp32 bytes, config dict, stats)."""
    try:
        import torch
    except ImportError:
        sys.exit("torch is required to read ctrlgate_adapter.pt "
                 "(pytorch_venv: /opt/anaconda3/envs/pytorch_venv)")
    obj = torch.load(pt_path, map_location="cpu", weights_only=True)
    if not isinstance(obj, dict) or "pass_bias" not in obj:
        sys.exit(f"{pt_path}: missing top-level 'pass_bias' key")
    sd = obj["pass_bias"]
    if "bias" not in sd:
        sys.exit(f"{pt_path}: pass_bias state_dict has no 'bias' tensor "
                 f"(keys: {sorted(sd.keys())})")
    t = sd["bias"]
    if tuple(t.shape) != EXPECTED_SHAPE:
        sys.exit(f"{pt_path}: bias shape {tuple(t.shape)} != {EXPECTED_SHAPE}")
    if t.dtype != torch.float32:
        print(f"[ctrlgate_fold] WARNING: bias dtype {t.dtype} -> cast to fp32",
              file=sys.stderr)
        t = t.float()
    t = t.detach().contiguous()
    cfg = obj.get("config", {})
    stats = {
        "abs_max": float(t.abs().max().item()),
        "abs_mean": float(t.abs().mean().item()),
        "nonzero": int((t != 0).sum().item()),
    }
    return t.numpy().astype("<f4").tobytes(), cfg, stats


def validate_config(cfg):
    """Sanity-check the saved config dict against the engine contract."""
    warn = []
    if cfg:
        if cfg.get("loop_start") != 6 or cfg.get("loop_end") != 18:
            warn.append(f"unexpected loop range {cfg.get('loop_start')}.."
                        f"{cfg.get('loop_end')} (engine expects 6..18)")
        if cfg.get("num_passes") != 3:
            warn.append(f"num_passes={cfg.get('num_passes')} (engine contract "
                        f"is the fixed 3-pass checkpoint)")
        if tuple(cfg.get("gate_kinds", ())) != ("q", "k", "v", "mlp"):
            warn.append(f"gate_kinds={cfg.get('gate_kinds')} "
                        f"(expected ('q','k','v','mlp'))")
        if cfg.get("d_hid") != 2304:
            warn.append(f"d_hid={cfg.get('d_hid')} (expected 2304)")
    return warn


def read_back(path):
    """Minimal safetensors reader for the round-trip check."""
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen))
        info = header["bias"]
        assert info["dtype"] == "F32", info
        assert tuple(info["shape"]) == EXPECTED_SHAPE, info
        begin, end = info["data_offsets"]
        assert end - begin == NUMEL * 4
        f.seek(8 + hlen + begin)
        return f.read(end - begin)


def selftest(out_path):
    """Synthetic adapter with the real layout: build -> fold -> byte-compare."""
    try:
        import torch
    except ImportError:
        sys.exit("torch is required for --selftest")
    g = torch.Generator().manual_seed(0xC721)
    bias = (torch.randn(EXPECTED_SHAPE, generator=g) * 0.01).float()
    adapter = {
        "pass_bias": {"bias": bias},
        "config": {"loop_start": 6, "loop_end": 18, "num_passes": 3,
                   "gate_kinds": ("q", "k", "v", "mlp"), "d_hid": 2304},
    }
    import io
    buf = io.BytesIO()
    torch.save(adapter, buf)
    tmp = out_path + ".selftest.pt"
    with open(tmp, "wb") as f:
        f.write(buf.getvalue())
    raw, cfg, stats = load_adapter_bias(tmp)
    write_safetensors_f32(out_path, "bias", EXPECTED_SHAPE, raw)
    want = bias.contiguous().numpy().astype("<f4").tobytes()
    if raw != want:
        sys.exit("SELFTEST FAIL: folded bytes differ from bank bytes")
    got = read_back(out_path)
    if got != want:
        sys.exit("SELFTEST FAIL: safetensors round-trip mismatch")
    print(f"[ctrlgate_fold] selftest OK: {NUMEL} fp32 values round-trip exact, "
          f"|b|max={stats['abs_max']:.6f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="ctrlgate_adapter.pt (or output path with --selftest)")
    ap.add_argument("dst", nargs="?", help="output .safetensors")
    ap.add_argument("--selftest", action="store_true",
                    help="fold a synthetic adapter and verify the round-trip")
    args = ap.parse_args()

    if args.selftest:
        out = args.dst or args.src
        selftest(out)
        print(f"wrote {out}")
        return

    if not args.dst:
        ap.error("need dst .safetensors path")
    raw, cfg, stats = load_adapter_bias(args.src)
    for w in validate_config(cfg):
        print(f"[ctrlgate_fold] WARNING: {w}", file=sys.stderr)
    write_safetensors_f32(args.dst, "bias", EXPECTED_SHAPE, raw)
    print(f"[ctrlgate_fold] {args.src} -> {args.dst}: "
          f"{NUMEL} fp32 ({NUMEL * 4} bytes), "
          f"|b|max={stats['abs_max']:.6f} nonzero={stats['nonzero']}/{NUMEL}")
    if stats["nonzero"] == 0:
        print("[ctrlgate_fold] WARNING: bias is all zeros (untrained or "
              "identity adapter) - engine output will be byte-identical to "
              "baseline", file=sys.stderr)


if __name__ == "__main__":
    main()
