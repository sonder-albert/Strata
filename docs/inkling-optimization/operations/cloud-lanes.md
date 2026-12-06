# Cloud training lanes inventory (2026-12-07)

| lane | capacity | state | use |
|---|---|---|---|
| Kaggle T4 x2 | weekly quota, refresh 12-12 08:00 | 2 slots busy (depthkv, loomsidecar v4) | loom v6 watchdog armed |
| ModelScope free GPU | 24GB, 19h41m remaining | STOPPED — captcha-gated start, handed to user 03:37 | wake loop auto-runs ctrlgate/engram/loom v6 on boot |
| **ModelScope AMD GPU** | **192GB VRAM, 100h** | never started — same captcha gate | bf16 full weights fit in VRAM; large-scale loom/ctrlgate rounds |
| Baidu AIStudio A800 | 80GB, 20h one-off + bi-v150 32GB ~9-10h/day | captcha 8407 on API boot; paddle-loom payload ready (48 smoke PASS) | paddle lane once slider passed |
| Colab | free T4 unavailable since 12-02 | deprioritized | — |
| Tinker | $10 credit | idle | run-series step17+ continuation after verdict |
