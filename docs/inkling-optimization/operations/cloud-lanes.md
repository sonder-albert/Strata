# Cloud training lanes inventory (2026-12-07)

| lane | capacity | state | use |
|---|---|---|---|
| Kaggle T4 x2 | weekly quota, refresh 12-12 08:00 | 2 slots busy (depthkv, loomsidecar v4) | loom v6 watchdog armed |
| ModelScope free GPU | 24GB, 19h41m remaining | STOPPED — captcha-gated start, handed to user 03:37 | wake loop auto-runs ctrlgate/engram/loom v6 on boot |
| **ModelScope AMD GPU** | **192GB VRAM, 100h** | never started — same captcha gate | bf16 full weights fit in VRAM; large-scale loom/ctrlgate rounds |
| Baidu AIStudio A800 | 80GB, 20h one-off + bi-v150 32GB ~9-10h/day | **通道已勘明(12-07)**: SDK产线双死路(无 paddle3.3/仅v100-32G/余额11003); 唯一可行 = notebook 实例 cookie 控制面 + Jupyter kernel exec, hf-orig 已在实例持久盘零传输, payload 直吃 19.5GB nvfp4。阻塞=账号风控墙 8407 用户滑块; loomvigil 15min 轮询自动链已部署 | paddle lane, 墙倒后自动 stage-A/B smoke (~40min) |
| Colab | free T4 unavailable since 12-02 | deprioritized | — |
| Tinker | $10 credit | idle | run-series step17+ continuation after verdict |


## 2026-12-07 百度通道详勘(subagent 实证, research/baidu-a800-channel-report.md)

- ctrlgate v2 guardian 本地桥 step1550/3000,墙倒后可能与 loom smoke 抢 GPU;loom stage-B 等空闲窗口(~40min)。
- Tinker 排除 loom 承载(服务端固定前向,架构修改不可注入),余额仅留 LoRA/GRPO 类。

## 2026-12-07 ctrlgate-retune 立项(combo 终审推论)

ctrlgate bias 在 RL 后模型上反向迁移(iso-acc 81.5 vs 84.0,research/combo-ctrlgate-termination-verdict.md)。
v3 retune 配方变更:训练底座从 hf-orig base 换成 run10-format-step16 的**合并权重**(LoRA merge 后 HF 格式,需转换链),
验收主指标 math500(而非 MMLU——bias 在 math 流量近中性,MMLU 负迁移)。**2026-12-07 资产审计升级:blocker 从"转换链未建"升级为"底座资产丢失"。** run10-format-step16 的 LoRA adapter/merged HF 权重本地不存在(只有 run13/14/15 adapter 留存);磁盘清理删除了 merged 中间层时标注的重建路径依赖 Tinker checkpoint,而 tinker ckpt TTL 7 天,run10 训练于 ~11-28,已过期不可恢复。sq10repack 终态不可逆(量化+格式转换有损)。
含义:(a) ctrlgate-retune 无限期冻结——除非未来重新 RL 训练出 run10 等价物(与 run15 termination-训练关闭判决不冲突:retune 不是 termination 目标);(b) **资产纪律修订:今后所有 run 系列的 adapter safetensors 必须落盘归档,不得只留 repack 终态**——adapter 才 1.4GB,merged/repack 都不可逆。(c) loom/engram 线的冷启动不受影响(它们以 hf-orig 19.5GB 原生权重为底座,该资产完整)。
优先级:loom v6/v7 与 engram 之后,watchdog 队列尾部,不插队。
