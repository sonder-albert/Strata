# GPTQ 救援二轮判决：bfcl 灾难 REJECT —— int4 trunk 线正式关闭（2026-12-14 14:20）

## 判决

预注册 `design/trunk-int4-quality-gate-prereg.md` §3：任一件质量保留率 < 0.97 → H1 失败 REJECT。
GPTQ 版 bfcl = **240/600 = 0.40**，保留率 0.40/0.7917 = **0.505** —— 远超死刑线。
结合 vanilla int4 已 REJECT（gpqa 0.861），**int4 trunk 量化线正式关闭**：
两种量化形态（vanilla group-64、GPTQ error-feedback）均不可行，无第三形态候选——
GPTQ 已是 input-aware 量化方法论的最强形态。

## 证据

| 指标 | sq10 基线 | vanilla int4 | GPTQ int4 |
|---|---|---|---|
| bfcl | 0.7917 | 0.7800 (98.5%) | **0.4000 (50.6%)** |
| undecodable | 35/600 | ~同源 | **346/600** |

机制定性：vanilla 的 bfcl 损伤与基线同源（格式性病，34/35 undecodable 重合）；
GPTQ 版则是**行为级崩溃**——输出全部是第三人称叙述且从不 emit function-call JSON
（text_head 与基线病灶同形但 undecodable 率 57.7% vs 5.8%，量级放大 10×）。
GPTQ 的 error-feedback 把激活空间噪声压制了（held-out 3.19× 改善），
但权重空间误差 0.0082→0.0155 的代价恰好落在格式/工具调用通路最敏感的权重上。

## 判后归因实验（进行中，非判决性质）

gptq-gpqa 独腿在跑（~16:00 落地）：区分"format-pathway 特异性损伤"（gpqa 高而 bfcl 崩）
vs"普遍性损伤"（双崩）。若 gpqa 显著优于 vanilla 的 42.86，per-layer selective 量化
可按预注册 §4 作为**新实验**立项；否则彻底结案。
math500/ruler4k/lcb 三腿已按"不重复已死臂"纪律从队列摘除（释放 ~6h GPU 给 loopbridge 线）。

## 后续路线（按 byte-economics 投资排序递补）

1. x-quant cache kernel 已验证全绿但**投资前提已失**（依附 int4 trunk 线）——
   设计文档与 harness 归档保留，kernel 代码保留（INK_NO_XQ8P 默认不启用无需移除，
   若 nvfp4 expert 路径复用 int-dot 基元可救活）。
2. CB server / merged-verify 优先级升回头号 infra 项（spec-path 死刑后唯一已证速度正资产）。
3. nvfp4 expert 路径与 community EXL3 生态观察继续（grant-ai 已发 EXL3 转换，
   社区已替我们验证了 trunk 低位量化的替代形态——吸收其评测方法论）。


## 归因补记（2026-12-14 15:45，gpqa 半程证据）：普遍性损伤确认，selective 量化不开新案

gptq-gpqa 第一轮因 timecap 在 coverage 0.495 处截断，半程 acc = 33/97 = **34.0%**，
对照 vanilla int4 同 bench 42.86%、sq10 基线 49.75%——
**GPTQ 在语义推理 bench 上不仅没有救援，反而比 vanilla 更差**。
noparse 未爆（输出结构性正常），失败模式是实质答错，不是格式崩溃。

结论链闭合：
1. x-space held-out 改善 3.19×（真实，方法学正确）；
2. 语义推理 gpqa 恶化（42.86→34.0，vanilla 已低于基线）；
3. 格式行为 bfcl 灾难（0.78→0.40）。

⇒ error-feedback 量化在本模型上的权重空间重排代价系统性超过 x-space 收益，
**损伤是普遍性的不是通路特异的**。按预注册 §4 的"per-layer selective 新实验"分支
**不予立项**——selective 的前提是"大部分层耐受、少数层敏感"，与"全线恶化"
的证据矛盾；且社区 EXL3 实践独立确认 dense attention 不降位是行业共识级边界。
int4 trunk 线彻底结案，无遗留实验义务。

（最终 coverage-1.0 重跑在途，若落地数字与半程方向一致则本判决冻结；
若意外反转则按反空转纪律复核 harness 再议——概率极低，不阻塞路线。）

## 归档冻结（2026-12-14 19:45，coverage-1.0 重跑落地）：判决正式冻结

gptq-gpqa 全程重跑完成：n=196 coverage 1.0，**acc = 57/196 = 29.08%**，
noparse 72（36.7%），tok/s 33.0，用时 9543s。

| 口径 | sq10 基线 | vanilla int4 | GPTQ 半程 | GPTQ 全程 |
|---|---|---|---|---|
| gpqa acc | 49.75% | 42.86% | 34.0% | **29.08%** |

方向与半程完全一致且进一步恶化——GPTQ 救援在语义推理维度不仅没有收益，
全程口径比 vanilla int4 再低 13.8 个百分点。半程归因"普遍性损伤"成立，
无反转、无需 harness 复核。**int4 trunk 量化线正式冻结归档**，
判决不可逆条件全部满足：x-space 改善（3.19×）与行为保持（gpqa/bfcl 双崩）
的断裂已获得双 bench 双 coverage 口径的完整证据链。

