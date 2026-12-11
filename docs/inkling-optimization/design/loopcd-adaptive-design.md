# LoopCD adaptive 移植设计(2026-11-30,基于 nanoattention 代码解剖 + wave29 判决)

## 前置判决(已定)
- hidden 固定强度已在引擎(INK_LCD_W),q22 在测 omega 0.5/0.25
- logits 模式不值得移植(他们自己的数据里全面不如 hidden;我们 unembed 是 q8/sk6 非 bf16)
- 否决:LoopCD 减半 loop passes(2-pass 实验 0/6 通过,needle 0/3)
- LoopCD 是质量/接受率技术,不是省 FLOPs 技术

## adaptive hidden 的三个层级

### L0(已有):全局固定 omega
当前实现。缺陷:所有 token 同一强度,但 nanoattention/oMLX 都指出 thinking 段和普通段的收益不同,置信度高的 token 外推只会引入噪声。

### L1(下一步):margin-adaptive omega
oMLX 公式:`w = w_max * (1 - top2_margin)`,margin = top1-top2 softmax 概率差。
- 需要每 token 的 margin,即需要 pre-coda unembed——这正是 EE 设施已经做的事(p_argmax_prob)
- 复用路径:EE 的 confidence 计算已有,把 ee_tau 的判定换成 omega 输出
- 成本:一次额外 unembed(与 logits 模式相同的代价!)——除非 margin 从**最终** unembed 复用而非 pre-coda
- 关键洞察:最终 unembed 反正要做(hidden 模式免费的根基),如果 margin 从最终 logits 算,则 omega 只能影响**下一个** token 的外推——时序错位,不可行
- 替代:pass-R hidden 的 cheap probe(低秩 head 或者复用 dspark 的 M_eff rank-256 投影)估 margin。M_eff 是 [V,256] 的 unembed@hidden_out 低秩——dspark 设施已有,一次 rank-256 GEMV 而非全 vocab unembed,成本 ~2%

### L2(可选):per-slot + thinking-aware
serve 多槽下各行 omega 独立,thinking 段(content_thinking channel)用 w_max,text 段 w=0 或减半。需要 channel 边界追踪——serve 侧已有 end_message 特殊 token 流转,可在采样侧标记。这是策略层不是 kernel 层,零额外 GPU 成本。

## 判决依赖
- q22 固定 omega 结果(0.5/0.25 vs baseline 79.3%):若 Δacc < +2pp,adaptive 整个降级——fixed 都没收益说明 SQ-10 的对比信号弱,adaptive 只是更精细的零
- 若 Δacc >= +2pp:L1 用 dspark M_eff probe 方案立项,EE 设施复用,kernel 改动 <100 行

## 数值正确性约束
- hidden 外推位置必须在 pre-coda(最终 norm 之前),nanoattention 证实放在 depth-attention 后语义错误
- control token 199998+ 天然免疫(hidden 空间操作不涉及 logit 质量守恒)
- verify parity:spec decode 下 draft/verify 必须同一 omega 配置,否则接受率崩——serve 侧 omega 是引擎全局常数,天然满足


---

## 判决执行(2026-12-07):固定 ω=0.5 证据已落地——adaptive 全链路降级关闭

q22 腿的 gsm8k n150 对照(`/tmp/gsm8k_lcdw05_n150.json` vs `/tmp/gsm8k_base33_n150.json`,
同协议 temp0.6/seed42/chat0.9/boxed,SQ-10):

| 指标 | base(ω=0) | lcd ω=0.5 | Δ |
|---|---|---|---|
| strict_acc | 0.6533 | 0.6533 | **+0.0pp** |
| number_acc | 0.94 | 0.94 | +0.0pp |
| median ntok | 269 | 267 | -2 |
| ms/tok | 25.0 | 27.8 | **+11% 成本** |

非空虚证据:两行 ntok 序列不同(如 row2: 395 vs 267),ω 确实在影响生成路径;
150/150 行 correctness 完全一致。**Δacc = +0.0pp << +2pp 阈值——按预注册判决,
adaptive(L1 margin-adaptive/L2 thinking-aware)整个降级关闭**。
与社区证据一致性检查:nanoattention/linger 的 LoopCD 正收益全部在 Q2/Q3 低 bit
(对比信号强)或未量化模型;SQ-10 近无损量化下 pass1-vs-pass3 的对比信号太弱,
外推主要放大噪声——与 SKILL.md:1857 "LoopCD amplifies the pass1-vs-pass2 noise"
的 fact 4/8 恶化观察互证。**LoopCD 车道对 SQ-10 基座关闭**;若未来换更低 bit
量化(如 nvfp4 全量化),本判决可按同一协议低成本重开。
