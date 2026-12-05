# Survey Wave 42 (2026-12-01) — arXiv 增量 + nanoattention 提速逐项拆解 + EXL3 复核 + LoomKV 落地评估

Coverage: arXiv 2026-11-28~12-01(cat 级 sweep 44 篇 + 定向复核)、nanoattention v0.3.2→v0.3.4
git diff 逐项(commit 级,refs/nanoattention @ f90a5e8 仍是最新,12-01 无新 commit)、
TensorFold PR #5610 评论线程全文(30+ 条,含 maintainer 审查与 5 位独立测试者)、
grantoverton/Inkling-2-Mini-EXL3 仓库 clone(README/METHOD/BENCHMARKS 三文档)、
LoomKV 2611.32954 abstract 一手复核。快照:~/dageno-modelbench/research/wave42-sources/。
判决类别沿用:ADOPT / ADOPT-candidate / PROBE / REFERENCE / WATCH / REJECT。
与前几波的关系:wave39 覆盖 arXiv 至 11-27、wave40 覆盖生态至 11-30、本波只收增量+深挖。

## 一、arXiv 增量(11-28 后):一篇直接命中我们 drafter 路线,其余边缘

### DMTP — MTP 头与 DFlash 块草稿的协同解码 [arXiv 2611.37561](https://arxiv.org/abs/2611.37561)(11-27 提交,wave39 漏网,本波补判)

机制:native MTP 提出第一个 token 并把它经轻量残差注入 DFlash 的 embedding,
DFlash 再并行续写块的其余部分。动机正中要害:**严格左到右 verify 时第一个候选
被拒则整块丢弃**——first-position rejection 是 block drafting 的结构性浪费。
结果:Qwen3.6-27B/Qwen3.6-35B-A3B/Qwen3.8-Next-120B 上持续优于 DFlash 与 DFlash2,
长上下文 accepted length 比 DFlash2 提升最高 **+35.64%**,workload 吞吐比 DFlash
+17.10%~23.75%。且与现有 MTP/DFlash 优化正交,ckpt 适配+联合微调还有增量。

**判决:ADOPT-candidate(门:Inkling 是否有可用 MTP 信号源)**。理由与分析:
- 论文自己点名对比 DFlash2 并胜出——这不是外围方法,是我们 drafter 架构的直接升级路径;
- **适配障碍**:Inkling 没有 native MTP 头(原生 mtp.safetensors 那个 636MiB 头被
  EXL3 管线以"更大更慢低接受"为由丢弃——但它的 first-token 质量恰恰是 DMTP 要的)。
  候选信号源:(a) 原生 MTP 头重新启用/蒸馏一个小 first-token head;(b) 我们 INK_EE
  浅层 readout 是否足够准(与 LoopSkim probe 共用同一测量);(c) 训练成本需评估;
- **先做的零成本验证**:在我们 verrow/acceptance 日志里统计 first-position rejection
  占比——如果首拒率本来就低(高 acceptance 配置下),DMTP 的收益空间被压缩;
  若首拒占整块失败的 ≥40%,立项价值明确。半天纯日志分析。
- 与 D-cut 的关系:正交互补。DMTP 提 acceptance(分子),D-cut 控 verify 成本(分母)。

**门判决已出(2026-12-01 16:55,canonical-evidence.md"DMTP 首拒率判决")**:
首拒占链失败比 base 49.1% / distill 69.9%,双双远超预注册门 40%——立项价值确认。
且"没有 native MTP 信号源"的适配障碍在 Inkling 上**不成立**:dspark 本身就是
MTP 式 drafter,首 token 信号源原生存在(被丢弃的独立 mtp.safetensors 不影响)。
DMTP-Inkling 适配 = dspark 首 token 注入 DFlash2 block 草稿的联合 verify。
排期按用户优先级在 draft 对齐阶段(第三阶段)。浪费行占比 7.4-8.5% 是 D-cut 的
攻击对象,两者正交互补经数据确认。

### TALA — Token-Anchored Latent Attention [arXiv 2611.39694](https://arxiv.org/abs/2611.39694)(11-29)

每个 token 初始表示导出单一 base latent 跨全部层与全部 recursion 共享,每层再补
紧凑 stage-specific latent;pretraining 中学习共享策略。equal-token 预训练下
~12x KV 压缩、训练 FLOPs -28.4%、NLL 更低、训练 compute 效率 1.92x,IsoFLOPs
全面占优。**判决:REFERENCE(预训练架构,对 fixed ckpt 不可移植)**。
意义:第五个独立证据(继 crosspass-attn 实测、GLM-5.4 复用公理、LoopKV、LoopVQ/
ResidualQuant)证明"loop 轴 KV 冗余"已是学界共识且**早期 KV 可广泛共享**——
但全部是训练侧方案。对我们的含义不变:cross-pass sharing 必须走训练线(DuoMI/HLA),
训练-free 的存量复用死了的判决不动。

### 边缘三条(各一段,不立项)

- **FPSA 定点自注意力 [2611.40535]**:层内迭代 attention 至近似收敛,encoder 上
  GLUE +10.1。架构创新而非推理优化,encoder 主场,REFERENCE。
- **SelfQuant [2611.40586]**:模型自我量化(用模型自己的能力写量化程序,无外部
  teacher),3.88bpw 达 BF16 的 97.5% AIME。方法学有趣(与 RSI-Loopers 自改进同族),
  但对我们的 SQ10/EXL3 决策无增量——我们已有更好的量化管线,REFERENCE。
- **What Survives a Loop [2611.40948]**:Looped Attention Residuals——让子层读取
  各历史 pass 的独立输出而非单一累加态,encoder +10.23pp。**这是 wave39 录的
  loop-aware attention residual 家族的又一成员,佐证"attn-residual 需要专门设计"
  但对 fixed ckpt 无行动**,REFERENCE。

**arXiv 增量总结:除 DMTP 外无增量**。spec decode 工程线(DMTP)+loop KV 压缩
学术线(TALA)各添一块拼图,其余主题(MTP 对齐、NVFP4/MXFP8)本周无新论文。

## 二、nanoattention v0.3.2→v0.3.4 提速逐项拆解

数字校准:用户给的 107.9→152.2 分解为两步。**107.9 是 v0.3.1 的 3p_off(半 spec)**;
v0.3.3 已到 149.84(**+39% 全部来自 Wave 4/5/6 kernel 工作**);v0.3.4 非 idle 反而
微降到 147.79,**152.21 只在 idle 机器上测得**(benchmarks/inkling-eval-v034-idle.md)。
**single-sync pipelining(v0.3.4 的旗舰特性)在作者的 bench 矩阵里没有带来额外提速**
——3p_off mean_step 4.70→4.64 几乎不变。pipelining 的价值在消除 host 往返的方差/
长尾与为非 bench 场景解锁 D-cut,不在均值。逐项拆解:

| 提速点(commit) | 机制 [实现推断] | 我们已有? | 移植成本(我们 C++/Metal) | CB server 适用性 |
|---|---|---|---|---|
| **draft Q8 量化 + df_q8 fused MMA**(Wave 4/5, 4eb9749) | DFlash2 draft 权重 on-load Q8,attention GQA4 MMA keys/merge 融合;3p_hidden 135.94 tok/s dcut=1 | 无(draft 我们未量化) | **低-中**:Q8 MMA 模式标准,我们的 nvfp4/qmv kernel 体系已熟 | 完全适用(draft per-request 私有,batch 无关) |
| **unified bf16_verify_mma rows=1..8**(Wave 4/5) | verify 的 M=1..8 行零填充到 8 行同一 MMA,**rows=1 base 与 rows=2..8 verify 的 FMA 顺序逐位一致**——静态形状既保 parity 又保 kernel 复用 | 无 | **中**:我们 verify kernel 若按行动态分派,改造为 padded-uniform 是正确方向;与 ExactLoop rounding-fence 协议同构 | **部分失效**:CB server 的 verify 行数在并发下是 per-request 变量,padding 到 8 的浪费在 batch 大时放大;单请求/小 batch 仍适用 |
| **pair-tile grouped MoE bm=2**(Wave 4/5) | 两行一次 tile 的 expert GEMM,verify 时 MoE 访存减半级改善 | 部分(merged-verify 有 expert merging) | 低 | 已在我们 CB 设计里(PackLoop 原则) |
| **T<=8 concurrency 扩展**(Wave 4/5) | 小 batch 时允许 concurrent encoder 重叠无依赖 kernel | 无 | 低(metal 层) | 适用 |
| **in-TG split-K MMA**(Wave 6, 97066bc) | 瘦长 GEMV/GEMM 的 K 维在 threadgroup 内 split,M1-M5 上小矩阵 MMA 利用率提升 | 未知 | **PROBE**:需先测我们 ctrl/dense 小矩阵的 MMA occupancy——若我们 decode kernel 是 GEMV 而非 MMA 形态则无关 | 适用 |
| **controller merge MMA**(Wave 6) | ctrl forget/gain 双投影单 dispatch 共享 activation tile + 后续 multi-row 版 | 无 | **低**:我们 ctrl_* 是独立小 dispatch,照抄直接省一半 dispatch | 适用 |
| **早 flush dispatch 100/600**(Wave 6) | 编码期 GPU/CPU overlap | 无 | **极低(提交层)** | **部分适用**:CB server 的 encode 与 execute 可用同样分段,但 batch 重组时 flush 边界要小心语义 |
| **D-cut 重校准**(Wave 6) | verify ratio 表 0.368..1.0 → 0.598..1.0,draft_ms 4.2→3.9,单调 clamp 0.5→0.15ms | 无(D-cut 未移植) | 随 D-cut 移植一并来 | 适用但**成本表必须重测**(他们是 M3U 数字) |
| **single-sync pipeline**(v0.3.4, a450dcc) | verify/accept/commit/propose 单 wait | 无 | 高(架构级,详见 anatomy) | **核心机制适用,静态形状假设部分不适用**:batch-1 时 mask padding 浪费可忽略;CB 下每请求 accept 数不同,静态 max_block padding 的浪费乘 batch 放大——但 pipe_state/GPU 侧 accept 的思想仍成立,只是形状管理更复杂 |
| **d2_gate non-spec 重叠**(f90a5e8) | 相邻 token forward 提前编码+spin sentinel,失败计数自动降级 | 无 | 中 | **不适用 CB**(per-request spin 与 batch 调度冲突),单槽期可用 |

**总判断**:107.9→149.8 的 +39% 几乎全部来自 draft Q8 + verify MMA 统一 + MoE
pair-tile 三件**kernel 级工作**,不是 pipeline 架构。这对我们是好消息也是坏消息:
好消息是三件 kernel 工作移植成本低、CB 友好;坏消息是我们 no-spec base(~31 tok/s
M1 Max)与 nanoattention(~57 M3U,折算带宽同档)的差距不在这些地方——
**带宽折算后 base 同档意味着我们的提升空间几乎全部在 spec 管线工程的端对端
形态**(单 wait、零 repair、D-cut),kernel 优化是第二层。优先级不变:anatomy
复刻清单 #3/#5/#2(早 flush/分段计时/D-cut)先落地,#1/#4(静态形状+GPU accept)
做架构重构,kernel 三项(Q8 draft/verify-MMA 统一/ctrl merge)作为并行低成本项插入。

## 三、EXL3 复核:PR 比 wave40 时显著成熟,但 32K 质量与 prefill/decode 分歧未决

**wave40→42 状态变化(重要更新)**:
1. PR #5610 评论线程 30+ 条,**5 位独立测试者在 6 种芯片**(M3 Pro 36G/M4 16G/
   M5 Pro/M5 Max/M5 Ultra×2/M6 16G)复现 bit-exact 收据:跨芯片 token_sha256 一致、
   1,113/1,113 paired replies 跨三个 head bit-identical——**"0-ULP exactness"叙事
   (相对量化 ckpt)从自证升级为多方复现**;
2. maintainer(ashhart)初审抓出 lossy 路径(TF_INK_Q8_*/NAX verify),grantoverton
   在 36b54809→7b77a13c 修订中**全部移除**——exacting 纪律与我们的 iron rule 同构,
   这是该 PR 最加分的信号;
3. **但 12-01 最新状态:ashhart 亲测发现 rows 32→33 attention 切换的 prefill/decode
   分歧 bug,PR 仍未 merge**——引擎成熟度还差最后一公里;
4. 性能:作者 M5U 单流 182.7 tok/s pooled(spec 1.92x),M6 16G 上 65-72 tok/s
   单流/245 tok/s 4 流(pauldodd123 独立)——**16GB 机器能跑 26.4B looped MoE 且
   bit-exact,这本身就是 EXL3 路线的杀手级卖点**(2.10x 体积压缩使小内存机器可行)。

**质量评估(Top-and-KLD float64 方法论复核)**:
- 方法:teacher-forced 全词表(200,058 token 无 padding)float64 KL,8 域 229,376
  tokens,相对官方 BF16 ckpt(KL=0 锚)。**比我们的 canonical(acc/pass 率)敏感
  得多**——canonical 测行为结果,KLD 测分布保真,量化损伤在 acc 上可能被任务
  容错掩盖但在 KLD 上显形。0.0591 KLD + 92.58% top-1 意味着每 ~12 token 有一次
  与 BF16 不同的 top-1 选择——greedy 下这些分歧会真实改变输出;
- **关键警示数据:Agentic Long(16K/32K)KLD 恶化到 0.1877、top-5 跌破 99%
  (98.70%)**——量化损伤随上下文长度放大,而长链推理是 Inkling 的主场。
  我们的 canonical 有没有长上下文域?若无,EXL3 教训是我们评估体系的盲区;
- acceptance 复核:重训 r3 drafter 后 hard NVFP4 acceptance 3.6122→3.6412
  tok/round(Code 4.95)——**wave40 记录的 acc 34/119 低信号已被 r3 重训修复**,
  "量化 trunk 上重训 drafter"原则再次被验证有效。

**判决:维持 WATCH(PR)+ REFERENCE(方法论),升级为"第二 lane 候选(带门)"**:
- 门一:PR merge 且 prefill/decode 分歧修复;
- 门二:在我们自己 canonical(尤其长上下文/思考链)上测 EXL3 ckpt vs SQ10 的
  paired 对比——**不是 KLD 对比,是行为对比**;
- 门三:16-24GB 机型是否是我们的目标 deployment(若是,EXL3 的体积优势从
  "nice" 变成 "enabling",判决自动升级);
- 方法论立即吸收(不受门限制):(a) **loop-visit-aware Hessian** 加权是我们未来
  任何 PTQ 的标准做法;(b) **Top-and-KLD float64 评估协议本身值得引入**——
  它是比 canonical 更灵敏的量化回归探测器,半天可移植(vcruz305/Top-and-KLD 开源);
  (c) drafter 在量化 trunk tap 上重训 + L_cal 校准 + 32K shortlist 99.31% 覆盖率
  三项是我们 DFlash2 复训线的完整 checklist。

## 四、LoomKV 落地评估(补 wave37/38 的 watch 项)

一手复核 abstract(2611.32954,11-24):**lossless** 熵编码——per-head 两级 3-bit
code 覆盖 BF16 高字节(符号+指数高 7 位),BF16 KV 存 0.71x、FP8 KV 存 0.85-0.87x。
pool mode 的 FragPack 把变长记录压进小共享 GPU page,**fused decode-attention kernel
原地读压缩格式,比 BF16 FlashAttention-3 还快**。tier mode 下 AgentX 场景
goodput 2.7-3.6x、TTFT -1.9~3.1x。

**对我们 strata 的适配评估**:
1. **lossless = iron rule 兼容**:熵编码解压逐位还原,与 lossy KV 的 flip 风险无关,
  wave32 的 3.36% 教训不适用——这是它与 KV2B/KIVI 等一切 lossy 方案的本质区别;
2. **fp16 vs BF16 注意**:我们的 KV 是 fp16(5 位指数),他们是 BF16(8 位指数)。
  两级 3-bit code 压的是"符号+指数高 7 位"的 BF16 高字节结构——fp16 高字节只有
  符号+5 位指数+尾数高 2 位,**可压缩位结构不同,0.71x 比率不能直接外推**,
  fp16 KV 的指数动态范围小,压缩率可能更好也可能更差,需要实测;
3. **decode 带宽收益估算(Inkling 实际几何)**:SWA 层 KV 有界(1024 window),
  full-attn 层 4K ctx;每 token KV 读取 ≈ 层数 × 2(K,V) × ctx × head_dim × 2B,
  对比权重读取 26.4B×~2.7bpw(SQ10)≈ 9GB。**权重流是 KV 流的 2-3 个数量级
  ——KV 压缩对 decode tok/s 的收益上限 <2%**。"比 FA3 还快"在他们的大 ctx 场景
  成立(KV 主导),在 Inkling 4K/SWA 场景不成立;
4. **真正适配场景:CB server 的容量与分层**。多并发长会话时 GPU 内存里的 KV
  总量(每请求 4K×48 visits? 不——per-layer 只存物理层)成为并发上限约束之一;
  LoomKV pool mode 的 0.71x 等于同内存多容纳 ~40% 并发 KV;tier mode 的 prefix
  复用分层对 agent 多轮会话有价值。但这两项都是**容量收益不是速度收益**,
  且我们 SWA-1024 已把 KV 大头砍掉;
5. vLLM/LMCache 落地状态复核:**wave38 记录"Moomcake P/D RFC 阶段、LoomKV 本体
  无落地 PR"——本周无变化**(未查到 merge 记录)。

**判决:WATCH 维持,优先级低,但新增一条精确移植笔记**——若未来 CB server 撞上
KV 容量墙(高并发 × 长会话),pool mode 的"压缩格式原地读 fused attention"是
唯一与 iron rule 兼容的容量方案;届时第一步是 fp16 变体的压缩率实测(他们
calibration 管线可复用)。decode 速度场景**不立项**(收益 <2%)。

## 汇总判决表

| 条目 | 判决 | 行动 |
|---|---|---|
| DMTP 2611.37561 | ADOPT-candidate | 先统计 first-position rejection 占比(半天日志分析),≥40% 则立项评估 MTP 信号源 |
| TALA 2611.39694 | REFERENCE | loop-KV 冗余第五证据;训练侧线参考 |
| FPSA/SelfQuant/WhatSurvives | REFERENCE | 无行动 |
| nanoattention Wave4/5 kernel 三件套 | ADOPT-candidate | draft Q8/verify-MMA 统一/ctrl merge 作为并行低成本项;验证门 acceptance 不降 |
| nanoattention D-cut 重校准数字 | 随 D-cut 移植 | 成本表必须本地重测 |
| nanoattention single-sync | ADOPT(架构方向,维持 wave40) | anatomy 复刻清单执行中;CB 下静态形状假设需重设计 |
| TensorFold EXL3 PR 5610 | WATCH(升级候选) | 三门:merge+32K 行为对比+小内存目标确认 |
| EXL3 Top-and-KLD 评估协议 | **ADOPT(方法论)** | 移植 float64 KLD 作为量化回归探测器(独立于 EXL3 判决) |
| EXL3 loop-aware Hessian + r3 drafter 重训 | ADOPT(方法论,维持 wave40) | 已吸收进复训线 checklist |
| LoomKV | WATCH(维持) | fp16 压缩率实测仅在 CB 撞 KV 容量墙时启动;decode 提速不立项 |

## Top-3 行动项

1. **nanoattention kernel 三件套评估落地(draft Q8 + verify-MMA 统一 + ctrl merge)
   ——2-3 天,与 pipeline 重构并行**。v0.3.2→v0.3.3 的 +39% 证明 kernel 级的钱
   是真的,且三件全部 CB 友好、移植成本低。draft Q8 的门最简单:acceptance 不降
   (他们 6/6 parity)。verify-MMA 统一(rows padded to 8、FMA 顺序固定)同时是
   ExactLoop rounding-fence 协议的自然实现形态。
2. **DMTP first-rejection 统计——半天,纯日志**。在现有 verrow/acceptance 数据里
   算首拒率与整块丢弃的占比。这是唯一能决定"DMTP 适配是否立项"的数字;DFlash2
   是我们架构正主,这篇论文是少数直接以 DFlash2 为 baseline 并胜出的工作。
3. **Top-and-KLD float64 协议移植——半天到一天**。不管 EXL3 判决如何,我们需要
   一个比 canonical acc 更灵敏的量化回归探测器(SQ10 后续迭代、nvfp4 路线、
   EXL3 对比都要用)。协议现成(vcruz305/Top-and-KLD + grantoverton 的适配脚本
   scripts/09_eval_float64_kl.py),输入只需要 BF16 参考 logits 与候选 logits。

## 覆盖范围与未决 gap

覆盖:arXiv cat 级 sweep(cs.CL recurrent-depth/looped/speculative 三查询 44 条
11-26 后条目全扫)+ DMTP/TALA/FPSA/SelfQuant/WhatSurvives 五篇 abstract 一手、
nanoattention git log/diff v0.3.2..v0.3.4 + benchmark md 三份对照、PR #5610 全部
31 条评论、EXL3 仓库 README/BENCHMARKS/METHOD、LoomKV abstract。
未覆盖/未决:(a) inkling_fast.metal 的 split-K/verify-MMA kernel 本体未逐行读
(只读了 diff 与注释,移植时需细读);(b) EXL3 的 prefill/decode rows 32→33 分歧
bug 根因未明(ashhart 12-01 报告中);(c) DMTP 论文全文未读(abstract 级判决,
立项时再读);(d) TALA 的 stage-latent 尺寸/压缩率细节未读;(e) HF 上 unbound 系
q10 量化发布情况本周未扫(wave41 已判"自己做",优先级低);(f) GLM-5.4/DeepSeek
V4.x 公开信息二次查新仍无所获——维持 wave39 判决。
