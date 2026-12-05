# wave7 集成分析:Floodgates(2611.33896)× TALA(2611.39694)× MoLT(2611.34923)

日期:2026-12-04。性质:只读研究,未改代码、未跑 GPU、未动队列。
arxiv ID 与全部关键数字已对照原文 PDF 核对(本地镜像 /tmp/wave7papers/{floodgates,tala,molt}.pdf)。
前置档案:wave54-floodgates.md / floodgates-gatea.md / loopd-integration-spec.md / flashloop-verdict.md /
molt-analysis-2026-12-03.md / molt-strata-adaptation.md。本文不重复已有逐篇判决,做三篇合并后的
**集成结论**:统一回答 LoopD 关系、FlashLoop 判决适用性、M1 Max DRAM-bound 成本核算、adopt/test/reject/defer。

---

## 0. 一句话判决(详细论证在后)

| 论文 | 判决 | 一句话理由 |
|---|---|---|
| Floodgates | **defer**(架构方向已验证有价值,R=2 成本轴上等 merged-verify 化;不投独立训练) | 与 LoopD 同族变体,Inkling 门 B 已证实 deep-cache drafting 免训练有预测力,但 R=2 下顺序 draft 成本 50%/步使其输给 DFlash2——除非借 CB server merged-verify 让 mask 行搭 verify 便车,那是调度改造的前置依赖,不是独立训练任务。 |
| TALA | **reject**(作为可执行路线);**adopt**(仅机理证据入库) | 纯预训练架构(450M/20B token 规模实测),我们"只微调不重训"的约束下零可执行件;但其 memory-bank 混合实验是"跨 pass KV 存在可学习冗余"的稀缺受控证据,为 ctrlgate/kv-remap 方向提供独立先验。 |
| MoLT | **reject**(推理侧);**adopt**(训练超参先验,已入库);**defer**(U 形劈分设计先验) | 单遍历解码/decoder omission 在 Inkling 反馈结构上数学不成立(非工程问题);100B-token 适配预算超我们 1-2 个数量级;loop forcing 损失加权(1:2/1:4 偏置末 pass)已在 molt-strata-adaptation 入库待 run11 后使用。 |

---

## 1. 三篇论文的事实核对(原文数字)

### 1.1 Floodgates(Suleymanzade et al.,EPFL/UMD/KAIST,2026-11-25)

- 机制:冻结 θ,LoRA 适配**单个浅层 loop**,以 mask token 块并行起草 k 个未来 token(mask diffusion,
  非 AR 链),drafter 读取 **deep prefix cache**(final loop 的 KV)作条件;深模型(32-loop)可用
  elastic drafting(预训练 loop 额外 pass,E 为预算)平衡成本与接受率。
- 数字:A100-80GB batch-1 wall-clock;4-loop 模型单 loop 起草**最高 5.1×** 平均加速,32-loop elastic
  **最高 7.5×**;deep prefix cache 条件贡献**最高 1.3×**;最大 batch 下吞吐达最强 baseline 的 1.9×。
  训练规模:31M-121M 参数,单 GPU 4-15 小时(原文 Table 7)。
- 关键定性:与独立小网络(EAGLE/DFlash)相比,"drafting 用全部模型参数"是接受率优势来源。

### 1.2 TALA(Zheng et al.,2026-11-29,GitHub ddshif/TALA)

- 机制:每个 token 的**初始表示**(contextual attention 之前)下投影成单个宽 base latent,跨全部物理层
  与全部 recursion 共享;每层每次执行再从当前 hidden 构造紧凑 stage latent;base+stage 经层专有投影
  解码为 K/V 相加后注意力(MLA 式 latent 参数化,投影参数跨 recursion 共享)。
- 数字:~450M 参数、4 recursion、20B token 的 IsoFLOPs 实验:vs vanilla-LT **约 12× KV 压缩 +
  28.4% 更少训练 FLOPs**,验证 NLL 最多降 0.041,九项常识 benchmark 最多 +2.01 分,RULER-NIAH
  最多 +17.11 分;NLL 2.65 处拟合前沿估计训练算力节省 23.7%(vs LT-MLA)/32.2%(vs LPT-MLA)/
  57.2%(vs vanilla-LT);TALA 在 36× 压缩下 NLL 仍低于 LT-MLA 在 6× 压缩下;
  匹配 NLL 处训练算力效率 1.92×。结论同样延伸到非循环 Transformer。
- 反直觉核心(原文 Figure 3):**base 共享范围越大质量越好**——最佳配置是整个网络共享单个
  base latent,从 token 初始表示直接构造。机理(§4.x attention matching 分析):共享 base 吸收
  可复用的 token-dependent 匹配功能,stage latent 容量被释放给上下文信息(base 宽 0→864 时
  stage-key 的 token 可预测 R² 从 0.423 降到 0.190)。
- 学习证据(§3.1,Figure 2):可微 storage penalty 下,深 recursion 越来越依赖 first-recursion
  KV bank,但**中间 recursion 持续有实质贡献**——有效 bank 数从 3.412 压到 2.512 仍保住质量,
  四个 bank 全部保留。

### 1.3 MoLT(Zhu et al.,HUST + ByteDance Seed + U.Toronto,2026-11-25,GitHub hustvl/MoLT)

- 机制:MoLA 用 KV 做跨深度/跨循环记忆。MoLT-R 保留残差流+同位置跨循环 KV 直读;
  MoLT-KV 改为 embedding 重启+严格前缀 memory KV(消灭同位置跨循环依赖),配合 loop forcing
  解锁单遍历 MoL 解码;U-MoLT 把 encoder(记忆构建,反馈路径内)与 cross-only decoder(预测读出,
  反馈路径外)劈开,中间 loop 与非末尾位置的 decoder 遍历可**精确省略**(附录 B.3 命题 2)。
- 数字:400B-token from-scratch,700M/1.5B dense 与 3B MoE 超 OLMo3;700M 验证 CE token 效率 1.7×,
  3B MoE 10 域困惑度降 0.75、10 任务准确率 +2.1pp;Qwen3.5-0.8B-Base 100B-token 持续预训练
  11 域 CE 全降、mean token 效率 **1.4×**;推理侧 MoL-Hybrid-2 在 S-size(~113M)上延迟与非循环
  OLMo3 打平(996.6 vs 1000.6 ms)。
- 局部可搬件(已在 molt-strata-adaptation 入库):Table 3 的 loop 损失加权对照(1:1/1:2/1:4,
  两 loop 质量零和但杠杆可调)、decoder 逐层独立 KV 投影(re-proj > shared > self,CE 差 0.014-0.021)、
  hybrid 架构 decoder 保留自身序列混合器(CT1 > CT2)。

---

## 2. 与 LoopD 的关系:Floodgates 是同一思路的变体,还是本质不同?

**判决:同一思路(mask-diffusion block drafting + 共享 trunk LoRA)的变体,分叉点只有一个——
读哪个 cache;这个分叉在 R=2 上恰好决定生死。**

| 维度 | Floodgates | LoopD(2612.03418) |
|---|---|---|
| 起草范式 | mask token 块,单次 forward 并行 k token | 同(mask diffusion block) |
| 适配 | 共享 block 上 LoRA,仅起草时激活 → AR 分布构造不变,lossless 免费 | 同(mask embedding + rank-64 LoRA) |
| **cache 条件** | **deep(final-loop)cache** | **shallow(first-loop)cache** |
| 流水线位置 | 必须等 verify 算完 deep cache 才能起草 → 无法藏进跨深度流水 | 不依赖 deep cache → 可与 verify 并行藏匿 |
| 接受率 | 更高(deep 条件 +1.3×,且起草用全部参数) | 较低,但靠 token-tree fallback 调度补偿 |
| 加速构成 | 论文未做调度消融,数字是 drafter+简单顺序执行 | **调度消融证明一半以上加速来自 token-tree fallback 调度而非 drafter**(loopd-integration-spec §1.5) |

**Inkling 的含义**:两者在我们这里其实收敛到同一个工程对象——mask 行挂在哪个 forward 上。
R=2 没有跨深度流水可藏(深度只有 2),LoopD 的 shallow-cache 流水线优势缩水;而 Inkling 门 B
实测(2026-12-02,n=670):**rR_agree=0.9537,deep cache 免训练即有预测力,Ouro 综合征不成立**
(floodgates-gatea.md)。这直接站在 Floodgates 一边。但 wave54 的成本死刑仍然成立:
顺序执行时单 loop = **50% 一个 decoding step**(R=2 是论文全部模型的最差档,break-even 接受率
1.5 tokens/step 起步),elastic drafting 完全不可用(每个额外 pass 又是 50%)。

**综合判决:Floodgates 和 LoopD 对 Inkling 都不该作为独立 drafter 训练立项;
它们的可移植核心是同一件事——mask 行并入 merged-verify forward(D-cut cost table 已有
行宽校准机制),差别只是读 shallow 还是 deep cache,而这是 tap 深度 A/B 变量,不是路线分叉。**

### "复用 deep KV"在 DRAM-bound 下到底省什么?

澄清一个容易误读的点:deep KV 由 verify 无论如何都要算,drafter 读它是**免费的条件输入**——
省的不是字节,而是 drafter 自己重算 prefix 的成本。在 M1 Max DRAM-bound 下逐项拆:

1. **KV 读取本身**:SWA-1024 ring 有界,KV 流量在 per-token ~1.5-1.7GB 字节清单里是余数
   (wave29 终审:experts ~1.07GB + unembed 358MB 主导)——读 deep KV 的成本与收益都接近零,
   **既不省也不费**。
2. **真正省的是"draft 不需要独立的 prefix 前向"**:独立 drafter(EAGLE/DFlash 式)需要自己的
   trunk 前向或至少自己的 KV;Floodgates 把这部分整段消掉。但这正好也是 DFlash2 独立小网络
   已经做到的(~5% 成本)——所以相对 DFlash2 baseline,"复用 deep KV"在 DRAM 轴上**额外省
   的几乎为零,它买的是接受率不是字节**。
3. **接受率本身就是 DRAM 收益**:在 weight-stream 瓶颈下,tokens-per-weight-read 是唯一杠杆,
   接受率每提高一分都直接乘在 tok/s 上。所以正确的表述是:deep-KV 条件通过接受率(+1.3× 证据)
   间接放大 DRAM 效率,而非通过省字节。

## 3. FlashLoop 判决的适用性:重训架构对"只微调"约束意味着什么

flashloop-verdict 的三条死刑(冗余随 R 增长而 R=2 最弱 / lossless 非 bitwise 进不了 verify 路径 /
KV 压缩不在 DRAM weight-stream 瓶颈上)**全部继续有效,且 TALA/MoLT 一篇都未能豁免**——
因为它们的问题更靠前:不是"进不了 verify 路径",而是"根本没有模型可用"。

- **TALA 是纯 from-scratch 架构**。base latent 从 token 初始表示构造、全部投影重训,
  没有任何"在固定 ckpt 上加适配"的形态。其全部实测在 450M/4-recursion/20B-token。
  对 Inkling 的可执行件:**零**。
- **MoLT 最小适配实验是 100B-token 持续预训练**(Qwen3.5-0.8B,dense)。换算 Inkling 量级
  (molt-strata-adaptation §4):Kaggle 上约 7400 小时 ≈ 35+ 周连续,且单 session 限时、
  显存放不下,**不是慢的问题是不可行**;Tinker/魔搭是 LoRA 级托管,架构手术超出服务边界。
- **例外清单(训练免费或近免费可搬的)**:
  1. MoLT Table 3 损失加权先验(1:2/1:4 偏置末 pass)——纯超参,已入库,归 loopgate/ctrlgate 训练配置;
  2. TALA §3.1 的机理证据——"跨 recursion KV 冗余可学习、早期 bank 被最多复用但中间 bank 不可删",
     与我们 kv-remap/ctrlgate 的"跨 pass KV 共享世界"方向互证,**是证据不是零件**;
  3. MoLT 的 re-proj/CT1 设计约束——只有当 yoco/dsa 适配走到 cross-decoder 形状才生效,defer。
- **元结论强化**:FlashLoop verdict 的结尾判断现在有三篇论文的支持——社区的 KV/深度冗余火力
  (FlashLoop 免训练、TALA 重训、MoLT 重训)全部对准**深循环(R≥4)模型的跨 loop KV 冗余**,
  Inkling R=2 的收益轴在 tokens-per-weight-read 与 bytes-per-token 上,不在这条线上。
  三篇里唯一与我们的轴相交的是 Floodgates(接受率 = tokens-per-weight-read)。

## 4. M1 Max DRAM-bound 成本核算:每篇声称收益在 Inkling 上剩多少

| 收益声称 | 原场景 | Inkling R=2 DRAM-bound 下的真实存量 | 判决 |
|---|---|---|---|
| Floodgates 最高 7.5× | A100、32-loop 模型、elastic drafting | **~0**:32-loop 成本结构(单 loop 3%/步)在 R=2 不存在;R=2 单 loop 50%/步,break-even 1.5 tok/step。即使按 Ouro 接受率乐观外推也是 wash 或亏损(wave54 测算 5.1 vs 4.9,假设已偏宽) | 数字不可外推 |
| Floodgates 4-loop 5.1× | A100、R=4 dense | **部分存在但打折**:接受率优势真实(门 B 互证),但 dense verify "近免费" 在 MoE Inkling 不成立(wave28d:M8 unique experts ~24/visit ≈ 3.2GB/step 行宽成本) | 接受率可搬,成本模型必须重算 |
| deep-cache 条件 +1.3× | Ouro 系 | **存在且有独立实测**:门 B rR=0.9537 免训练一致率;是我们的正向资产 | adopt(作为 tap 设计证据) |
| TALA 12× KV 压缩 + 更强质量 | from-scratch 预训练 | **0**:无模型;且 KV 不在我们瓶颈上,即便有模型也不动 tok/s(SWA ring 有界) | reject |
| TALA 28.4% 训练 FLOPs 节省 | from-scratch | 不适用——我们不预训练 | n/a |
| MoLT 单遍历解码延迟打平非循环 | 其架构前提(严格前缀反馈) | **0**:Inkling 反馈含同位置依赖,数学不成立(非工程问题) | reject |
| MoLT 1.4× 数据效率(Qwen3.5 适配) | 100B-token 持续预训练 | **0**:预算差 1-2 个数量级;且收益是训练侧不是推理侧 | reject |
| MoLT 损失加权/投影设计先验 | 训练超参与消融 | **全额存在**:零成本,纯配置 | adopt(已入库) |

**注意力/H100-bound 才成立、对我们不成立的**:TALA 全部收益、MoLT 推理延迟打平、
Floodgates 的 batch 吞吐 1.9×(大 batch 下 MoE 行宽更糟)。Floodgates 的 accept-rate 杠杆
是三者中唯一在 DRAM-bound 轴上方向正确的。

## 5. 行动建议汇总

### Floodgates — defer
- **不做什么**:不投独立 Floodgates LoRA 训练(即使成本只有 15-30h A800)——它作为顺序
  drafter 输给 DFlash2,作为 merged-verify 件则不是独立任务。
- **做什么(已在做/已入库)**:
  1. LoopD Eq.1 TV+KL+CE 蒸馏损失并入 DFlash2 重训配方(dspark-v2-onpolicy-design.md,已提交)
     ——这件对 Floodgates 式 drafter 同样适用,一份损失设计覆盖两个路线;
  2. CB server merged-verify 设计里,mask slot attend verify pass 顺带写出的 deep KV 的
     **零额外前向**结构(floodgates-gatea 已识别为最大结构性红利)保留为架构目标;
  3. tap 深度(shallow vs deep cache 条件)登记为未来 drafter 训练的 A/B 变量。
- **如果未来要测,最小实验设计**:不训新东西——在 CB server merged-verify 原型上,
  用**未训练的** mask 行挂 verify forward 读 deep KV(门 B 已证免训练有 0.95 一致率),
  测 baseline 接受率 pos1/pos2 分解;若免训练 baseline 已超 DFlash2 训练后水平,
  才值得排 LoRA 训练。成本 = 纯推理侧改动,零 GPU 训练预算。预注册死刑线:
  免训练 pos1 命中率 < DFlash2 训后水平的 60% → 路线关闭归档。

### TALA — reject(路线)/ adopt(机理证据)
- 不开实验、不占队列。其 memory-bank 学习实验(Figure 2,bank 3.412→2.512 而质量不降)
  作为"跨 pass KV 冗余存在但中间 pass 不可全删"的受控证据,引用进 ctrlgate/kv-remap
  设计文档的证据节;**约束解读**:不要指望单一 pass 的 KV 能服务全部后续计算
  (TALA 自己的结果是中间 recursion 持续有实质贡献),kv-remap 的目标应是压缩而非消灭。

### MoLT — reject(推理与重训)/ adopt(超参)/ defer(设计先验)
- 已入库件不变:loop forcing 损失加权(1:2/1:4)待 ctrlgate-v2/loopgate 重启时使用;
  re-proj 与 CT1 先验归档至 yoco/dsa 设计文档。
- **新增校准**(molt-strata-adaptation 已判死 `--p1-weight` 为 vacuous 监督):MoLT loop forcing
  的正确同构对象是**跨 pass 共享或影响浅 pass 的接口参数**,不是下游 gate bias——未来任何
  "浅 pass 监督"实验必须先过梯度见证门(10-step smoke 打印 bank.grad),这个纪律适用于一切
  受 MoLT 启发的训练设计。

## 6. 三篇合并后的 wave 级结论

1. **自投机 block drafting 已经收敛出统一形态**(Floodgates/LoopD/Speculative Loop 三源):
   mask 行 + 共享 trunk LoRA + 蒸馏损失 + token-tree/merged-verify 调度。Inkling 的正确响应
   不是选边,而是把调度层(merged-verify/fallback)先做掉——drafter 选型在调度层就位后
   是便宜的 A/B。
2. **KV/深度冗余方向的火力全部在 R≥4**(FlashLoop 免训练、TALA/MoLT 重训),
   Inkling R=2 的收益轴不变:tokens-per-weight-read(接受率、merged-verify 行宽摊销)与
   bytes-per-token(expert dedup、unembed 位宽)。TALA 的"共享越多越好"若有一天变得相关,
   那只会在我们重训或换基座的世界线里——当前世界线没有这个按钮。
3. **训练侧证据纪律再加固**:MoLT 的 loop forcing 与 TALA 的 storage-pressure 学习都是
   "监督/压力改变跨 pass 信息组织"的实例;我们借其超参先验时必须过可训练面核查
   (p1-weight vacuous 教训),这是本轮三篇给训练管线最重要的方法论遗产。

## 附:证据锚点

- Floodgates 数字:PDF §1/§4(5.1×/7.5×/1.3×/1.9×),Table 7 训练成本;A100-80GB batch-1 声明 §4.1。
- TALA 数字:摘要 + §1 贡献段(12×/28.4%/0.041/2.01/17.11/23.7/32.2/57.2/1.92×/36× vs 6×);
  bank 数 3.412→2.512 见 §3.1;R² 0.423→0.190 与方差 0.352→0.162 见 §4.x 机理分析;
  反直觉共享范围结论 Figure 3 + §3.2 叙述。
- MoLT 数字:摘要(1.7×/0.75/2.1pp/1.4×/996.6 vs 1000.6 ms);作者单位 HUST+ByteDance Seed+U.Toronto;
  Table 3 损失加权、Table 2 re-proj、Table 8 CT1/CT2 转引自 molt-analysis-2026-12-03.md(已与原文一致)。
- Inkling 侧:门 B rR=0.9537(floodgates-gatea.md);MoE 行宽 wave28d;
  字节清单 wave29;成本测算 wave54-floodgates.md;调度消融 loopd-integration-spec.md §1.5。
