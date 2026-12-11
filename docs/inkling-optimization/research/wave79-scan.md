# wave79 侦察报告:looped/Inkling 生态增量(2026-12-04 → 12-07)

日期:2026-12-07 · 侦察员:wave79 · 只读扫描
一手来源:arxiv.org API + abs 页逐篇核验(ID/标题/日期/版本史)、HF API(createdAt/lastModified/model card)、GitHub API(认证)。arXiv 窗口事实:12-04(周五)后跨周末无新公告,主题检索序列最新条目止于 12-03。
**与 wave78 的关系:同日并行扫描,论文面重叠部分只做去重确认,不重复收录;本报告重心在 wave78 未覆盖或窗口边界上的增量。**

---

## 1. arXiv looped 新论文——窗口内零新增(论文面零增量)

- 组合检索 `"looped transformer" OR "looped language model" OR "recurrent depth"` 按提交日期降序:窗口内(12-04→12-07)**零提交、零更新**;最近的是 2612.06316 LoopDrive(12-03,自动驾驶域,无关)、2612.05572 LOON、2612.04683 Final-Loop Mixtures、2612.03418 LoopD、2612.03067 Shallow-RL、2612.02990 DLA v2——**全部已在 wave78 收录且已全部精读完毕**(loon/finalloop-mixtures/dla/shallowrl/tala/lla-deepread.md)。
- `lastUpdatedDate:[202612040000 TO 202612072359]` 窗口检索零命中,交叉验证一致。
- **判决:论文面零增量。loom v6 / lla-probe 的新颖性窗口内无新威胁,既有判决无一推翻。**

## 2. KV cache 压缩"第 5 家"——未出现;存量四家全部内部化

- 跨 loop KV 方向检索(`"looped" AND "KV cache"`,至 12-07):无 LLA/DLA/TALA 之外的新机制论文。
- 消歧两条边界线索:
  - **2611.39694 = TALA 原文本身**(Token-Anchored Latent Attention,v1 11-29,一手核验 abs 页)——不是第 4 家之外的独立工作,已在 tala-deepread.md 精读。
  - **2611.29092 Bergach SRFT**(11-21,一手核验:calibration-free 2-bit SRFT,Inkling-2-Mini 直接对象,1M tokens in 19.49 GiB、256K 17.09 tok/s = bf16 的 3.36×)——**不是新闻**:canonical-evidence.md 已记其 acceptance-EMA adaptive chain depth 以 `INK_SPEC_EMAK=1` 内部化移植。它是 post-hoc 量化路线代表,与 LLA(codec 蒸馏)机制正交,已属存量。
- **判决:KV 压缩线零增量。既有判决维持——TALA/FLM 预训练死、DLA 任务微调期、LLA post-hoc 唯一先例(外加已内部化的 SRFT 量化路线)。lla-probe 无新输入,优先级不变。**

## 3. speculative decoding 线——论文零新版,但社区出现首个第三方 Inkling 自投机 drafter(本轮最高价值)

### 3.1 论文/版本面:零增量

- LoopD(2612.03418)、LOON(2612.05572)、Floodgates 谱系:窗口内**无 v2、无新提交**(floodgates repo 最后提交 11-26,即 wave78 已记)。
- LoopAhead(2610.21594) v2 = 12-01、Towards One-Loop(2611.37142) v2 = 12-01:**均严格在窗口前 3 天**,属 wave78 边界存量;One-Loop v2 相对 v1 体积收缩(508→448 KB),若精读建议按 v2——已在 wave78 标记 abstract 级,维持。
- PackLoop/LoopCache/LoopSkim/LoopFill 等 2611 段投机工作:无新版。

### 3.2 ⭐ tarat122/inkling-selfspec-p1-draft(HF,12-06 创建)+ TarunTomar122/inkling-selfspec(GitHub,12-06,9★)——首个第三方 Inkling 1-pass 自蒸馏 draft,实测 1.93× 无损

一手核验(HF model card + repo 元数据):

- **机制**:Inkling-2-Mini 同一 checkpoint,1-pass + LoRA(r64/alpha128,全部 24 层 120 个 attention 投影,30.9M 参数)做 draft;**pristine 3-pass 原版做 verify**——self-speculative,draft/verifier 共享权重 bank,无需第二模型。另有 prompt-lookup copy 臂(4..2 token 匹配即免算续写)。
- **训练**:pass 蒸馏——teacher = stock 3-loop,student = 1-loop+LoRA,forward KL + label CE(alpha 0.5,T=1.0),1,237 条 ≤1024 token grader-verified 语料冻结 + 去重检查,3 epoch + 1 epoch anneal;teacher-forced top-1 一致率 **89.3%**。纯 KL 追加 epoch 只到 89.38%,**按预注册 NO-GO 不发布**——方法学罕见的严谨(预注册评估、95% bootstrap CI、冻结语料、NO-GO 记录)。
- **实测**(作者数字,H200 单卡 bs=1 greedy,eager HF harness,未复核):75 道推理/数学/代码题 **126s → 65s/answer(1.93×,48.2% 省时间,CI [43.5, 52.4])**,精度 84.0% → **85.3%**(不降);30 条日常聊天 1.54×。router 臂 `specp1:12:3.0:look2x15`,draft ≤12 tokens、margin<3.0 早停,verify 整块一次 forward。
- **判决:draft 对齐远期路线的"是否值得做"已被社区独立回答——值得,且配方公开。这不是论文不进精读队列,但其训练配方应进 draft 对齐设计文档参照表:1) LoRA 只贴 attention 投影(不碰 expert/residual),2) 教师用部署深度 3-pass、学生 1-pass,3) margin-based 自适应 draft 长度,4) copy 臂与 draft 臂并联。** 注意其 eager HF harness 数字与我们的 Metal 端数字不可直接比较;1-pass draft 的 gate 结构性无输入问题(shallowrl-deepread §7.2)在自投机语境下不成立——draft 不需要学会 gate 行为,只需高 top-1 一致率。

### 3.3 inkling-kernels 收敛"单 drafter 全场景"(12-06,三次提交)——DSpark 系再下一城

- dkrisman/inkling-kernels 12-06 提交链:"One drafter checkpoint for every prompt (E107, E108)" + NOTICE 固化——**algr-net/Inkling-2-Mini-dspark-long-algr(12-05 创建,12-06 更新,E107/E108 双实验记录于 NOTES.md)成为 oMLX 0.8.5 全线默认 drafter**。
- **判决:wave78 报告的 draft 选型重估信号有了后续——官方线收敛在 dspark 长 prompt 微调版上,Chriserer 换回 DFlash2 是个体量化 pack(Basalt NVFP4)的个案,不是趋势反转。对 draft 对齐线:algr(prompt 长度微调)与 tarat122(自蒸馏 1-pass)是两个互补的社区参照配方。**

## 4. GLM-5.4 技术报告——未落地(零增量,维持 watch)

- arXiv `all:"GLM-5.4"` 零命中;HF zai-org 最新官方模型仍 GLM-5.3(08-25)。**判决:维持 wave78 结论,loop 细节无官方披露,不投入。**

## 5. HF Inkling artifact 增量(12-04 后创建;监控目标状态一手核验)

**监控目标(全部零增量):** nokeepai/Inkling-2-Mini-Unbound lastMod 11-29(v3.1 之后无更新);raspy135/Inkling-2-Mini-Unbound-noloop lastMod 11-30;incoai/Inkling-2-Mini-DFlash2 lastMod 11-24。**判决:三个 Unbound 系监控目标窗口内零动作。**

**本轮新增值得记录:**

| 仓库 | 创建 | 判决 |
|---|---|---|
| `tarat122/inkling-selfspec-p1-draft` | **12-06** | **本轮最高价值**,见 §3.2 |
| `jackzampolin/Inkling-2-Mini-Gents-v3` | 12-06 | on-policy GRPO agent/tool-use 微调(gents-eval 28 套件 held_out **70.76% vs stock 65.70%,+5.06pp**,作者数字),**关键工程先例:合并产物完整保留 `mtp.safetensors` DSpark draft head + 上游精确 NVFP4/MXFP8 格式,vLLM 直载零 LoRA 开销**——证明 RL 微调不必牺牲投机解码,draft 对齐与 RL 对齐可叠加 |
| `mlx-community/Swift-Inkling-2-Mini-oQ5e/6e/8e` | 12-06 | oMLX v0.8.5 官方 re-quant(oQ8e = 5.619 bpw/17.47 GiB),纯搬运,零信息增量 |
| `injaneity/Inkling-2-Mini-D-LSA` | 12-04/06 | wave78 已收录(latent sparse attention adapter),无新动作,维持参考级 |
| `Episte/inkling2-mini-prose-modern-sft/dpo` 系列 | 12-06 | 文风微调小品,零增量 |
| 其余 12-04~06 新建(PrismSQL、appsec-lora、embedding、VortexQ、Hive、Heretic-Turbo 等) | — | 常规 quant 搬运/小 LoRA 玩具,零信息增量 |

## 6. Metal 推理引擎竞争线(Inkling tok/s 竞争)

| 引擎 | 窗口内动作 | 判决 |
|---|---|---|
| **nanoattention**(justrach,221★) | **v0.3.7 + v0.3.71 双发布(12-05)**:Qwen4-35B-A3B 视觉编码器 + DFlash2 引擎、Flint 1.1 g32 kernels、M1/M2 Metal 编译修复、**MLX Inkling presets(#4/#9)** | Zig+Metal 单二进制路线持续投入 Inkling——竞争线活跃;release note 未给 Inkling tok/s 数字,**其 Inkling 性能 UNVERIFIED**,下次 bench 对照前值得看一眼其 presets 的 kernel 配置 |
| **TensorFold**(ashhart,2.6k★) | v1.3.10(12-05)主打 Qwen4-35B TFQ Ultra pack;**v1.3.8(12-02,窗口前,wave78 未覆盖引擎轴)专为 Inkling-2-Mini EXL3 Metal 修复** | 活跃但窗口内 Inkling 直接内容少;1.3.8 的 EXL3 修复对 EXL3 格式用户有意义,对我们 oMLX 主线无影响 |
| **megakernel-zoo**(dangxingyu,72★) | 最后提交 11-23 | 零增量 |

## 7. Loom attention(2611.30634)跟进——零增量,再确认

- `"loom attention"` 全文检索仍仅原文 v2(11-24),无跟进/引用。HF `mr-andrey-isachenko/...Unslop-v3-loom`(12-02 创建)是**模型名蹭词**(merge 配方名),与 Loom attention 机制无关,勿误判为跟进。**判决:loom v6 新颖性窗口仍开着,维持 wave77/78 结论,按原计划发射。**

---

## 增量判决汇总

1. **arXiv 论文面窗口内零新增;既有判决(TALA/FLM 预训练死、DLA 微调期、LLA post-hoc 唯一先例、TileCheck 不可移植、Loom 零社区跟进)无一推翻。**
2. **本轮最高价值:tarat122/inkling-selfspec-p1-draft——首个第三方 Inkling 1-pass 自蒸馏 draft,1.93× 无损(作者 H200 数字),配方公开且方法学严谨。不进精读队列(非论文),但其四件套配方(LoRA-on-attention、3-pass 教师/1-pass 学生、margin 自适应长度、copy+draft 并联)应进 draft 对齐设计文档参照表。**
3. **draft 选型之争收尾:inkling-kernels 收敛 algr-dspark 单 drafter 全场景;DFlash2 回换是个案。Gents-v3 证明 RL 微调可零开销保留 DSpark head。**
4. GLM-5.4 未落地;Unbound/DFlash2/noloop 三监控目标零动作;Metal 引擎线 nanoattention 活跃但无 Inkling 实测新数字。

## 对当前实验线的影响

| 实验线 | 影响 |
|---|---|
| **loom v6 待发射** | **零影响**——arXiv/HF 无新威胁,headaxis 新颖性判决不变,按原计划发射 |
| **lla-probe** | 零新输入;SRFT/LLA/DLA/TALA 四家存量全部内部化,probe 优先级与设计不变 |
| **draft 对齐远期** | **优先级上调**——两个独立社区配方(algr prompt 微调、tarat122 自蒸馏)证明收益路径;"是否值得做"已闭环,设计问题收敛为"用哪个配方起点 + Metal 端 harness 怎么对齐数字"。tarat122 的 89.3% teacher-forced 一致率可作为我们 1-pass draft 的预注册参照点 |
