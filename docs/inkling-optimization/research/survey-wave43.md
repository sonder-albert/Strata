# Wave 43 调研报告(2026-12-01)

调研员:wave 43 独立研究员(deep-research 框架)。范围:2026-11-23 至 2026-12-01 的新论文与社区发布,对照 SKILL.md wave5-42 去重。质量不降是铁律:有损方法均标注质量风险。

判定原则:本报告只收录**未被 wave42 覆盖**或**比 wave42 条目有实质性新增细节**的条目。Floodgates 虽然 wave33 已有,但本次完成了全文+消融细读,方法细节大幅扩充,单独成章。

---

## 一、最高优先级发现:TML-d24-varloop-research —— 官方变量 pass 开源模型(★★★)

- 来源:https://huggingface.co/thinkingmachines/TML-d24-varloop-research (Apache-2.0,2026-11-20 随 Inkling 2 Mini 博客发布);博客 https://thinkingmachines.ai/news/inkling-2-mini/
- 核心方法一句话:与 Inkling-2-Mini 共享 pretraining+第一阶段 midtraining 的 24 层变循环研究模型,中间 12 层循环 **1-5 pass 推理时可选**(midtraining 按 1:2:6:2:1 采样 pass 数,post-train/RL 固定 3 pass),性能可外推到 10 pass(N-Hop Lookup 持续提升,no-CoT 时域 10 pass 不退化)。
- 数字结果(模型卡同权对比,1/2/3/5 pass):DeepSWE v1.1 0.7%/28.3%/47.4%/48.2%;SWEBench Verified 56.3%/76.5%/78.7%/79.6%;MRCR v2 8-needle 256K-512K 26.2%/65.2%/89.2%/92.1%;GraphWalks BFS 1M 5.7%/39.4%/52.1%/57.8%;闭卷知识类(SimpleQA、AA-Omniscience)几乎不随 pass 变化。no-CoT 时域(Think Fast):1 pass 16s → 3 pass 37s → 10 pass 40s 平台期。
- 可迁移性:**★★★**。这是同族(同 pretraining 血统、同 NVFP4/MXFP8 精度、同 24L 架构)第一个变量 pass 开源 checkpoint。
  - 直接翻案了我们"pass 削减死刑"的边界:死刑在 Inkling-2-Mini(fixed-3-pass)本体上依然成立(0.7%/3.3% 实测),但**同族存在一个变量 pass 不崩的模型**——LoopCD、shallow-readout、LoopSkim、自适应深度等全套"varloop 前提"技术在这个 donor 上有合法实验场。
  - 训练配方本身就是 UpLoop/loopgate 路线的设计输入:1:2:6:2:1 的 pass 采样比例、RL 固定 3 pass、以及官方警告"其他 pass 数性能低估了专训水平"——即非主导 pass 是欠训练而非不可训练。
  - 权重约 20GB、NVFP4+MXFP8 原生、32GB 统一内存可跑,llama.cpp/SGLang/vLLM/Unsloth 均有 GGUF/recipe。建议动作:下载 checkpoint,先测 pass1/2/3 的 GSM8K-canonical 与逐 pass teacher-forced NLL 序列(检验 weak-to-strong 单调性是否在 varloop 模型上恢复——这是 LoopCD 死活的根本前提)。
- 与现有路线关系:**加强 ctrlgate/one-loop/Floodgates 全部 pass 相关路线**(提供合法实验基座);与 engram/nvfp4 正交;对 spec-pipeline 构成"半竞争"——若变量 pass 本身可调,easy token 直接少跑 pass 与 spec decode 的收益需要重新分配。
- 质量风险:无(开源权重本身就是 ground truth);注意模型卡明说不要与 Inkling-2-Mini 直接比分(后段训练不同)。

### 附带:Inkling-2-Mini 官方博客新事实(wave42 未录)
- 中段循环 vs 末段循环的受控对比:loop 中间 12 层计算效率增益 1.51-1.91×,loop 最后 12 层只有 1.24-1.36×(step-2000 三组 eval 区间)——**层位选择量化证据,支持 ctrlgate/DSA graft 落点选中段**。
- 专家剪枝+蒸馏修复:384→128 experts 单次 midtrain 剪枝,随后 1T token 蒸馏自愈恢复剪枝前性能——FN-Prune/KEEP 之外第三条(官方级)专家压缩路径,且是"训练时修复"而非免训练。
- 原生 NVFP4 训练细节:20 层 expert 前向全程 NVFP4(含 pretraining 到 RL),最后 4 层 MXFP8,NVIDIA GB300 硬件加速内核加持,部署与训练同精度零转换损失——我们 nvfp4 kernel PR 的目标格式与官方训练格式一致,这是"格式正确性"的最终背书。
- 消息门控训练课程:gate 初始完全阻断 message(等价非循环模型),训练中逐步开大——UpLoop 近恒等初始化的官方先例,ctrlgate bias 方向的设计输入。

---

## 二、Floodgates(arXiv 2611.33896)全文细读 —— 方法细节补全(★★★)

- 来源:https://arxiv.org/abs/2611.33896(EPFL+KAIST,v1 2026-11-25);**官方 Apache-2.0 代码库 https://github.com/MisakiTaro0414/floodgates(37 stars,含全部 7 个模型的训练好 drafter 权重,HuggingFace 可下载)**;全文文本已存于本目录 floodgates.txt。
- 核心方法一句话:looped 模型尾部追加 k 个可学习 mask token,用**单个 loop iteration** 读 final-loop deep prefix cache 并行起草 k 个 token,LoRA adapter 仅 drafting 时激活(verifier 零改动、严格无损),深模型上再加 E 次 elastic refinement pass。

### 完整方法细节(wave33 没有的)

**训练配置**(Table 7 + Appendix A.2):
- rank-64 LoRA,加在**所有 attention+FFN 投影**(prelude/core/coda + 输入投影),adapter 与 mask embedding 均**零初始化**;冻结主干 bf16、adapter fp32。
- mask token 数 k=12(Thinking 模型 k=8);每序列均匀采样 64 个位置,单次冻结前向算出所有位置的 deep cache。
- 损失:位置 j 的 CE 权重 w_j ∝ e^{-(j-1)/4} 归一化——与我们 DFlash recipe 的 position-decay γ≈5-7 同族但形状参数不同。
- 数据:**target 模型自己的 greedy 生成**(self-generated,7,473 GSM8K + 7,500 MATH + 3,000 CodeSearchNet + 4,000 FineWeb-Edu)——与 SpecOPD/on-policy 共识一致。
- 成本:单卡 H100/B300 训练 3.8-14.7 小时,训练参数仅 30.8M-121.1M——**极廉价,我们 SQ-10 tap 数据管线可直接复用**。
- 优化器:AdamW β(0.9,0.95),lr 4e-4→4e-5 线性衰减,clip 1.0,batch 8。

**Verify 协议**:
- greedy 下 argmax 前缀接受;sampling 下标准 rejection sampling(lossless)。
- **预算自适应批量 verify**:用 draft 置信度连乘 π_b,j = ∏α 估计各槽位接受概率,按总预算 M 选 top-M 槽位,M* = argmax (B+Σπ)/T(M),T(M) 初始化时 profiling 一次——**这是 D-cut 思想在并发服务下的解析化形式,与我们的 verrow/planner_recalib 直接同构,且多了"跨请求分配"维度**(我们只做单流深度)。
- elastic drafting:E 次 refinement 把窗口扩到 W>k,末位 token 复制填充,E=0 用于浅模型(R=4),E=24 用于深模型(R=32),**在 32-loop 模型上接受 19-29 tokens/step**。Inkling 只有 3 pass → 单 loop = 1/3 步,只能走 E=0 路线。

**关键消融**(Table 15,全部训 8K steps):
- k=16 比 k=12 接受率更高(7.69→8.26 GSM8K)但吞吐几乎不变(475→477)——宽 draft 免费;
- **Markov head(DSpark 式前 token 条件 logit bias,a∈R^128,B∈R^{128×|V|} 零初始化)两项任务全面提升(7.69→8.00 / 6.46→6.98,吞吐 482 最高)**——这是对我们 DSpark bilinear predecessor/successor 设计的独立验证,方向相反(我们 codebook 大、他们 rank-128 单投影);
- rank 32 → rank 64 收益小(465→475),噪声替代学习 mask 有损失(451),16 采样位置明显不足(449)。

**对 gate-B(q60)最重要的四个数字**:
1. **Table 4**:训练后的 drafter 读 deep cache vs shallow cache,Ouro-1.4B 5.04×/4.42×,Recurrent-Llama 4.93/4.35 —— **即使训练后,deep-cache 优势只有 11-22%**。说明 deep prefix conditioning 是增强而非全部;adapter 训练本身才是主贡献。
2. **Figure 4**:未训练时 Ouro-1.4B(全栈循环,与 Inkling 同拓扑)读 final-loop cache 一致率从 88% 崩到 33%,而 prelude/core/coda 三段式模型(Huginn/Recurrent)从 41-88% 升到 70-94%——**wave39 gate-B 预注册假设的论文原文确认:Inkling 拓扑上 Ouro-syndrome 是必然的,LoRA 训练是硬性前提**。
3. **Table 3 头对头**:单 loop Floodgates(深度=25% decode step)5.48-5.54× **胜过了 5 层 DFlash block drafter(深度=5%)的 4.05-4.32×**,参数量还少 4.5×(61M vs 278M)——理由:独立小网络容量上限 vs 共享全部参数+读 deep cache。**这是对"DFlash2 复训"路线最直接的竞争证据**:在 looped 模型上,pass-1-子集+deep-cache 的单 loop drafter 可能比独立 DFlash2 draft 更强。建议按 wave33 既定计划:同一份 SQ-10 tap 数据上 A/B 两条路线,一刀见血。
4. **Appendix B.8**:Floodgates 与 cross-loop KV sharing(所有 verify loop 共享 final-loop cache)直接组合,精度损失 ≤2 分,GSM8K batch 上限 16→320——loop-KV-discipline 与 spec pipeline 可堆叠的实证。

- 可迁移性:**★★★**(代码、权重、配方全开;Inkling 3-pass 预期 1.3-1.8× 而非 7.5×,勿过度承诺)。
- 与现有路线关系:**竞争 DFlash2 复训 / 加强 spec-pipeline 整体设计**(mask 并行起草+deep cache 是比独立 draft 更贴 loop 架构的形态);与 D-cut 正交可叠加(他们管宽度/预算分配,我们管深度);与 DMTP 正交(首 token 来源问题在 Floodgates 框架内不存在——slot 0 就是当前 token)。
- 质量风险:无损(greedy 严格 verify);唯一注意点是 Appendix D.4 自己承认 SGLang 批量形状会改变 attention/MLP 归约顺序,近 tie 翻转会改变贪心轨迹——**这精确印证了我们 wave32 的"宽 verify flip"三连证据:serving 层没有任何调度改变是真正 bit-exact 的,E1(output-equivalent)口径必须带 near-tie margin 报告**。

---

## 三、Loop-Behind(HF blog / 清华,2026-11-24)—— loop 收益归因分解(★★★)

- 来源:https://huggingface.co/blog/XijieGong/loop-behind-rethinking-where-extra-loops-pay-off-i;代码 https://github.com/XijieGo/LoopBehind;全文文本存于本目录 hf_loop_behind.txt。
- 核心方法一句话:把"当前 token 多跑 loop 精炼自己"和"前人 token 的深层 Loop KV 供后人读"两个效应解耦测量,发现**额外 loop 的收益主要来自写更深的 KV 给后面的 token,而不是精炼当前 token 的读出**;据此提出 Loop-Behind(LB)解码:读出提前到第 1 loop,剩余 loop 与后续 token 在**同一 forward pass** 里并行推进。
- 数字结果:Dory-4B 12 benchmark,L₁[KV₂](1 loop 读 2-loop KV)47.3% ≈ 原生 L₂ 47.7%,而 L₂[KV₁] 仅 41.3% ≈ L₁ 40.5%——KV 深度贡献 6.8/7.2 分,当前 token 精炼只贡献 0.8 分;token 级分布追踪(1000 个分歧位置)同样成立。LB 无重训匹配 L16 精度、1.75× 加速(Huginn);带宽 bound 下实测 1.36-1.53×,接近理论界;**FLOPs 不降反靠权重摊销加速**(L 个不同 loop 阶段的 token 共享 recurrent 权重和 prefix KV 的单次读取)。KV cache 降到单 loop 大小(每 loop 覆写自己的 KV 槽)。
- 可迁移性:**★★★ 归因 / ★★ 方法本身**。
  - 归因结论对我们极其重要:它解释了我们自己的全部负面证据——wave23 FlashLoop token-skip 死(跨 pass Δh 弥散、无 token 间记忆)、wave37 one-loop hidden 预测死(pass 出口状态编码的是"迭代进度"非连续动力学)——**因为 loop 的主要功能根本不是精炼当前 token 的状态,而是给未来 token 生产深层上下文**。这直接改写了 pass 削减的收益结构预测:砍掉当前 token 的 pass 损失小(0.8/7.2),损失在于后继 token 读不到深 KV。
  - 方法本身对 Inkling 有**论文自己证实的结构性障碍**:Ouro(与 Inkling 同为全栈循环)L₂[KV₄] GSM8K 从 65.7% 崩到 0.2%——机制是 loop-1 早期层处理原始 embedding、后期层处理全栈输出,key 分布漂移导致浅 loop 读不动深 KV。Inkling 的 gate-B 负预期再次独立确认。
  - 但 LB 的**调度层思想**对 CB-server 有独立价值:它本质是把 R 个不同 loop 阶段的 pending token 打包进同一 forward 摊销权重读取(与 PackLoop/merged-verify 同族),且 KV 只需单 loop 大小——若 Inkling 采用 GLM 式跨 pass KV 共享,LB 是"serving 形态"的一个参照。
- 与现有路线关系:**加强 crosspass-KV 研究方向**(提供机制性解释:为什么要共享/压缩的是 pass 写的 KV 而非 pass 读出的状态);与 Floodgates 部分竞争(Floodgates 也读 deep cache);对 prefill-1pass(wave20 已测正)提供理论解释:prefill 阶段 token 的"精炼"不重要,重要的是留下 KV。
- 质量风险:LB 本身不是 bit-exact(L>2 时平均掉 1 分);归因结论无损,可直接采用。

---

## 四、KV/循环结构新论文(11月下旬,均为 wave42 未覆盖)

### 4.1 TALA:Token-Anchored Latent Attention(arXiv 2611.39694,2026-11-29)★★
- 一句话:把 KV 拆成"每 token 从初始表示派生的共享 base latent(跨全部层+全部 loop 复用)+ 每 stage 紧凑 latent",每层解码 base+stage 后相加再进 attention。
- 数字:等 token pretraining 下约 12× KV 压缩 + 训练 FLOPs −28.4%,验证 NLL 更低、RULER-NIAH 更高;IsoFLOPs 横扫全部三个 baseline。
- 可迁移性:★★(pretraining 级改造,属于"far retrain tier");但它把 wave12 的 crosspass-KV 文献(Looped Latent Attention/BeNice/MELT)推进到了**生产级配方**:base+stage 分解正是我们 crosspass 测量观察到的"相邻 pass 质量保留 0.76-0.79 但不能塌缩成单 state"的架构化解法。
- 关系:加强 ctrlgate 之后的 far-retrain 设计空间;与 engram 正交。质量风险:需 pretraining,不在近期路线。

### 4.2 MoLT / U-MoLT:Mixture-of-Loops Transformer(arXiv 2611.34923,2026-11-25)★★
- 一句话:相邻 loop 之间传什么?MoLA 用 KV 当跨深度/跨 loop 的选择性记忆;MoLT-KV 从 embedding 重启、读当前 loop 局部 KV+前 loop 记忆 KV,消除同位置跨 loop 依赖,配合 loop forcing 并行训练,实现超出训练 loop 视野的单遍历 MoL 解码。
- 数字:400B token pretraining,U-MoLT 超 OLMo3(700M 上 1.7× CE token 效率;3B MoE 上 10 域 PPL −0.75、10 任务 +2.1pp);Qwen3.5-0.8B 续训 100B token 全面降 CE;推理延迟与非循环 OLMo3 持平(996.6 vs 1000.6 ms)。代码开源(hustvl/MoLT)。
- 可迁移性:★★。SKILL.md 结构杠杆表第 6 条"MoLT-style cross-pass attention residuals"的正主终于有完整论文——**KV-as-loop-memory 比 attention-residual(深度注意力)更省**:残差流可以重启,跨 pass 信息走 KV 通道。这是 Inkling message-passing 机制的远亲,验证了"message 通道"设计空间远未收敛。
- 关系:加强 ctrlgate/loopgate 长期重训设计;质量风险:pretraining 级。

### 4.3 RLD:Rectifying Latent Dynamics(arXiv 2611.37814,2026-11-27)★★
- 一句话:loop 超深度崩溃的两个机制(首 loop 更新过猛直接进错空间;后期随机漂移把对推成错),用 <5M 参数的三件套治:Recurrent Depth Modulator(注入深度信号+按 token 难度/迭代轮控制更新幅度)+ Latent Residual Rectifier(平滑轨迹)+ Update Clipping。
- 数字:LoopVL 2× 训练深度时 vanilla 掉 80.7%(ChartQA),RLD 保留 95.2%;**looped LM 标准 SFT 超出训练深度 GSM8k 掉 77.2%,RLD 只损失最高分的 0.8%**;泛化到未见过的深度。
- 可迁移性:★★。与 FP-Solve 同一目标(变量 pass/超深度稳定)但路线相反:FP-Solve 是闭式无训练修,RLD 是小型可训练 modulator——**两者可以叠加也可以互为对照组**。"Recurrent Depth Modulator 注入深度信号"暗示 varloop 训练需要显式 depth embedding,GLM/Inkling 的 per-pass gate 是隐式版本。
- 关系:加强 ctrlgate/FP-Solve 家族;竞争关系弱(参数量级不同)。质量风险:训练型,需 adapter 管线。

### 4.4 SwiftLoop(arXiv 2611.31481,2026-11-23)★★ —— MoR 方向的实质进展
- 一句话:推理时 position-wise freezing 的选择性循环精炼——用 hindsight supervision 学轻量冻结策略,两个判据:**K/V 可复用性(内部表示层)+ 功能影响(输出层)**,实现跨循环深度和活跃宽度的自适应算力分配。
- 数字:摘要未给具体倍数,声称 favorable accuracy-computation trade-off + measured inference acceleration,并可用于 recurrent prompt prefilling。
- 可迁移性:★★。**这是 MoR adaptive depth 本周期的主要新进展**——原 MoR(2507.10524)之后只有领域适配(MoR-MLLM 多模态 2610.08830、MoR4Rec 推荐系统 2611.29462),语言模型主线没有大的开源实现突破;SwiftLoop 把 MoR 思想移植到 looped implicit reasoning 且用 K/V reusability 作冻结判据——**与我们 crosspass-KV 测量(q21/q22 管线)共用同一套探针基础设施**,K/V 可复用性判据可以直接借来做 ctrlgate 的 skip 信号。
- 关系:加强 ctrlgate;与 one-loop/FP-Solve 同家族。质量风险:训练型冻结策略,有损风险中等(需对齐验证)。

### 4.5 Altum:LLM 制造 looped transformer(arXiv 2611.38273,2026-11-27)★
- 一句话:不重训,让前沿 LLM 当 agent 在 sandbox 里直接诊断+改写 looped transformer 权重,修复超深度 hesitation("Wait/Hmm 重启"模式)——自动发现了 gain scaling + 5 个 hesitation token 的 readout edit。
- 数字:Ouro 超训练深度 1 loop 时比原模型最佳深度还准。
- 可迁移性:★(方法论有趣但难复现,agentic weight-editing 的工程质量未知);**对我们的价值是诊断线索**:超深度崩溃的行为表现是"hesitation 重启",与 Inkling passes=1/2 崩溃的"答对后永不终止的元评论复读"是同一家族——noloop/anti-loop 训练和 FP-Solve 修复的对象在行为层统一了。
- 质量风险:高(agent 编辑权重,无严格验证协议)。

### 4.6 LoopAhead 正式版(arXiv 2611.40037,2026-11-29)★
- 一句话:LoopAhead(2610.21594)的修订正式版,training-free,early bonus logits 维持长 draft + 在线 draft automaton 在 final verify 完成前就吸收一阶段 top-k 预测构造紧凑 draft tree + block wavefront pipeline。
- 数字:6 模型 5 benchmark,SGLang AR 上 3.75-7.97×。
- 可迁移性:★。**质量风险警示**:D.1 自查表 Ouro-1.4B GSM8K 79.69→75.78 掉了 3.9pp,作者归因于 SGLang 批量形状改变归约顺序的浮点非确定性(D.4 诚实承认)——这与 wave32 测量三连(Vega-Fafnir 等)互证,但按铁律**这不是 lossless**。且 shallow-logits drafting 依赖 varloop 训练前提,wave22 已在 Inkling 实测判死(85% 深度一致率仅 27.7%)。对 Inkling 只取"draft automaton 在 verify 完成前预热下一轮候选"的调度思想,与 single-sync pipeline 同族。
- 关系:竞争 LoopSkim/LoopFill 家族;对 spec-pipeline 是调度层参考。

### 4.7 What Survives a Loop(arXiv 2611.40948,2026-11-30)★
- 一句话:encoder/decoder 对称实验——Looped Attention Residuals 让每个 sublayer 单独加权本 pass 的早期输出+按 pass 分列读取历史,4-pass encoder +10.23pp、decoder 仅 +0.96pp。
- 可迁移性:★(规模小、偏 encoder);价值在于**attention-residual 对 decoder 收益微弱的受控负证据**,与 ARLoop 的正面证据形成张力——细化认知:ARLoop 的收益可能主要来自窗口化深度注意力的归纳偏置而非历史读取本身。Inkling 已有 attn-res,此条仅作认知校准。
- 质量风险:不适用(训练架构研究)。

### 4.8 综述:Looped Transformers: Architecture, Training, and Inference(arXiv 2611.35712v2,2026-11-26)★
- 三轴统一分析(架构/训练/推理)+ 应用约束选型框架,作者自己强调"recurrent compute 减少不一定转化为实际效率增益"——与 LoopTitan 的 iso-compute 结论一致,适合作为文献地图校准我们 survey 覆盖度。无新方法,★存档。

---

## 五、Apple Silicon / Metal 推理生态(11月下旬-12月初)

### 5.1 llama.cpp PR #33272:Metal tensor API 自动检测(2026-11-28)★★ —— 对 nvfp4 kernel 设计有实质影响
- 来源:https://github.com/ggml-org/llama.cpp/pull/33272(open)
- 内容:检测 GPU family(Apple9+)而非硬编码 M5/M6/A19/A20,以便未来芯片自动启用 **Metal tensor API**。
- 关键推论:**llama.cpp 已在 M5 代芯片上使用 Metal tensor API(neural accelerators/张量核路径)**——这直接冲击我们 SKILL.md 里"Apple7 无 tensor cores,nvfp4 dequant 只能走 simdgroup"的假设边界。M5/M6 代有神经加速器,fp4 相关计算可能有硬件张量核路径;我们 nvfp4 PR 目前只验证 Apple7(M1 Max 是更早代际),若 upstream 目标包括 M5+,kernel 需要双路径或至少确认 tensor API 是否覆盖 fp4 混合精度 GEMM。**行动项:查 Metal tensor API(MTLTensor)公开文档确认 dtype 支持矩阵,决定 PR 的 kernel 分层**。
- 风险:无(纯推理基础设施情报)。
- 另:llama.cpp PR #33430(12-01)"keep MUL_MAT weight scale off skipped MoE slots"——MoE 跳过槽位的 scale 处理 bugfix,与我们 grouped-MoE kernel 的 skip 路径相关,值得 diff 一眼。

### 5.2 mlx-lm PR #2124:MiniCPM5 携 DSpark 登陆(2026-11-30)★★
- 来源:https://github.com/ml-explore/mlx-lm/pull/2124
- 内容:OpenBMB MiniCPM5-15B-A2.5B 支持,**`--speculative-algorithm DSPARK` 成为 mlx-lm 一等公民参数**,SGLang 侧也有对应 PR(sgl-project/sglang#52071)。
- 意义:DSpark draft schema 继 DFlash2 之后也成为跨引擎事实标准的证据——新发布的 MoE 模型原生带 DSpark drafter。**守住我们 draft 的 schema 兼容性 = 全世界引擎免费部署**(wave34 结论的又一次加强)。
- 行动项:MiniCPM5 的 DSpark config 值得 diff 对照,看 OpenBMB 在哪些维度上偏离/扩展了 schema(尤其 verify 宽度策略和 MoE 适配)。

### 5.3 mlx-lm PR #2077:NVFP4 expert scales 张量并行分片(2026-11-18)★
- NVFP4 MoE 的 per-expert global_scale 在 TP 下必须全 rank 复制而权重分片——实现细节,对单 Mac 无直接影响,但确认 MLX 上游已在认真维护 NVFP4 专家路径,我们 kernel PR 的上游接受度环境良好。

### 5.4 nanoattention 无新版(v0.3.4 即最新,2026-11-30)○
- main 分支最后提交 11-30;`cursor/add-2dsd-looped-decoding-9cd1` 分支有"paper-faithful token+depth speculative decoding(2DSD)"实验(11-26)——token×depth 二维投机调度,若合入 main 值得关注,目前无新数字。**wave42 的 v0.3.2→v0.3.4 归因分析无更新**。

### 5.5 GLM-5.4 生产推理细节补遗(官方 docs,最高优先级原始信源)★★
- 来源:https://docs.z.ai/guides/llm/glm-5.4(全文存于 glm54_docs.txt)
- wave12/27c 已有要点之外的**新增细节**:
  1. **gate 的精确形式**:β ∈ (0,1),由该 pass 输入经 RMSNorm + linear + sigmoid 产生,x₁ = x₀ + β₁(h₁−x₀),x₂ = x₁ + β₂(h₂−x₁)——比 wave27c 更完整的数学形式。且官方确认训练后分工:"pass1 小 β 保守写建全局上下文,pass2 大 β 全量写精炼;**难 token 在 pass1 就更激进**"——我们 ctrlgate 偏置方向的工业先验,wave31 的 zero-cost measurable prior 可以直接对照测量。
  2. **IndexShare 分组细节**:GLM-5.2 起每 4 个 sparse attention 层共享一个 indexer(组首层计算,后三层复用);loop 段内第二 pass 完全跳过 indexer 复用首 pass 索引——跨 pass 索引复用是叠加在跨层复用之上的第二层复用。
  3. **分层结构精确**:78 层 = 26 prelude + 28 loop×2 + 24 coda(每层 token 过 106 层,+36% 层计成本,训练算力仅 +10%)。
  4. **生产吞吐的代价声明**:200 tok/s 离峰/70-80 峰值,官方明说"loop 放大 kernel 碎片开销,必须系统级融合消除中间读写"——与 ExactLoop 互证(wave34 已录,此处为官方原文确认)。
  5. **官方承认局限**:"marathon thinking"过长思考循环仍在;**自适应计算(难 token 动态多循环)明确列为未解决的开放问题**——MoR/adaptive-depth 在 750B 生产规模尚无解,我们的 ctrlgate 若走通是差异化贡献。
- 可迁移性:★★(架构先例+训练配方证据);正式技术报告**至今不存在**(多方检索确认),官方博客+docs 就是全部一手材料。

---

## 六、NVFP4/MXFP4 量化新工作

### 6.1 MXFP4 vs NVFP4 配方不可迁移(arXiv 2611.32873,2026-11-24)★★
- 一句话:6 模型×3 微缩放格式系统研究,**有效量化配方是格式依赖的**:MXFP4 从 rotation+误差修正 PTQ 受益大,NVFP4 因更细粒度 scale 捕获更多块内变化而**从 rotation 受益少**。
- 可迁移性:★★。对我们 nvfp4 PTQ gate 的直接指导:**不要把 MXFP4/GPTQ 系的 Hadamard rotation 收益当成默认前提**;Inkling 是原生 NVFP4 训练(无需 PTQ),但若做任何再压缩(如 shortlist/低位),rotation 的收益需要按格式重新测量。
- 质量风险:论文本身是质量研究,无损。

### 6.2 Hopper 无 FP4 硬件的 4-bit KV 解码(arXiv 2611.30027)★
- FlashInfer 的 NVFP4 KV kernel 只达带宽 10-19%,作者用指令预算分析(7 inst/byte)+ 解码-加载重叠做到比 TRT-LLM XQA/FA4 FP8 快 1.10-1.48×。
- 可迁移性:★(CUDA 专属,但**方法论可移植**:用每字节指令数预算分析 kernel 是否达成带宽上限——Metal 端 shader 同样适用,可作为我们 fused-decompress kernel 的验收分析框架)。且 KV 压缩在 Inkling 4K ctx 收益 <2%(wave42 已判),优先级低。

### 6.3 ZenMargin(arXiv 2611.39144)○ / AscMLA(2611.26106)○ / FP4 训练流量(2611.39032)○
- ZenMargin:two-limb NVFP4 attention,K 平滑+Hadamard+margin gate,95-99% 块只读 primary limb——长上下文 FP4 attention,4K ctx 无关,存档。FP4 训练流量优化是 Blackwell 训练侧,与我们推理 PR 无关。

---

## 七、其他值得记录的生态信号

- **Locsic 长文**(2026-12-01,https://locsic.com/thinking/glm54-loop-transformer/):GLM-5.4 循环架构的中文圈最完整分析,且**以 Inkling 2 Mini 为"如何测试 looped 模型"的范本**——引用 Epoch AI serial-steps、Ouro KV-sharing 消融(first-pass-only KV: GSM8K 78.92→18.73!这是 crosspass-KV 重要性的又一个受控数字,方向与我们共享-KV 假设相反,值得核对 Ouro 原文 Table 14)、以及 HF 博客的 gated-loop 玩具实验(gate 在 pass 16 关闭、norm 增长 17-27×)。生态位证据:我们的工作对象正成为学术圈 looped-model 测量标准。
- **HF 官方博客 "Looped Transformers: Thinking twice with the same weights"(2026-11-25,David Louapre)**:玩具规模受控实验(0.6-2M),gated loop 变体 vs 朴素重复、记忆容量(bit/参数)与 loop 数无关——支持"知识容量是参数函数、loop 只加计算"的官方叙事(Inkling 博客同结论)。
- **GPT-6 Astra/Sol system card 引用 looped 内容**(Locsic 文末信源列表):未深挖,标记待查——若 GPT-6 系有 loop 元素,工业验证再+1。

---

## 八、Top-3 发现(给整合者的优先序)

1. **TML-d24-varloop-research(★★★)**——官方变量 pass 开源模型,同族同精度,直接提供 varloop 实验基座。它把"pass 削减死刑"精确化为"fixed-checkpoint 死刑、varloop-trained 合法",LoopCD/shallow-readout/自适应深度全部有了合法实验场;训练配方(1:2:6:2:1 pass 采样、RL 固定 3 pass)是 loopgate/UpLoop 路线的设计输入。**第一行动:下载,测 pass1/2/3 canonical GSM8K + teacher-forced 逐 pass NLL 单调性。**
2. **Floodgates 完整方法+开源(★★★)**——单 loop+deep-cache drafter 头对头击败 5 层 DFlash block drafter(5.5× vs 4.2×,参数少 4.5×),训练成本单卡 4-15 小时,rank-64 零初始化 LoRA+自生成数据+指数衰减 CE。这是对 DFlash2 复训路线最强的竞争证据;Apache-2.0 代码+7 个训练好 drafter 可直接解剖。gate-B 预期管理:Inkling 拓扑必读 Ouro-syndrome(未训练 88→33),训练后 deep-cache 增益 11-22%。**行动:同一 SQ-10 tap 数据上 A/B Floodgates 式 vs DFlash2 式。**
3. **Loop-Behind 归因分解(★★★归因/★★方法)**——"loop 收益 95% 在 KV 深度而非当前 token 精炼"(6.8/7.2 vs 0.8/7.2 分)统一解释了我们全部 pass 间负证据,并给出 crosspass-KV 工作的机制性正当性;同时其 Ouro 崩盘结果(65.7→0.2%)从拓扑上再次确认 Inkling 的浅层读深 KV 必须训练。**认知更新:prefill-pass-skip 与 KV 共享是同一枚硬币的两面。**

荣誉提名:llama.cpp Metal tensor API(#33272,nvfp4 kernel 设计假设需要更新)、GLM-5.4 gate 精确形式+IndexShare 分组细节、SwiftLoop 的 KV-reusability 冻结判据(与 crosspass 探针设施复用)。

---

## 附:本目录证据文件
- `floodgates.pdf/.txt` — Floodgates 全文
- `glm54_docs.txt` — z.ai 官方 GLM-5.4 文档全文
- `tml_inkling2mini.txt` — TML Inkling-2-Mini 博客全文
- `tml_d24_varloop_card.md` — 变量 pass 模型卡原文(含完整 benchmark 表)
- `hf_loop_behind.txt` — Loop-Behind 全文
- `loopahead2.pdf/.txt` — LoopAhead 正式版全文
- `locsic_glm54.txt` — Locsic 分析文全文
