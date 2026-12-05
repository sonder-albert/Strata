# RIVET(arXiv 2612.01990)适配 strata/Inkling-2-Mini 设计文档

日期:2026-12-03。依据:论文原文(arXiv 2612.01990v1,2026-12-01)+ 本仓库代码只读审查(`engine/src/inkling2/metal/ink_metal_runner.h`、`ink_metal_codecs.metal`、`ink_metal_main.cpp`、`docs/inkling-optimization/SKILL.md` 测量档案)。未修改任何仓库文件。

---

## 1. RIVET 机制精确描述

RIVET 是 training-free、lossless 的 MoE 自投机框架:**草稿路径和验证路径是同一个模型的两次独立 forward**——草稿跑"裁剪版 trunk",验证跑完整 trunk。只有草稿被稀疏化,验证一字不动,lossless 论证因此是平凡的:标准投机验收规则(greedy 逐 token 比对 / 采样用修正拒绝采样)保证输出分布与纯目标模型一致,草稿质量只影响接受率,不影响正确性。

### 1.1 三级决策(全部在线、逐请求、零训练)

**第一级:verifier 反馈识别低影响 FFN 层(在线统计,非离线)**
- 关键洞察:验证 forward 本来就全量执行每个 FFN,所以可以在验证时"顺手"测量每层贡献,不需要任何额外 forward。
- 每层贡献度:对验证窗内有效前缀 V_r(到首次拒绝为止)的每个位置 t,计算 `e_l = ||f_l|| / (||u_l|| + ||f_l|| + ε)`,即该层 FFN 输出范数相对残差流输入范数的比例。u 是进入 FFN 的残差流,f 是 FFN 输出。
- 跨轮指数平滑:`μ_l,r = β_s·μ_l,r-1 + (1-β_s)·e_l(r)`。因为验证永远跑全量,即使某层在草稿中已被跳过,统计照样更新,不会饿死。
- **跳几层由接受率历史决定,不由贡献度决定**:轮收益率 `y_r = (a_r+1)/(Γ_r+1)`(a 为接受长度),指数平滑得 ȳ,再减去波动惩罚 λ_d·d_r 得可靠度 b_r;一个有界滞回控制器根据 b_r 增/减/保持跳过预算 Z。贡献度 μ 只决定**跳哪些**(取非保护集里 μ 最小的 Bottom-Z),b_r 决定**跳多少**。前几个和最后一个 routed FFN 在保护集 P 内不可跳过。被跳层只跳过 routed FFN,attention 和残差路径保留。

**第二级:router 统计分配每层 expert 预算(逐 token、逐层)**
- 用当前草稿 token 的原生 router 分布,不需要第二次路由。
- 累积质量:`M(k) = Σ_{i=1..k} p_(i)`,p 是 top-K_T 内归一化的排序后权重;`1-M(k)` 是只执行前 k 个专家时丢掉的 router 质量。
- router 熵不确定度:`H = -1/log(K_T) · Σ p_(i) log p_(i)` ∈ [0,1]。分布越平越不确定。
- 熵修正的保留目标:`τ = clip(τ0 + δ(2H-1), τ_min, τ_max)`——低熵(集中)分布允许更小预算,高熵保留更多。
- 预算:`K_l,t = min{k : M(k) ≥ τ}`。

**第三级:router 分数选 expert**
- 按原生 router 排名执行前 K_l,t 个专家,**保持原始门控权重、不重归一化**。无专家预测器、无学习参数。

**外加:请求自适应草稿长度**
- 效用 `U(g) = Â(g)/(1+g·η)`:分子是按位置指数衰减的接受率估计,分母是 1 次验证 + g 个草稿 token 的归一化成本;取 argmax。两条因果护栏:拒绝后期望长度封顶在"接受前缀+1";相邻轮长度变化不超过 Δ_max。首轮由 prefill 分布集中度初始化。

### 1.2 五个定向问题的答案

1. **低影响层识别:在线**。统计来自每轮验证 forward 的副产品(每请求独立维护),没有任何离线标定或训练。
2. **预算分配的 router 统计**:排序后 top-K 权重的累积质量 + 归一化熵,二者合成逐 token 逐层的保留目标 τ,预算 = 达到 τ 的最小专家数。
3. **draft/verify 耦合:两遍独立 forward**。草稿 Γ 个 token 逐 token 串行跑裁剪 trunk;然后一次全量 trunk 验证整段。不是同一 forward 内的稀疏化。
4. **lossless 论证**:验证路径逐比特是原模型,验收是标准投机规则;草稿稀疏化只改变提议质量,不进验收等式。KV 按各自前沿裁剪提交。
5. **batch 大保持率更好的原因**:随 batch 增大,routed FFN 在草稿延迟中的占比上升(论文实测 B=1 时 16.73% → B=16 时 28.61%,成为最大单项),注意力占比也从 4.8% 涨到 18.7%;稠密自投机方法在 batch 大时因 GPU 利用率饱和而失效,而 MoE 的草稿裁剪恰好砍在占比增长最快的部分。B=16 时 RIVET 只损失 19.24% 的 B=1 加速比,Fixed-Top4 损失 24-28%,Draft&Verify 损失 39%。

### 1.3 论文实测数字(单卡 RTX PRO 6000,vLLM 0.11)

- 最高 1.55×(DeepSeek-MoE-16B),Qwen3-30B-A3B 上 macro 约 1.40×,接受率 α 85-90%——与 Fixed-Top4 的 α 相当甚至略高,说明**接受率主要来自"用 trunk 自己当草稿"的分布对齐,裁剪本身几乎不损失 α**。
- 消融(B=1, Qwen3-30B):expert 裁剪贡献 +0.354(占绝对大头),verifier 反馈跳层 +0.017,自适应长度 +0.030。**跳层的直接收益很小**——它的价值在于配合。

---

## 2. 我们引擎的结构事实(代码核对结果)

### 2.1 MoE 执行路径(`ink_metal_runner.h` ~L2840-3160,`ink_metal_codecs.metal` L3326+)

每个 visit 的 MoE 子层:router 是**精确 FP32 sigmoid + bias + route_scale=8,top-8/128,权重在 top-8 内归一化**(`ink_router_topk8`)。然后:
- M==1:`ink_router_topk8_plan_m1` 融合 topk+plan,一次 dispatch 产出唯一专家表 `uexp/uoff/ucnt/pair_list` + 间接 dispatch 元数据,消掉 48 个 barrier。
- M>1:`ink_router_topk8` + 独立 `ink_moe_plan`——**已经按 counting-sort 做窗内专家去重**:同一 verify 窗内多行命中同一专家只读一次权重(`pair_list` 把多行归并到同一 expert bin)。
- 执行:`ink_moe_gu_situ`/`ink_moe_dn`(或 sk23/sf4/mx8/mpp 变体)按间接 dispatch 只流式读取**窗内唯一专家**的权重。

要点:**权重流量 ∝ 唯一专家数,不 ∝ token 数**。这是 RIVET 经济性在我们硬件上讨论的出发点——也是它的天花板所在。

### 2.2 draft/verify 边界(`ink_metal_main.cpp` L167-345)

- 草稿:DSpark 3 层 on-GPU(M_eff 低秩 unembed,51 MiB 读一次),Block-8 线性链或 W=4 beam tree(单 CB、零 host sync),权重共 0.23GB,每周期成本毫秒级。
- 验证:`forward_batch` 一次跑 anchor+草稿行(tree 最多 32 节点 / 线性 1+7),greedy argmax 逐位验收 + bonus token,verify ring O(1) 回滚。**验收不依赖草稿来源**——copy_prop/ngram host 草稿刚上线,共享同一线性 verify,逐位一致性继承。
- 草稿来源完全自由,这确实是 RIVET 能插入的结构前提。

### 2.3 字节经济学(决定性约束)

- M1 Max 145GB/s,decode M=1 每 token 流 2.1-2.8GB ⇒ 31-33 tok/s 已是 DRAM 地板的 75-80%。**一次完整 trunk forward ≈ 30ms/token,其中专家流 ~1.07GB/token 是最大单流**。
- 200 tok/s 目标反推:需要专家流量降 2.5-3×。
- verify 边际成本 ~15ms/行 ≈ 5.7ms 不可约权重字节 + 散射/串行化空隙。megakernel-zoo 在 M5 Max 的独立测量同构。
- **已测量否决项(q33, wave32c, n=800):跨 pass 专家重叠 p01=0.65/8、p02=0.53/8、p12=0.61/8,随机基线 0.5/8。跨 pass 专家复用增益弱,接近随机上半区——pass-2 真的重新路由到不同专家。**

---

## 3. 三种适配方案对比

### 方案 A:裁剪 trunk 作为新 draft 级(RIVET 原教旨移植)

**结构改动点**:在 runner 里加第三种执行模式"稀疏 trunk forward":FFN 跳过表 + per-expert 预算 mask 注入 `ink_moe_plan`(把预算外专家的 `has` 清零即可,去重机制天然兼容);逐 token 串行跑 Γ 步;验证沿用现有 verify。需要新增:范数比遥测 kernel(u/f 的 L2 范数在 verify 窗内逐层采集)、滞回控制器(host 端,逐 slot)。

**预期收益测算(致命)**:
- 裁剪后草稿每 token 仍要串行重读:attn trunk ~110MB(不可裁)+ 保留专家流。即使专家裁掉 50-70%,单 token 草稿成本 ~0.4-0.7GB ⇒ M1 Max 上 **~4-8ms/token,且 Γ 个 token 串行 = 每周期 20-55ms**。
- 对照:DSpark 每周期成本毫秒级;verify 一整窗(8 行)~76-87ms 且是必须花的钱。
- 收益侧:α 从 DSpark 修复后的 ~0.7-0.8 提升到 trunk 级 ~0.85-0.9,期望接受长度多 ~0.4-0.7 token/周期,按无投机 31 tok/s 折合约 +10-20ms 等效——**勉强打平草稿成本本身,净收益 ≈ 0 或为负**。论文 GPU 上 1.55× 的前提是显存带宽约 2TB/s 级且没有现成的高质量小草稿模型;我们是 145GB/s + 已有 DSpark 基础设施,不等式方向相反。
- 唯一翻盘情形:**CB server 多 slot 连续批处理**——trunk 权重跨 slot 摊销后,草稿边际成本只剩专家散射(~22MB×保留比例/token),此时 RIVET 经济性恢复。这正是论文 batch 缩放结论在我们架构上的映射,但那是 multi-slot 产品形态的事,不是当下 M1 Max 单/少 slot 的主战场。

**风险**:串行草稿引入第二条完整流水线维护负担;控制器状态逐 slot,与 tree verify 的节点结构交互复杂(tree 分支位置没有自回归历史,熵/质量统计的位置语义需要重新定义)。

### 方案 B:verify 窗内 pass-1 裁剪、pass-2 全量

**结构判定:此方案与 lossless 不可调和,作为无损方案死刑。**

verify 的每一次 pass 都是目标模型计算的一部分。pass-1 裁掉的专家/层会改变 pass-1 的 hidden state,污染 pass-2 的 messages/controllers 输入,最终 logits 改变 ⇒ verify 不再是目标模型,验收等式失效。这不是"近似验证"的程度问题,而是验收对象本身换了模型。

唯一数学上成立的变体是"先用裁剪 pass-1 快速预判,接受行再补算"——但拒绝位置事先未知,接受行必须全量重算,等于没省;而且 Inkling 的跨 pass 耦合全部学在 168 个控制矩阵里(FP-Solve 结论),pass 间不是独立可分的。

**顺带**:pass 缩减类 trick 在固定 3-pass checkpoint 上全部是 OOD(LoopCD 章节教训),这个约束同样适用于任何"裁剪某个 pass"的想法。

### 方案 C:pass-1 算 router,pass-2 复用裁剪决策(跨 pass 统计复用)

**结构判定:已被我们自己的测量否决(q33)。**

- 前提要求 pass 间专家集高度重叠,实测 p01 仅 0.65/8(随机 0.5),p02 0.53/8。**自然重叠低到复用几乎无流量收益,而强行复用(冻结 pass-1 的 top-8 给 pass-2)会把约 35% 的专家强行换错,草稿质量崩溃**。
- 若要制造重叠,需要 DuoMI(2611.33952)式互信息正则训练——那就是训练项目,不再是 RIVET 的 training-free 范畴,且排期在 DFlash2 复训之后。
- RIVET 的熵修正预算如果叠加在冻结集合上,只会进一步缩小一个本来就错的集合。

### 对比表

| | 结构兼容性 | M1 Max 净收益 | lossless | 训练需求 | 主要风险 |
|---|---|---|---|---|---|
| A 裁剪 trunk 草稿(串行) | 中(需第三执行模式) | **约 0 或负**(字节数学) | 是 | 无 | 双流水线维护;与 tree 交互 |
| A' 裁剪 trunk 草稿(CB 多 slot) | 中 | 可能为正(权重摊销后) | 是 | 无 | 依赖 CB server 形态落地 |
| B verify 内 pass 裁剪 | — | — | **否(死刑)** | — | 验收等式失效 |
| C 跨 pass 复用 | 高(改动小) | **负**(q33 已测) | 草稿侧成立 | 提质需 DuoMI 训练 | 复用集 ≈ 随机集 |

---

## 4. 推荐

**推荐:不做 RIVET 的直接移植(A/B/C 均不作为主线),采纳"方案 A 的拆解重组"——裁剪主体不落地,保留其两个 training-free 控制件,并把决定性勘探测量排进现有基础设施。**

理由(决定性):

1. **RIVET 的核心经济假设在我们硬件上反转**。论文里裁剪省的是高带宽 GPU 上的 expert compute+流量;在我们这里,任何串行 trunk 草稿每 token 都要重读 attn trunk + 保留专家,而字节就是时间。我们已有 DSpark/copy-prop 这条边际成本近零的草稿线,trunk 系草稿的成本劣势是结构性的,不是调参能救的。
2. **RIVET 的接受率优势来自"trunk 自己当草稿"的分布对齐,而非裁剪本身**(论文 α:RIVET 85-90% ≈ Fixed-Top4 83-87%)。我们获得同样对齐红利的正确路径是 megakernel-zoo 已验证的 **merged-verify/chained-draft 架构**(下一周期草稿在同一 graph 内、复用 verify 的 hidden/taps)加 DFlash2 on-policy 复训——DSpark 的 tap 正是 trunk 第 5/23/41/48 visit 的真实 hidden,对齐程度等效于"trunk 浅层自起草",成本为零。裁剪在这条路径里没有作用对象:merged 之后草稿搭的是 verify 的便车,而 verify 不能裁。
3. **B 违反验收前提,C 被 q33 测量否决**,二者不需要再花实验预算。

**值得直接拿走的两个 RIVET 零件(均 training-free、无损、改动小):**

- **零件 1:逐位置接受率驱动的自适应草稿长度控制器**。效用 `U(g)=Â(g)/(1+g·η)` + 双因果护栏(拒绝后封顶 accepted+1、相邻轮变化 ≤Δ_max)。我们已有 Bayes-optimal 动态 tree sizing(`dspark_draft_beam_tree` 里 `(1+Σp_k)/(T_draft+T_verify(M))`),形式同构——RIVET 版本的增量是**用验证历史的指数衰减位置统计替代草稿概率先验**,对 SQ-10 错位场景更鲁棒,且护栏规则是现成的。改动点:`ink_metal_main.cpp` spec 循环 + serve 层逐 slot 状态,约 100 行。
- **零件 2:router 熵作为零成本 tree 形状信号**。verify 的 router 反正要算;高熵位置是拒绝高发位的候选信号,可用于 tree 预算分配(不确定处收缩、确定处扩展)。这是目标模型自身的不确定度,DSpark 概率给不了。改动点:verify 窗内聚合 `b_r_logits` 的熵到 host(tree verify 已有 host 决策点),实验性 env 门控。

**零件 3(诊断,非功能):RIVET 的层贡献度测量原样移植为遥测**。`e_l = ||f_l||/(||u_l||+||f_l||)` 在 verify 窗内逐 visit 采集——48 次 visit 里哪些 MoE 子层对残差流贡献最小,是 LoopBridge/pass 缩减类适配的免费输入,也为未来 CB 多 slot 时代重估方案 A' 留下决策数据。

### 验证实验设计

**mock 可测(不需要真机权重)**:
- 控制器逻辑:`ink_prefix_mock.cpp`/test_shared_prefix.py 风格的 mock 引擎,注入脚本化接受序列,验证 U(g) 选择、双护栏、逐 slot 状态独立性。预期:合成高接受流量下长度爬升、拒绝后立即收缩、无超调振荡。
- 熵信号管线:mock router logits 注入,验证熵计算、窗内聚合、到 tree sizing 的传递路径类型正确。
- 层贡献遥测的数值正确性:对随机注入的 u/f 向量验证范数比公式与归一化边界(空前缀、单 token、全接受)。

**必须真机**:
- **先决测量 1(决定 RIVET 思想在我们模型上有没有理论上限)**:用现有 `INK_TOPK_DUMP` 采集真实流量,统计 top-8 内归一化权重的累积质量曲线——回答"Inkling 的 top-8 里前 k 个专家平均携带多少质量"。若 τ=0.9 需要 k≥7,则 expert 裁剪在原理上就没有字节可省,方案 A/A' 永久关闭;若 k≈4-5 即可,则 CB 多 slot 时代方案 A' 值得重估。**这是整个适配判决里唯一还没测的关键未知量。**
- **先决测量 2(顺带)**:验证窗内 router 熵与该行是否被拒绝的列联表——若熵对拒绝无预测力,零件 2 直接放弃,不进入 tree sizing。
- 零件 1 的 A/B:q 系 bench 协议(ABBA、同 session 状态),指标 = tok/s + tokens/cycle + 接受长度分布,门 = 逐字节一致 + gsm8k lenient 不降。
- 零件 3 的遥测采集:verifyheavy n40 流量,48 visit × 贡献度矩阵一张表,归档进 SKILL.md。

## 5. 与 LoopFill/LoopAhead 的叠加关系

三者都是"自投机草稿构造"家族,但作用于不同资源:

| | 草稿来源 | 边际字节成本 | 与我们现状的关系 |
|---|---|---|---|
| RIVET | 裁剪 trunk 串行 forward | 高(M1 Max 上致命)/ 低(CB 多 slot) | 零件化吸收(控制器+熵+遥测) |
| LoopFill | 后缀 n-gram 树 + 浅 pass 预测合并进一棵树 | 近零(搭 verify 便车) | **suffix 部分已落地**(copy-prop/INK_COPY_PROP + ngram-mod host 草稿);浅 pass 部分待测 |
| LoopAhead | 浅 loop 处 LAD 草稿头 + 深 loop 门控 | 低 | DSpark tap@visit{5,23,41} 本质同构,LAD ≈ 我们 retrain 后的 DSpark |

叠加顺序判断:

1. **merged-verify 是共同地基**。megakernel-zoo 的测量(两份独立引擎一致)表明 copy 提议合并进 verify 是最大单项投机收益;RIVET 零件 1/2、LoopFill 浅 pass 预测、DSpark retrain 全部预设这个形态。它排第一。
2. **LoopFill 浅 pass 预测与 RIVET 是替代关系不是叠加关系**——两者都想用 trunk 中间计算当草稿,LoopFill 零边际成本,RIVET 串行付费。固定 3-pass checkpoint 上浅 pass logits 质量未定(LoopCD 章节教训:pass 缩减 OOD,但浅 pass **当草稿**不损正确性,只影响 α),需要一次接受率探针:verify 窗内 dump pass-1 末 visit 的 logits,统计其 top-1 与最终验证 token 的一致率。若一致率显著高于 DSpark 修复后水平,它是一个免费的新草稿源;这项工作与零件 2 共用同一次 verify 窗采集。
3. **RIVET 零件与 LoopFill/DSpark 完全正交**:控制器管"提多长/什么形状",熵管"哪里不确定",与提议来自谁无关。n-gram 命中时 DSpark 周期整体跳过(megakernel-zoo 模式)后,控制器只需把 copy 命中事件计入收益率统计。
4. **若未来 FP-Solve/LoopBridge 解锁可变 pass 推理**,pass-1 变成可独立退出的合法计算,届时"pass-1 全量 trunk 当草稿"同时满足零对齐差距和低成本——那是方案 A 真正复活的前提条件,且依然不需要 RIVET 的裁剪(因为 pass-1 本身已经便宜)。RIVET 裁剪在我们的终局里大概率始终没有位置,其价值已经在零件层被吸干。

---

## 附:关键数字速查

- RIVET 论文:最高 1.55×;消融 expert 裁剪 +0.354 / verifier 反馈 +0.017 / 自适应长度 +0.030;B=16 保持率 80.76%;α 85-90%。
- 我们引擎:专家流 ~1.07GB/token(48 visit 总计,最大单流);每 visit 唯一专家约 8 时 ~22MB;verify 边际 ~15ms/行;跨 pass 专家重叠 0.53-0.65/8(随机 0.5);DSpark 修复前 acc/pos [0.42, 0.33, 0.24]。
- 字节等式:M1 Max 串行 trunk 草稿每 token ≥4-8ms(裁剪后),DSpark 每周期约 1ms 级——方案 A 的成本差是数量级的。
