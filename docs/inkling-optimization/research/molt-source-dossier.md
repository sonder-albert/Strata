# MoLT 一手资料差分校准 dossier(对两篇已有精读的核查)

日期:2026-12-03。任务性质:差分校准——核查 `molt-analysis-2026-12-03.md`(下称 **A 文**)与 `molt-adaptation-analysis.md`(下称 **B 文**)的 claim 是否与一手来源一致,不重复精读。只读研究,未跑 GPU、未动队列、未改 git。

> **Erratum(2026-12-03 23:40,优先级高于本文旧段落)**:Darwin 的本地 autograd
> 校准(`research/molt-strata-adaptation.md`)进一步证明:虽然 `--p1-weight` 的
> **实现形式**确与论文 Table 3 的浅层监督插值一致,但它在 ctrlgate 当前冻结
> backbone、只训 pass-conditioned message-gate bias 的表面上**没有可训练梯度路径**。
> pass-1 无 messages,bank 第一次生效在 pass-2,因此 `ce1` 对 `bank.bias.grad`
> 恒为 0。凡本文把 `--p1-weight` 扫描称作 MVE-0/最小可行侦察的段落,都应按此修正:
> **当前不可执行;复活前必须先做梯度见证或新增 pass-1 上游可训练面。**
> 这不影响 MoLT 论文事实核验,只影响 ctrlgate payload 的可执行性结论。

**校准用一手来源(本次重新抓取)**:
- arXiv 2611.34923v1 PDF(35 页,逐页核对 §3-§5、附录 A/B 全部关键页);
- github.com/hustvl/MoLT 全新浅克隆(main 分支,`language_tasks/BlaGPT/bla_gpt/u_molt.py` 487 行 + `libs/mola_triton` + `configs/umolt_s.json`,README TODO 核对);
- 本地 Inkling 事实:`hf-orig/config.json` + transformers 5.24.1 `modeling_inkling2_loop.py`(L1380-1470 loop forward 主干)+ `train_ctrlgate_cloud.py`。

---

## 总体判决

**两篇文档的主体结论 verified,无方向性错误**:3-pass、无 RoPE、loop forcing 表述、p1-weight 落点、"U-MoLT/MoL 解码不可移植(架构前提)"、token 效率≠compute 效率——六条点名结论全部与一手来源一致(逐条证据见 §1)。发现的错误集中在:A 文的 Inkling 结构事实与成本算术(部分致命级笔误)、B 文的一处推理经济学判决(低估 MoL 的 DRAM 收益)、B 文一处内部不一致的 visit 计数,以及两文共同遗漏的三个一手细节。全部更正见 §2,不推翻任何"做/不做"的最终行动结论,但 §2.2 改变了 MoL 类接口"假如训成"的收益量级评估。

## 1. 点名结论逐条核验(verified)

| 结论 | 核验结果 | 一手证据 |
|---|---|---|
| **3-pass** | verified。A 文错、B 文对 | `hf-orig/config.json` text_config:`num_hidden_layers=24`,`loop_config={core_start:6, core_end:18, num_passes:3, gate_rank:64, is_varloop:false}`。结构 = 6 prelude + 12 核心层 × 3 pass + 6 coda = 48 visit。A 文"24 层应用 2 次"为错误,且 A 文通篇 pass-1/pass-2 二分法与 3-pass 不符 |
| **无 RoPE** | verified,B 文正确 | text_config 键集无 rope/rotary 字段;`rope_theta=1e6` 只出现在 **mtp_config**(DSpark 草稿头)。trunk 用 relbias(d_rel=16)+ sink + log_scaling + qk_l2_clip。B 文"几何兼容、语义不兼容"的推论成立 |
| **loop forcing 表述** | verified,两文一致且准确 | 论文 §3.4 Eq.8 + 附录 B.2:每 loop 正权重 next-token CE、并行训练(类比 teacher forcing,T 顺序步 → N 并行 pass)、open/detach 梯度均可;三个稳定器(shared-readout、embedding restart 锚定、归一化有界性)与 B 文 §1.4 逐字吻合 |
| **p1-weight** | verified,B 文准确 | `train_ctrlgate_cloud.py` L207 `--p1-weight default=0.25`、L284/298/368-374 确认 loss 插值实现,确为论文 Table 3 的移植。B 文 MVE-0 设计(三点扫描 + 3-pass 语义边界警告)与一手证据无冲突 |
| **U-MoLT/MoL 不可移植** | verified,两文一致 | 论文 p.7:"these rules remove same-position cross-loop dependence"是单遍历解码的数学前提;附录 B.1 严格三角化依赖 embedding restart + j<t 严格前缀。modeling L1397-1424:Inkling pass r 的每层输入经 message gate 依赖 pass r−1 **同位置**输出(q/k/v/mlp 四路门控,L1115-1119)——对角依赖存在,MoL 前提结构性不满足。此为架构前提非工程量,两文判决正确 |
| **token 效率 ≠ compute 效率** | verified,B 文正确且是论文自承认的口子 | 附录 A(p.27):2-loop 训练 2.01× 理论 FLOPs、1.99× wall-clock、1.34× 峰值显存;U-MoLT 在 198.9B token 处即耗尽 baseline 400B 的全部 FLOP 预算,"an exact equal-compute comparison requires a dedicated run decayed to completion at that budget"——该实验未做。1.7× 是数据效率口径 |

## 2. 发现的错误(按严重度排序)

### 2.1 [A 文·事实错误,中等] Inkling 结构多处失真

- "24 层应用 2 次,48 visit"——错误,12 核心层 × **3** pass(§1 第一行)。A 文全篇的 pass-1/pass-2 叙事、以及"pass-1 末态 hidden + LoopMessage"的残差反馈描述,把 3-pass 压成了 2-pass 模型。
- "Inkling 的 20 SWA + 4 global(DSA 候选层 {4,8,…,92,93})"——`{4,8,…,92,93}` 是 Kimi-K3.1-Pro 的 dsa_config 层表(见 loop-model-inference-optimization 档案),与 Inkling 无关;且 Inkling **没有任何 indexer/DSA**,不存在"DSA 候选层"。SWA/global 层数本身(20+4)与 config 的 local_layer_ids(20 个)一致,但这半句张冠李戴应删除。
- "pass-2 第 ℓ 层的输入残差流直接来自 pass-1 第 ℓ 层在同位置 t 的输出(loop residual 家族)"——错误,且是方向性错误。modeling L1398-1402 注释明写"**Remaining passes restart from the pre loop states**":pass r≥2 的残差流从 pre-loop hidden **重启**,不是直通。Inkling 是 **restart 家族**(B 文此点正确)。这影响的不只是表述:A 文 §1 说"两者方向相反"依然成立(同位置 message 仍在),但把 Inkling 归入 loop-residual 家族会导致对"改造成 loop-KV 接口的手术量"的系统性高估——重启行为已经天然存在,缺的只是把同位置 message 换成前缀 memory。
- 成本算术:8×10^20 FLOPs ÷ 3×10^13 FLOP/s ≈ 2.7×10^7 s ≈ **308 天连续 ≈ 44 周**,不是"7400 小时/35+ 周";若按 Kaggle 每周 30h 配额更是 200+ 周。"35+ 周"约一倍低估(不可行结论不变,反而更强)。
- A 文"训练一步成本 ≈ 3× 前向"与其公式里 ×6 的系数自相矛盾(×6 是标准前向+后向口径,公式数值没错,是文字注解错)。

### 2.2 [B 文·推理经济学错误,重要] "MoL 对 M1 Max decode 几乎不加速"的论证前提错误

B 文 §5.2 声称:"权重本来就只读一遍/步,pass 重复利用的是同一份权重……MoL 省的是计算/延迟,不是 DRAM。M1 Max 是 DRAM-bound 不是 compute-bound,decode tok/s 预期收益接近 0"。**这个前提与项目自己的流量模型直接矛盾**:SKILL.md 实测 per-token 权重流 ~2.1-2.8GB/token 正是按 **48 次 visit 每次重新从 DRAM 流权重**计量的(experts ~1.07GB + unembed 358MB + attn trunk ~110MB 都是 per-visit-per-token 累加;M1 Max 无法在片上缓存 9.75GB 权重)。DRAM-bound 的含义恰恰是**每多一次 visit 就多一份字节**。因此:

- 假想的 MoL 单遍历 Inkling 等价物(24 层各一次/步 vs 48 visit/步)会把 trunk+专家权重流**近乎减半**(24/48),decode DRAM 收益是**大**的,不是"接近 0"。论文 Table 7 里 decode 时延随遍历数近线性缩放(MoLT-KV 24→12 遍历,decode 时间几乎减半)在 H20 上已印证遍历数与 decode 成本的线性关系——DRAM-bound 机器上这个线性只会更强(项目实测 verify marginal ~15ms/row ≈ 5.7ms 不可约权重字节 + 序列化空隙)。
- 此错判**不改变**"MoL 在固定 ckpt 上不可用"的结论(架构前提缺失依然成立),但改变训练侧激励排序:若 last-KV/pass-decoupling 类训练(FP-Solve/ctrlgate 路线)真能让 decode 少跑 pass,M1 Max 上的收益是**近线性的大头收益**,而非 B 文所说的次要收益。这实际上**加强**了 B 文自己 MVE-1 的立项理由,应将 §5.2 的"收益域错位"纠正为"收益方向正确、量级大,瓶颈在训练可达性"。
- 附带:B 文同节"KV 3 份→1 份"的价值判断(并发容量为主、单流 tok/s 影响小)方向正确,与论文 Eq.11 一致。

### 2.3 [B 文·内部不一致,小] visit 计数自相矛盾

B 文 §0 用"40 SWA + 8 global visit",§附录引 arch-adaptation-design 用"44 SWA + 16 global"。按 config 精确重算:SWA visit = prelude 5 + coda 5 + 核心 10×3 = **40**;global visit = prelude 1 + coda 1 + 核心 2×3 = **8**;合计 48。"44+16"与 config 不符(疑为旧档案沿用的错误口径,arch-adaptation-design.md 本身可能需要另行更正,超出本 dossier 范围但在此记录)。

### 2.4 [B 文·事实过宽,小] "MoLT 全部实验是纯 full attention"

from-scratch 主线(S-size/700M/1.5B/3B-MoE)确实是纯注意力;但 Qwen3.5-0.8B 适配实验(§4.5)恰恰是 **hybrid**:24 层 = 18 GDN + 6 全注意力,劈成 12+12 后各含 9 GDN + 3 全注意力,memory 反馈只挂在 3 个全注意力层上,GDN 状态循环间重置。**这是对 B 文有利而非不利的更正**:论文自己就在 hybrid 骨干上做了"稀疏 memory 面 + 序列混合器保留"的适配(CT1 保留 decoder 自身 GDN 状态全胜 CT2 的纯 cross-only,+0.003 mean CE),比 B 文引用的证据更贴近 Inkling 的 SWA+shortconv 形态;"GDN 层 states reset between loops"同时证明循环间重置序列混合器状态是论文采用过的设计,不是障碍。

### 2.5 [两文共同遗漏,值得补录的三个一手细节]

1. **训练期 2× 成本的精确来源**:loop forcing 要求 decoder 在**每个 loop** 都跑(逐 loop 监督),与推理期 decoder omission 相反——所以训练 FLOPs 是满 2× 而非推理的 1.5×(附录 B.3 Table 12 注释 "Loop-forcing training runs the decoder at all N loops")。反过来对 Inkling 是好消息:loop trunk 的 3 个 pass **反正都要跑**,p1 式浅层监督的增量成本只有一次 final_norm+lm_head 前向,趋近于零——MoLT 的 2× 训练税不适用于"给已有 pass 加监督"的场景,B 文 MVE-0 的成本因而比字面更便宜。
2. **MoL-Hybrid-1 的两个 catch**(论文 p.30):prompt 表征停留在 loop-1 深度、且第一个 continuation token 的预测是 loop-1 质量;实测中 hybrid-1 PPL 差于 hybrid-2(ΔPPL +0.039 vs +0.005,MoLT-KV)。两文引用了时延表但未点出这个质量-深度权衡。
3. **长链递归未验证**:附录 B.2 自承认 N=2 是最难的 exposure-bias 情形,而 §4.4 全部验证只有 8 窗口 × 895 continuation token、S-size、单 seed。MoL 解码在数百 token 后的递归稳定性是论文最弱的一环;B 文 §6.1 提了 exposure bias 但未给出这个实证规模边界。对 Inkling 3-pass 的外推应再降一档置信。

## 3. 经核对无需更正的关键表述(verified / no material correction)

- A 文判决摘要 1-4 条的方向(跨循环 KV 非已有之物、prefill skip 同构不同前提、无 training-free 零件、Table 3 零和杠杆可借鉴)——verified;§2.1 的结构事实错误需要替换其论证细节,但结论不变。
- A 文 §5 零件清单的"关闭"四项(MoL 单遍历、decoder omission、embedding restart 接口、memory KV 复用)——verified,与一手来源一致;P1-P4 可移植零件清单全部成立。
- B 文 §1.2-1.4 的 MoLA 机制描述(joint softmax 无门控、QK RMSNorm、depth KV 是 writer 层输入投影、loop forcing 三稳定器)——与论文 Eq.3-5 及 u_molt.py L169-251 逐行一致,verified。
- B 文 §2.2 的 decoder omission 成本账(N·L_E prefill、1.5L decode、1.5× KV、二次注意力消失)——与附录 B.3 Table 12 + Eq.11 逐项一致,verified。
- B 文 §3 对 1.7×/1.4× 的可信度评估(split 不同、N=1 per cell、MMLU 噪声、CT 是唯一适配证据)——与附录 A 自注一致,verified。
- B 文 §6 风险清单的 pass 数不匹配、MoE 空白、relbias hidden-conditioned、sink×joint-softmax 交互、推理数字硬件外推风险——均成立,且 §2.4/§2.5 的更正只加强不削弱。
- B 文"hustvl/MoLT 仓库未发布 MoL-Hybrid 解码实现与大规模配方"——本次重新克隆确认 README TODO 仍未勾掉这两项,verified(2026-12-03)。第三方无法复现大规模实验,证据强度天花板仍在。

## 4. 更正后的净结论(给上层决策的一页)

1. 两篇文档的**行动结论全部保留**:架构移植关闭、loop forcing 损失加权立即可用、re-proj/U 形先验进适配设计、MVE-0(p1-weight 扫描)是最小可行侦察。
2. A 文需要修三类事实(pass 数、restart vs residual 家族、Kimi DSA 层表张冠李戴)和成本算术;这些错误不影响其关闭判决,但影响后续引用准确性——**建议后续引用以 B 文 + 本 dossier 为准,A 文标注"结构事实已更正"**。
3. B 文 §5.2 的"收益域错位"定性应反转:loop 类遍历削减在 M1 Max 上是 DRAM 大头收益(近线性),真正的瓶颈始终是训练可达性——这使 last-KV/pass-decoupling 训练的期望价值**上调**,而非下调。
4. 新增可利用的一手证据:Qwen CT 实验本身就是"hybrid 骨干 + 稀疏 memory 面 + 序列混合器循环间重置 + decoder 保留自身混合器"的成功先例(11 域全胜),比两文已引用的任何证据都更贴近 Inkling 的 SWA/shortconv 形态;MVE-1 设计应直接引用论文 §4.5 而非仅引用纯注意力主线。
5. 论文证据天花板未变:全部 MoL 质量验证为 S-size/2-loop/895 token 窗口;仓库未发布 MoL-Hybrid 实现与大规模配方;equal-compute run 未做。任何超出这三条边界的"MoLT 已证明 X"表述不应进入决策链。

## 附:本次未验证/无法验证的点

- wave27"跨 pass 同位置 K cosine 0.008-0.019"、浅 pass 一致率 1.9-2.4%、q33 专家重叠等本地实测数字:本任务边界(禁 GPU)下未重新测量,仅核对了两文引用的一致性,未独立复现。
- ctrlgate payload 的 p1-tap(layer 17 首次 firing hook)与论文"shared readout"是否严格同构:论文的 shared readout 是同一 decoder 逐 loop 跑,Inkling 是共享 unembed 的浅层 tap——两者不完全等价,这是设计近似而非事实错误,MVE-0 的结果会回答它是否够用。
- 论文 Table 6/7 的 H20 时延与 Table 2 的 CE 数字:无第三方复现可能(仓库缺实现),只能采信作者报告。
- Inkling Metal 引擎 runner.h 的 visit 分配计数(40/8)未逐行重核(config 计数已是权威);若引擎与 config 不符那是引擎侧问题而非本 dossier 事实。
- B 文快照的 repo commit(0e84679d)与本次克隆 main 的版本关系:浅克隆无历史,但 README 与代码逐段比对无差异,未发现版本漂移迹象。
