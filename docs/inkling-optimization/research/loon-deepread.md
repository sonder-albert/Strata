# LOON 精读报告 — arXiv 2612.05572

日期：2026-12-07 · 精读员:Codex · 证据基础:arxiv.org/abs 页元数据核验 + arxiv.org/html/2612.05572v1 全文逐节精读(正文 §1-7 + 附录 A/B 全部读完);LoopD 对比基于其 arXiv 摘要页(2612.03418),Floodgates 对比基于本目录 floodgates-analysis.md(含 repo 源码核对)。所有数字来自原文一手,未独立复现。
**编号核验通过**:`2612.05572` = "LOON: Efficient Self-Speculative Decoding for Looped Language Models on Mobile NPUs",Zhe Dong、Guanyu Cai、Jiliang Wang(清华大学),v1 提交于 2026-12-03,cs.AR。与任务给的编号/标题完全一致。注:本文 v1 即当前唯一版本。

---

## 0. 一句话定位

LOON 是**纯执行层、training-free 的推理系统**:它**不做调度创新、不做 drafter 训练**,而是给上游已定的跨 round 自投机调度(WaveFront/LoopSpec/CopyLoop)在 Hexagon NPU 上做三件执行优化——**投影按 step 打包(StepPack)、注意力按 round 分组 + KV 原生 layout 写入(RoundKV)、词表投影空闲行搭车做中间 round 提前校验(TileCheck)**。对 Inkling 的意义主要不是"投机算法",而是"同一套调度在硬件上能压榨出多少"的量化证据,以及两个可移植的执行技巧。

---

## 1. 方法精确还原

### 1.1 调度拓扑(§2.2,Fig.2)——LOON 不是调度,是调度的执行后端

跨 round 自投机流水线的拓扑(LOON 引用的上游方法,非其贡献):

- **WaveFront/LoopSpec**(Ha & Kim 2026,arXiv 2609.23033;Cho et al. 2026,arXiv 2609.17184):draft depth d=1。位置 i 跑完 round-1 后立即用其中间 readout 提出 x_{i+1};下一次共享栈调用**同时**推进 i 的 round-2 和 i+1 的 round-1——对角线流水线。位置 i 到达 round-4 时其 readout 验证 x_{i+1}:命中则保留投机延续,mismatch 则替换并作废其已算状态和依赖后缀。Fig.2(b) 例:20 步串行 → 11 步。
- **CopyLoop**(Du & Chung 2026,arXiv 2610.38822):draft 主体不是模型预测,而是**从上下文复制匹配后缀**(prompt-lookup 谱系),浅层 round 做筛选,存活前缀整块推进。Fig.2(c):lap 在第 8 步提交。
- **LOON**(Fig.2(d)):调度与 CopyLoop 相同,但 TileCheck 在第 2 步就用 round-2 中间态提前纠正了错误 copy,lap 在第 6 步提交。**LOON 对调度的唯一改动是 TileCheck 提前纠错时机,执行结构(谁能同 batch)完全继承上游**。

**draft 来源判明**:LOON 体系里 draft token 有两个来源——(1) CopyLoop 的**上下文复制**(根本不需要模型预测);(2) 浅层 round readout 用于**筛选(screening)和 TileCheck 校验**,不用于生成 draft 主体。没有专用 draft 头、没有训练任何参数。**verify 结构**:round-R readout 顺序提交,第一个 mismatch 处替换并重启后缀(Algorithm 1 第 18-21 行),逐 token 语义与串行 greedy 等价级——注意§5.5 的精度证据是统计意义无损(9 个 95% CI 全含 0),不是 bitwise 声明;§5.10 报告 greedy 四输入长度下输出完全一致,但§5.5 也承认 NPU batch shape 在近平分时可翻转 argmax。

### 1.2 StepPack(§3.2):投影按 step 打包 + 两级流水

- 同一物理层的 Q/K/V/O/FFN 投影权重跨 round 共享,行 concat 与投影可交换(Eq.4):`concat_r(H_r W) = (concat_r H_r) W`。
- 权重准备次数:分离 round 组要 `N_split = Σ_r ⌈n_{s,r}/u⌉`,packed 只要 `N_pack = ⌈B_s/u⌉`(Eq.5,u 为 kernel 每 activation tile 的行容量)。受控 17 步 replay:分离 47 次完整 FFN 权重传输 → packed 17 次。
- 两级流水:DMA 搬 Q4_0 量化权重 → HVX 解包成 FP16 tile → HMX 乘。小块时 HMX 算完当前块、下一块还没备好。StepPack 对**符合条件的 Q4_0 小投影**启用 Hexagon 异步 HMX 路径:activation tile 常驻 VTCM,下一块权重在乘法进行中搬运+解包。理想两级流水 `T_pipe = P+C+(J-1)max(P,C)` vs 串行 `J(P+C)`(Eq.6);**单输出块无流水可叠**(明确承认的上限)。启用条件:raw/prepared/activation/output/scratch 五类 buffer 都装得进会话 VTCM 且投影跨多个输出块。
- 实测(§5.4,Fig.7):FFN gate/up 投影每次调用 355.0→246.9µs;全部投影累计 652.5→471.2ms。

### 1.3 RoundKV(§3.3):按 round 分组注意力 + KV 原生 layout

- 每物理层每 round **独立 KV bank**(round 间 hidden 不同 → KV 不可共享,§2.1:cache 条目逻辑标识 `(ℓ,r,i)`,payload `2·L·R·S·H_KV·d_h·b` 字节,Eq.2)。
- 逻辑地址 `ρ = (r-1)S + i`(Eq.7),**写入时就按 attention kernel 原生 tile layout(32 position × 32 head-dim,K/V 各自元素序)落盘**,后续 DMA 读回 VTCM 已是矩阵操作要的顺序,零 repack。每层 K/V 各一次 indexed update。
- 同 round 多 query 联合注意力(Eq.8):`A_r = softmax_row(Q_r K_r^T/√d_h + M_r) V_r`,行间 mask 区分各自合法因果前缀,共享加载的历史 tile。Fig.4 例:round-1 在 i+3 和 i+4 的两个 query 读同一 bank,只有后者能看到 i+4 的条目。
- rollback:**被丢弃位置的 KV 字节留在 cache 里不管**,mask 排除,重算时同地址覆写——allocation 和 layout 永不因 rollback 改变。
- 实测:KV 写多付 62.9ms,2304 次 attention 调用省 205.2ms(216→127µs/call),净省 142.3ms;KV-update+attention 合计 510.8→368.5ms(§5.4)。

### 1.4 TileCheck(§3.4):词表投影空闲行搭车提前校验

- 强制 readout 集合 `D_s = G_{s,1} ∪ G_{s,4}`(round-1 筛选 + round-4 提交),m_s 行。HMX 矩阵核 tile 高度 **w=32**,最后一 tile 空闲行 `u_s = w·⌈m_s/w⌉ − m_s`(Eq.9)。
- 校验对象:round-2 中间态中**已有 ≥2 个 live 依赖位置在飞**的行(`E_s = {b ∈ G_{s,2} : d_b ≥ 2}`)——校验它才值得(纠错能退役一串依赖)。按 token 位置从老到新选 `k_s = min(u_s, |E_s|)` 行,最老优先(最早的分歧最先纠)。
- **零成本的关键不变量:`⌈(m_s+k_s)/w⌉ = ⌈m_s/w⌉(Eq.10)——tile 数不变,校验行纯搭便车**。最后一 tile 满时 k_s=0,不做。行数小时后端可退到 HVX。
- mismatch → 用 round-2 预测替换该处、丢弃依赖后缀,比等 round-4 **提前 2 步**纠正(Fig.2(d))。
- 命中率的本质(§5.6,Table 4):round-2 与 round-4 最终一致的 pooled 命中率 **83.1%**(GSM8K 83.1/BBH 84.2/MBPP 80.9),每 token 省 steps 8.5%、token-rounds 9.2%(BBH 最好 15.0/13.4,MBPP 最差 3.6/4.3)。附录 A 的关键诚实披露:round-2 的纠正**不总是对的**——gsm-468 上 716 个 revision 中 591 个收到同父 round-4 预测、491 个一致(83.1%),round-4 确认 5 次修改、**恢复原 draft 1 次**;8 个单点消融全部复现全量输出。**提前纠错是有噪音的预言,净效果为正但不是无损**。

### 1.5 端到端数字(§5)

- 27 组合(3 手机 Xiaomi 14 / OnePlus 15 / Xiaomi 17 × 3 模型 Ouro-1.4B/2.6B、OrbitLM-1.8B × 3 基准 GSM8K/BBH-4/MBPP,Fig.6):**对每个配置的最快基线加速 1.31-3.94×**。代表值:Ouro-1.4B/OnePlus 15 上 llama.cpp-Hexagon 10.93 → LOON 29.83 tok/s(2.73×),请求延迟 11.59→4.82s。
- **累积 ablation**(Table 2,OnePlus 15/Ouro-1.4B/CopyLoop copy-limit 6):llama.cpp-Hexagon 10.93(1.00×)→ +joint attention 19.50(**1.78×**,即 LOON-Base)→ +RoundKV 22.41(2.05×)→ +StepPack 25.55(2.34×)→ +TileCheck 29.83(**2.73×**)。RoundKV+StepPack 合计 +31.0% over base,TileCheck 单独 +16.8%。**拆开看:最大单模块是 joint attention 本身(即跨 round 打包的执行红利),TileCheck(算法侧)只占全程收益的一小部分**。
- 精度(Table 3):Xiaomi 17 上 9 个模型×基准组合的全部差值在 −0.78~+1.56pp,**9 个 95% CI 全含 0**。
- greedy vs sampling(Table 5):两模块收益 1.25×/1.23× 几乎相同——执行收益与采样策略正交。
- recurrent depth 2/4/8(Fig.9 下):收益稳定 1.27-1.33×。
- 长上下文(Fig.10,§5.10):输入 446/992/2016/4064 token 时 greedy 加速 1.09/1.21/1.53/**1.98×**——上下文越长,KV repack 消除的收益越大。
- batch/round 构成(§5.11,Fig.11):8 行/2048 上下文,baseline 下跨 4 round vs 同 round——**投影时间几乎不变(~40.8ms)但 attention 34.9→133.0ms(×3.8)**;LOON 下 attention 13.6→35.9ms,invocation 加速 1.43→2.17×。**跨 round 的成本在 attention(各读各的历史)不在投影**——这是全论文对调度设计最重要的一条量化事实。
- 附录 B:实测 3789 步的 row×round 联合分布,**最常见形状是 10 行跨 4 round(444/3789 步)**;同宽度下跨 3 round 106 步、跨 2 round 24 步——现实负载天然高 round 分散。
- 能耗(§5.12,Fig.12):整机每请求能耗 Xiaomi 14 上 58.19→54.80J(−5.8%)、OnePlus 15 上 56.08→53.60J(−4.4%);持续 10 分钟不降速(14.72/27.21 tok/s sustained)。

---

## 2. 与 Floodgates / LoopD 的三方分野

| 维度 | LOON(2612.05572) | Floodgates(2611.33896) | LoopD(2612.03418) |
|---|---|---|---|
| 贡献层 | **执行后端**(training-free) | **drafter 训练配方**(LoRA rank-64 开 trunk draft 模式) | **drafter 训练 + 调度**(浅 loop diffusion drafter + LoRA) |
| draft 来源 | 上游调度给定:CopyLoop 上下文复制 + 浅 round 筛选 | mask-token slot 过一次 shared block,bidirectional,读 **deep(final-loop)KV** | **单个浅 loop 作 diffusion drafter 并行产块** |
| verify 结构 | 继承上游:round-R readout 顺序提交,线性链 | 线性链 verify(无树),标准 greedy/Leviathan sampling | **token-tree 调度**:draft 嵌在推进深 round 的同一 forward 里,浅 loop early-exit 预测作 fallback 分支 |
| 训练 | 无 | 22K 条 on-policy 序列,32K AdamW 步 | 轻量 LoRA 适配 |
| 模型 | Ouro-1.4B/2.6B、OrbitLM-1.8B,**全 dense** | Ouro + Recurrent-Llama/TinyLlama + Huginn,全 dense | Ouro-1.4B(摘要) |
| 硬件 | Hexagon NPU(手机) | A100 | 未在摘要声明 |
| 损失性 | 统计无损(非 bitwise;batch shape 近平分可翻转) | greedy byte-exact | 摘要声明 bitwise-identical |
| 加速 | 对同调度最快 backend 1.31-3.94× | 5.5×(对 AR) | 5.76×(对 AR),超 LoopSpec/LoopAhead,串行步最多缩 8.7× |

三者在数学上**不重叠地切了同一个问题的三层**:LoopD/Floodgates 改"draft 从哪来、多好"(算法/训练层),LOON 改"同样的调度在硬件上跑多快"(执行层),HeadStart(2612.06227)改"draft 与 verify 的串行等待"(overlap 层)。

---

## 3. 新颖性冲突评估(对 Inkling 内部设计)

我们内部设计:**Floodgates 式 shallow drafter 读 deep KV + merged verify**(单次 forward 混合 verify 行与 draft slot 行)。

### 3.1 已被 LOON 占先的

- **跨 round 行打包进同一投影、权重只流一遍**(StepPack,Eq.4/5):我们 merged-verify 的行 concat 与其同构,且"跨 round 共享权重流"这个 idea 已在文献中成型并量化。我们的 merged verify 行都在同一 pass 结构内、共享同一 KV 历史——**是 LOON 场景的简化特例,不是超集**。
- **同 round 多 query 联合 attention + 行间因果 mask**(RoundKV Eq.8)与我们的 row batching 机制同构。
- **rollback 零搬移**(字节留下、mask 排除、同地址覆写):简单但已被明确写出。
- **空闲行搭车**(TileCheck 的嵌入位置技巧,tile 数不变式 Eq.10):思想已被占位,但搭车内容可以完全不同(见 3.2)。

### 3.2 仍是空白的

- **MoE**:LOON 全部模型 dense,FFN 投影打包的权重流论证对 MoE 不直接成立——专家权重按 token 路由,跨 round 打包**不能保证同一专家被所有行命中**,权重共享红利在 MoE 上需要重新证明(这恰恰是我们 expert-dedup/reuse 线的空间;文献中最近的 BigMoMo(§6.2 引用)做的是手机 MoE offload 场景,方向不同)。
- **fixed-pass 模型**:LOON 依赖 Ouro 的 learned early-exit——**83.1% 的 R2-R4 一致率是早期退出训练的产物**。Inkling fixed-3-pass 的 fg-probe 判决(h1=0.115 CLOSED)已证明 pass-1 表示几乎不含最终 token 信息,**TileCheck 式中间 pass readout 校验在 Inkling 上不可直接移植**;但"用别的廉价信号搭空闲行"这个槽位设计无人做过。
- **draft 质量 × 执行层的组合**:三家各自只做一层。**LoopD 式树调度/Floodgates 式训练 drafter 跑在 LOON 式执行后端上**,这个组合本身(尤其在非 NPU 硬件上)是空白。LOON §5.7 自己声明 StepPack/RoundKV 对任何暴露了(position, round, visible-history) 的调度都适用——**他们没有做,但把接口留好了**。
- **merged-verify 内的 draft-verify 同 forward 合并**:LOON 的 packing 是"同 step 跨 round",我们的是"同 pass 内 verify 行 + draft slot 混合",谁也不含谁。

### 3.3 明确回答任务三问

1. **LOON 是否做了 tree 调度?——没有。** 调度完全是上游的线性链(CopyLoop/WaveFront)。树调度是 LoopD 的地盘。
2. **是否处理 MoE?——没有。** 三个模型全 dense。
3. **是否在 fixed-pass 模型上验证?——没有,且机制上依赖 early-exit 训练。** Ouro 支持 learned early-exit(§2.1 明说),Inkling fixed-3-pass 不满足 TileCheck 的前提。

---

## 4. NPU 约束塑造的设计形变(哪些对 Apple Silicon 不适用)

| Hexagon 约束 | LOON 的应对 | Apple Silicon UMA/Metal 上的对应性 |
|---|---|---|
| DDR→VTCM 显式两级内存,DMA/HVX/HMX 三单元分立 | StepPack 显式 double-buffer 流水(Eq.6) | **不适用**。Metal 上计算与内存访问由 GPU 流水线隐式重叠,无 VTCM/DMA 显式控制;row-packing 的收益保留,流水代码不需要写 |
| HMX tile 高度 w=32,权重准备按 tile 计费 | 打包到 ⌈B/u⌉ 块(Eq.5) | **方向适用、参数不同**。Metal GEMM 的 M 维也有 tile 粒度(threadgroup 8/16/32 行),verify/repair 行数对 tile 量子化的取整浪费值得实测(LOON 证明这类搭车在 NPU 上值 16.8%) |
| HMX 要求特定 tile layout,baseline 每次读 attention 都 repack | RoundKV 写入即原生 layout | **条件适用**。若我们 fp8 KV 写入路径与 attention kernel 消费 layout 之间有 transpose/repack,同一原则直接消除它;若无 repack 则无收益 |
| NPU 权重在 DDR、解码 weight-bound | 权重流一遍是最高优先级 | **完全同构**。M1 Max M=1 decode 同样 weight-bound,这条是 LOON 对我们最硬的可移植证据 |
| 小 batch 填不满矩阵核 | 跨 round 打包凑行数 | **部分适用**。我们 merged verify 已天然多行;真正的映射目标是**逐槽串行 repair(M=1)**——那是"Σ⌈n_r/u⌉"的退化形态(每槽一次完整权重流),packed multi-row repair 是 LOON 证据下最优先的移植项 |
| 手机功耗/热约束 | 能耗测量(−4.4~5.8%) | 桌面 M1 Max 非约束,若走 iPhone 部署则直接相关 |

---

## 5. 对 Inkling draft 对齐阶段的输入

**三家叠加后,推荐技术路线不变,但层级归属更清晰**:

1. **drafter 质量层**:Floodgates 配方(LoRA 开 trunk draft 模式、mask slot 并行、读 deep KV)仍是 draft 对齐主线,LoopD 的树调度 + fallback 分支是值得跟踪的增量(尤其其 bitwise 声明和 8.7× 串行步压缩)。LOON 对这一层**零输入**——它不碰 draft 质量。
2. **执行层**:LOON 提供三个已量化移植项,按优先级:
   - **逐槽 repair → packed multi-row repair forward**(最高优先,纯 host 重构;投影侧证据 47/17≈2.8× 权重传输差);
   - **verify 行数 vs Metal GEMM tile 粒度审计**,量化空闲行预算(搭车内容候选:HeadStart probe 输入行 / draft context prefetch,而非 TileCheck 式校验);
   - **fp8 KV 写入 layout 审计** + rollback 零搬移确认。
3. **overlap 层**:HeadStart 的 predict-prepare-match 与 LOON 正交,两者在词表投影空闲行这个资源上有竞争,设计时统一预算。
4. **明确排除**:中间 pass readout 作校验/draft 源(fg-probe CLOSED 判决在 Inkling 上维持;Ouro 83.1% 一致率是 early-exit 训练产物);显式 double-buffer(Metal 无对应执行模型)。
5. **新增警示**:§5.11 的 attention 随活跃 round 数 ×3.8 劣化(baseline)说明**任何增加同时在飞 round 数的调度都要付 attention 分散税**——Inkling fixed-3-pass 若做跨 pass 流水线,pass 间 KV 是否共享直接决定这个税是否存在。我们 merged verify 行共享同一 KV 历史,无 cross-round attention 惩罚——这比 LOON 的场景简单,是我们的结构性优势。

### 空白判决(一句话)

LOON 占先的是"dense looped 模型在 NPU 上的执行层 packing";**"fixed-pass MoE × merged-verify × 训练 drafter × 树调度"这个组合在三家文献里都是空白**,但执行层 packing 已不能作为独立新颖性贡献——只能作系统章节,新颖性必须来自 draft 质量/对齐或 MoE 特异性。
