# DLA(Decomposed Latent Attention)精读报告 — arXiv 2612.02990

日期:2026-12-07 · 精读员:Codex · 证据基础:arxiv.org/abs/2612.02990 摘要页核验 + arxiv.org/html/2612.02990v2 全文逐节精读(正文 1-7 节全部读完,无附录)
**编号核验通过**:`2612.02990` = "DLA: Decomposed Latent Attention for Looped Language Models",Zhenhe Wu / Weihua He / Xinlai Kang … Hanting Chen(Huawei Technologies + 北大/北信科),v1 2026-12-02,v2 2026-12-03(本报告基于 v2)。与任务给的编号/标题完全一致。

---

## 0. 一句话定位

DLA 是**任务微调期的 cache 表示架构**,不是 post-hoc codec:冻结 checkpoint 只是初始化起点,backbone 和压缩映射在任务 CE 损失下**联合训练**(§3 "Training and inference settings")。它把跨 loop KV 轨迹分解为**全维均值(原样存储)+ 固定正交基上的 n−1 个 contrast(各压到 p=16 维)**,用极小参数量换到比 LLA/HLA 更低的常驻内存和更高的任务分。**对 Inkling fixed-3-pass 成品线,DLA 不能直接部署——它是训练线参照系,不是成品线先例。**

---

## 1. 三家分解的数学对照(核心问题 1)

### 1.1 DLA 的"均值 + contrast"分解(§2.1-2.2,Eq.1-5)

固定 token t、物理层、KV head,z_{r,t}∈R^d 为 loop r 的 K 或 V 向量(K 取 **pre-RoPE**):

```
μ_t = n^{-1} Σ_r z_{r,t}                      全维均值,d 维,原样存储
a_{j,t} = Σ_r S_{rj} z_{r,t},  j=1..n−1       n−1 个 contrast,各 d 维
```

S ∈ R^{n×(n−1)} 是 **1^⊥ 的固定正交基**——不学习、不校准:power-of-two 深度用 Sylvester-Hadamard 矩阵去均值列(按 bit-reversal 排序,Eq.2),任意深度用 Helmert 基(Eq.3)。contrast 就是"半 loop 之和减另一半 loop 之和"这类跨 loop 加权重差。由于 Σ_r(z_{r,t}−μ_t)=0,轨迹变差严格住在 n−1 维子空间,均值+contrast 是**无损坐标变换**(压缩发生在下一步)。

每个 contrast 用**独立的学习线性对**压到 p 维(Eq.4-5):

```
u_{j,t} = U_j a_{j,t},      U_j ∈ R^{p×d}     (p=16,d=96 或 128)
cache c_t = (μ_t, u_{1,t}, …, u_{n−1,t})
D_r(c_t) = μ_t + Σ_j S_{rj} V_j u_{j,t},  V_j ∈ R^{d×p}   loop r 读出重建
```

关键性质(§2.2):S 列零和 ⇒ **无论瓶颈丢多少信息,重建轨迹的均值恒等于真实均值**——共享分量结构性无损,只有 loop 特异变差承受压缩。每 token 每 head 每 K/V 存 `d+(n−1)p` 标量替代 `nd`。初始化:U_j=P_j^T,V_j=P_j,P_j 为原生 contrast 未中心化二阶矩的前 p 特征向量(64 条训练样本校准,§3 "Other settings"),之后**随 backbone 联合训练**。线性性允许沿 loop sweep 增量累加 code,最后一 loop 结束后 commit(Fig.2b);当前 sweep 内,loop r 对历史 token 读 D_r(c_s),对当前 token 用自己的原生 KV,统一一个 softmax 分母(Eq.6,Fig.2c)。pre-RoPE 存储,读出重建后再加源位置旋转(Eq.6)。

### 1.2 三家对照表

| 维度 | **LLA**(2607.15456) | **DLA**(2612.02990) | **TALA**(2611.39694) |
|---|---|---|---|
| 坐标系 | 无显式分解;stacked 轨迹 x∈R^{T·d} 整体减校准均值后投到**学习出来的联合低秩基** | **固定正交基**(Hadamard/Helmert)显式分离共享/变差:均值走无损旁路,contrast 走瓶颈 | 无显式基;base latent(从 token embedding 投影,全栈共享)+ 窄 stage latent 相加 |
| 存什么 | latent c∈R^r(K/V 分开,r_v>r_k) | μ(d 维原样)+ n−1 个 p 维 code = d+(n−1)p 标量 | base + stage latents |
| 重建 | **每 loop 一张独立 up 矩阵** W_{up,t};latent 共享、重建 map 不共享 | 固定基系数加权:V_j u_j 按 S_{rj} 混合,**重建基固定、学习只在 contrast 维** | KV = base 贡献 + stage 贡献,由训练的投影权重决定 |
| 压缩发生在哪个域 | **loop×channel 联合域**(T·d 维一次投影) | 先 loop 域(固定变换)再 channel 域(学习瓶颈)——**两域分离** | 训练塑造的端到端域 |
| 参数量(额外权重) | Ouro:**0.516 GiB**(DLA 的 14.7×);Huginn 5.962 GiB(38.2×) | Ouro:**0.035 GiB**;Huginn 0.156 GiB——瓶颈只在 contrast 上,矩阵小 | 训练期架构,参数摊进模型 |
| 均值处理 | 校准集经验均值,**不逐 token 存** | **逐 token 存全维 μ**——这是它省参数、保共享分量的关键设计,也是它 cache 宽度高于纯 latent 的原因 | base latent 承担共享角色(低维) |
| 介入时机 | **post-hoc**:teacher 全程冻结,codec-only 蒸馏 3000 步 | **任务微调期**:backbone+压缩映射联合训练,任务 CE,无蒸馏/重建辅助损失 | **预训练期**:从头 sculpt |

**contrast code 是什么对象**:loop 域固定正交变换后的跨 loop 加权重差向量(d 维),经学习线性映射 U_j 压到 p 维的 low-dim 表示。它不是轨迹低秩投影(那是 LLA),也不是训练塑造的 stage delta(那是 TALA)——它是"固定基系数 × 学习 channel 瓶颈"的两步对象。

### 1.3 与 LLA 的深层差异

LLA 把 T·d 维轨迹当**一个**高维向量做低秩近似,均值/变差混在同一个瓶颈里竞争预算——DLA 论文 §1 的 obstacle (1) 原话:"Direct averaging removes the variation, while a joint low-rank bottleneck does not explicitly preserve the shared component. As a result, it is unclear how to allocate a limited storage budget between common content and loop-specific variation." DLA 的回答:**不让它们竞争**——均值结构性旁路,瓶颈只管 n−1 个 contrast。参数效率的来源同此:LLA 的 W_down 是 T·d×r 大矩阵,DLA 只有 2(n−1) 张 d×p 小矩阵。

---

## 2. post-hoc 还是训练期(核心问题 2)——判决:训练期,不能 post-hoc 部署到冻结 checkpoint

证据链:

1. **§3 "Training and inference settings"**:所有方法(DLA、DLA-SW、以及对照的 LLA/HLA 适配版)从同一原始 checkpoint 出发,backbone 与 cache maps 用任务 CE **联合微调**,lr 5e-6,MATH/QASPER 一个 epoch、MBPP 十个 epoch。论文明确说这把 LLA 原来的蒸馏/attention-matching 阶段**替换**掉了("This replaces the original distillation or attention-matching stages")——即 DLA 论文里的 LLA 数字**不是** LLA 原论文的 post-hoc 协议,而是同监督下的架构对比。
2. **§1 贡献声明**:"After initialization from training-set activations, both modes **jointly optimize the backbone and compression maps** using only the task cross-entropy loss, without auxiliary distillation or reconstruction objectives." 无任何冻结 backbone 的实验臂。
3. **§1 动机 obstacle (2) 整个就是训练-推理一致性**(cache 构建依赖:token 的最终 code 最后一 loop 才有,但后续 token 前面的 loop 就要读),DLA/DLA-SW 的两条训练路线(interleaved refinement / causal blockwise)都是**训练程序设计**——post-hoc codec 不存在这个问题被提的必要。

**边界澄清**:这不排除"DLA 分解形式 + 冻结 backbone 蒸馏"的变体可能成立(特征向量初始化已是零训练的),但**本论文没有提供该臂的任何证据**;其卖点数字全部来自联合微调协议。对 Inkling 成品线的意义:**DLA 没有打破 LLA 作为唯一 post-hoc 先例的地位,反而确认了"训练期玩家"阵营再添一员。**

---

## 3. DLA-SW 滑窗变体(核心问题 3)

### 3.1 精确形态(§2.3,Eq.7,Fig.3)

读规则按**查询-键距离**分流:

```
z^(t)_{r,s} = D_r(c_s)     if t−s > W    (远历史:重建 code)
              z_{r,s}       if t−s ≤ W    (近窗口:原生 per-loop KV)
```

- W 计已完成的过去 token(主实验 W=128),当前 token 始终用原生 KV 单独计入;
- 两段喂**同一个注意力**(Eq.6 单一分母),无分支、无门控;
- 查询从 t 推进到 t+1 时,位置 t−W 滑出窗口,此后由已 commit 的 code 供应(Fig.3c);
- T 个已完成 token 的持久 cache:每层每 head 每 K/V `T[d+(n−1)p] + nd·min(T,W)` 标量;W=0 退化为 DLA。

### 3.2 训练-推理一致性声明(Causal blockwise training,§2.3)

块长 B≤W 时,块内任意查询与同块历史位置距离 ≤B−1<W,全部走原生 KV;块外远位置的 code 在块开始前已全部 commit。**从同一前缀 cache 出发,块并行与逐 token 计算在每个因果位置读到完全相同的 KV**——论文给出对块归纳的精确算术等价声明。这是 DLA-SW 独有性质;作为对照,纯 DLA(及 LLA)只能用 **8 步交错细化**(interleaved refinement,引 Huang et al. 2026)近似——按位置 mod 8 分组轮替刷新 code,未 commit 组仍供旧 code,只是近似。

### 3.3 窗口扫描(Table 3,§5)

W∈{64,128,256},B=W 绑定。加宽窗口的代价:Ouro prefill 均值 +0.141 GiB(64→256),Huginn +0.483。分数方向**任务依赖且无一致赢家**:QASPER 上 W=64 双双最优;Ouro/MBPP+ W=256 最优(50.79 vs 128 窗 46.83);Huginn/MBPP+ 相反。**不存在"窗越大越好"**——128 是合理默认而非上限。

### 3.4 对 Inkling 混合层型的映射判断

Inkling 本身是 SWA-1024 + 每 6 层 hybrid 全注意力的混合层型。**DLA-SW 与 Inkling 的 SWA 是两个不同轴**:DLA-SW 的窗口解决的是"训练并行 vs 推理逐 token 的 cache 依赖一致性"和"近距高保真",跨 loop 轴的压缩照样在每个位置发生;Inkling 的 SWA 是沿**序列位置轴**的容量封顶。若移植,形状会是"SWA 层靠 ring 封顶、不需额外窗口逻辑;全注意力层用 DLA-SW 的近窗原生+远窗 code"——DLA-SW 的窗口成本主要落在 hybrid 全注意力层才有意义。DLA-SW 的块并行一致性证明假设同一套 cache 依赖,Inkling 的 relbias+outgate 无 RoPE 特性与此兼容(甚至比 RoPE 模型更干净),但**整条路都属于训练线**。

---

## 4. 数字:压缩 vs 质量(核心问题 4)

### 4.1 协议警告

全部数字是**任务微调后**的任务分与实测常驻内存(含 backbone 权重+附加参数+固定 buffer+KV),不是 post-hoc 保真度曲线。LLA/HLA 的 numbers 是本文的"同监督适配版",**与 LLA 原论文的 post-hoc 数字不可直接混排**。

### 4.2 主结果(Table 1)

| 设置 | FullKV | Mean sharing | LLA | **DLA** | HLA | **DLA-SW** |
|---|---|---|---|---|---|---|
| Ouro/MATH-500 acc | 47.40 | 43.40 | 41.80 | **44.40** | 44.60 | **46.40** |
| Ouro/MBPP+ pass@1 | 50.26 | 37.30 | 48.15 | 42.06 | 49.47 | 46.83 |
| Ouro/QASPER F1 | 39.79 | 41.74 | **43.83** | 41.78 | 30.34 | 41.98 |
| Huginn/MATH-500 acc | 12.20 | 8.60 | 8.00 | 10.60 | 10.60 | 9.80 |
| Huginn/MBPP+ pass@1 | 21.16 | 19.58 | 19.58 | **21.96** | 20.11 | **21.96** |
| Huginn/QASPER F1 | 38.03 | 37.94 | **38.01** | 35.51 | 18.78 | 37.45 |

- 12 组配对比较中 DLA 系 7 胜、**12 组全部内存更低**;均分 +2.29。
- 均值共享这个零参数 baseline 意外地硬(Ouro/QASPER 41.74 > FullKV 39.79,疑有正则化效应)——但 MATH/MBPP 上它明显落后 DLA 系,**纯共享分量撑不起 loop 特异信息**,与 LLA 论文 final-loop-reuse 崩溃同一方向。
- Ouro/MATH-500 上 DLA-SW 46.40 距 FullKV 47.40 只差 1 点;Huginn/QASPER 上 DLA-SW 内存省 31.1% 只花 0.58 F1(§7)。

### 4.3 内存(Table 1 / Fig.4 / §5)

- 摘要口径:固定超参六设置平均,DLA 常驻内存比 LLA 低 **23.5%**(13.311→10.177 GiB),DLA-SW 比 HLA 低 **15.2%**(12.224→10.372 GiB)。
- 差距几乎全部是**参数量**:LLA 附加权重 Ouro 0.516/Huginn 5.962 GiB vs DLA 0.035/0.156 GiB(14.7×/38.2×);Huginn/QASPER 上 5.813 GiB 的预算差里 5.806 GiB 来自权重(§4)。
- DLA 六设置全部低于 FullKV 均值;LLA/HLA 各有三设置反超 FullKV(短序列任务上压缩省不出附加参数的钱);DLA-SW 仅 MBPP+ 微超(0.34%/0.54%)。Huginn/MATH-500 decode 峰值:FullKV 44.00 vs DLA 28.10/DLA-SW 28.29 GiB。
- **压缩强度估算**:Ouro 上 d+(n−1)p = 128+48=176 vs 原生 nd=512,约 **2.9×** cache 宽度压缩;Huginn 96+31·16=592 vs 3072,约 **5.2×**——与 LLA 原论文保真档(1.33-5.33×)同一区间,但 DLA 的卖点是**同等宽度下参数小一个数量级+训练内生**。

### 4.4 训练成本(Table 2)

8 步交错 vs 2-pass prefill(HLA 式):交错在 MATH/MBPP 上分高(Ouro/MATH +3.40)但训练时间 **4.78-12.08×**;QASPER 反而 2-pass 分高且便宜。DLA 无窗模式的高质量训练**不便宜**——DLA-SW 的块并行一致性同时是质量属性和成本解药。

### 4.5 与 LLA/TALA 的 iso-compression 对比状态

论文做了 DLA-vs-LLA、DLA-SW-vs-HLA 的同 code 宽度配对(§4.2),但**没有与 TALA 的任何对比**(TALA 未被引用,相关工作只提 MLA/LLA/HLA)。跨论文横比因协议不同(post-hoc vs 微调 vs 预训练)不可做严格 iso-compression——这本身就是重要事实:**三家的数字活在三个不可通约的协议里**。

---

## 5. 对 Inkling-2-Mini 的可移植性与三选一判决(核心问题 5)

### 5.1 可移植性逐项

1. **n=3 非 power-of-two**:Hadamard 基不适用,但论文给了任意深度的 **Helmert 基**(Eq.3,§2.1)——n=3 有 2 个 contrast,坐标系问题可解。
2. **T=3 的 contrast 容量**:Inkling n=3 时 cache 宽度 d+2p,压缩上限 nd/(d+2p)=384/160=2.4×(p=16,d=128)。空间比 T=4 更小,与 LLA 精读中"T=3 秩天花板"同构。
3. **无 RoPE 利好依旧**:pre-RoPE 存储+读出加旋转的复杂度对 Inkling 不存在。
4. **任务微调协议 vs Inkling fixed 成品**:**硬性不匹配**。Inkling 成品线前提是冻结 checkpoint;DLA 全部证据都在"backbone 联合微调"下。其训练量(单 epoch MATH 7500 题 ×8 卡)虽非预训练级,但已超出 post-hoc 范畴。
5. **DLA-SW 块并行一致性对 Inkling 训练线有价值**:若未来 LCS 式训练介入,这是目前已读文献中唯一给出"训练并行 × 推理逐 token 精确一致"证明的设计。

### 5.2 三选一判决

**成品线(fixed-3-pass,kaggle-lla-probe):LLA 仍是唯一正确参照系,DLA 没有动摇这一点。** DLA 与 TALA 同属训练期阵营:DLA 是"任务微调期"玩家,TALA 是"预训练期"玩家,LLA 是唯一的"post-hoc"玩家——三家不是同赛道竞品,而是介入时机谱系上的三个点。DLA 对 Inkling 的真正增量是**分解形式的知识贡献**:mean 走无损旁路、只有 contrast 过瓶颈、固定正交基替代学习坐标系——这套结构**可以被移植进 LLA 式 post-hoc codec 的设计**里(例如 probe 里加一臂"显式存均值+低秩 contrast"对比"整体低秩轨迹")。mean-sharing baseline 的强硬表现(两个骨干、三个任务)独立佐证了"跨 loop 共享分量是 KV 信息的主体"——与 LLA 的 loop 轴低秩发现、TALA 的 base+stage 形状三方互证。适用边界:LLA——冻结成品、快速验证;DLA——允许任务微调、追求部署内存上限;TALA——从头训练、追求压缩率上限。

---

## 6. 值得带回 probe 的具体条目

1. **均值旁路消融**:Inkling loop 轨迹探针应加测"均值能量占比"——若跨 loop 方差主要住在均值方向,则显式存均值是廉价必胜项。
2. **固定基 vs 学习基**:DLA 用固定 Hadamard/Helmert 基就够用,说明跨 loop 坐标系可能不需要学习——probe 的 SVD 臂可加"Helmert 固定基 + per-contrast SVD"对照,零训练成本。
3. **训练成本警示**:若未来走微调线,交错细化 4.78-12× 的训练时间乘数(Table 2)必须进预算;DLA-SW 块并行是解药但 W 扫描显示无免费午餐。
4. **iso-compression 横比禁区**:引用 DLA 数字时必须带"任务微调协议"前缀,禁止与 LLA post-hoc 数字排同一列。

---

## 引用

- DLA paper: https://arxiv.org/abs/2612.02990 (v2, 2026-12-03);HTML 全文: https://arxiv.org/html/2612.02990v2
- 直接对照对象: LLA https://arxiv.org/abs/2607.15456 · HLA arXiv:2610.07940(本文 baseline 兼 DLA-SW 参照) · interleaved training 引自 Huang et al. arXiv:2605.26797(Latent Recurrent Transformer)
- 骨干: Ouro arXiv:2510.25741 · Huginn arXiv:2502.05171
- 内部参照: lla-deepread.md(同目录,post-hoc 先例精读) · wave60-tala-molt-kvmemory.md(TALA 判决) · kaggle-lla-probe(移植目的地)
