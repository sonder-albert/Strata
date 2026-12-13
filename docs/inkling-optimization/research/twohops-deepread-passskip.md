# TwoHops(2612.15632)全文精读 + passskip 损失设计输入(2026-12-14)

触发:wave83 登记"passskip 12-19 点火前必须精读评估并入损失"(注:passskip 点火
已按 12-13 T4 训练迁移令移出 Kaggle,目标车道改为 bf16 原生卡;精读欠账与点火
车道无关,照还)。全文 37 页 PDF 一手精读,非摘要转述。

## 论文核心(原文核验)

**崩溃归因**:looped Transformer 浅监督(≤2-hop)深推崩溃的机制不是执行能力缺失,
而是 **representation-interface failure**——单步状态即使能正确 decode,跨 loop 的
hidden 表征漂移会污染**未执行的 waiting operations**(等待输入到来的位置)。语义
可解码 ≠ 连续可组合。

**Wait-CS 目标**(label-free,三项损失 L_CE + β_A·L_anchor + β_C·L_CS):
- 合成链上构造 detached state S;**executing frontier 不加约束**,waiting 位置
  (i > q+1)目标 = 其自身输入嵌入(保存/收缩),不是监督更深答案;
- **Clean(σ=0)在难任务上是假成功**(pins clean points,无 off-manifold pull,
  harder worlds 漂移);**Denoising(σ≤0.1, 行级高斯噪声于 HOLD&WAIT)才是真修复**:
  训练局部收缩 F_θ(S+ε)→S,形成 locally contractive basin;
- 结果:≤2-hop 标签训练,2048 hops 99.92%(1024× 深度外推);CoT 全轨迹监督/
  deeper-CE(d≤32)/RL(d≤8)/五种 ported loop objectives 全部撞深度墙
  (d≥8 起 <1% 或 d=64 崩塌至 0.25%)。
- **read-tolerance 框架**:ρ<1 阈值——组合性在 waiting drift + write error 低于
  read tolerance 时"点亮"(turns on),在收缩盆内饱和。泛化与失败的 loop 单步
  read tolerance 基本相同——成败全在漂移一侧。

## 对 Inkling/passskip 的映射判决

### 1. lla-probe 已收割数据的 ρ<1 零成本复核(预登记项,现结案)

per-layer 跨 pass K/V 余弦(6 文本 × 12 loop 层,110min 探针):

| 通道 | cos01 均值 | cos12 均值 | res1( pass-0 不可解释残差) |
|---|---|---|---|
| K | 0.810 | 0.882 | 0.118 |
| V | 0.796 | 0.824 | 0.147 |

**解读**:训练好的 Inkling 在固定 3-pass 下跨 pass 表征高度稳定(0.8-0.94),
且 cos12 > cos01 单调——**越深越不动**,是收缩盆形态不是漂移形态。write error
在更深 pass 衰减,与 Two Hops 的 contractive basin 判据一致。**结论:Inkling 的
训练已把 loop 收敛进收缩盆(注意 3-pass 域;2048-hop 外推域不适用也不必外推)——
passskip 主实验的 waiting-drift 风险等级从"未知"下调为"低-中"。** 训练好的
注意力残差/gate 结构很可能就是天然阻尼器(TF-Looped 附录 G 因果钉的同族证据:
naive 循环无阻尼发散,Inkling 有 gate 不发散)。

### 2. 但 passskip 改变的是写入拓扑本身——复核结论的适用边界

passskip 浅 prefill 跳段让 prompt 段位置的 pass-2/3 槽位**永远等不到写入**——
这是训练时从未见过的 waiting 形态(生产模型的 waiting 都有终点)。ρ 复核是在
**完整写入拓扑**下测的,不能外推到截断拓扑。因此:
- 主实验(gate bias only)仍是正确第一臂,不改;
- **失败模式分析的漂移特征判据细化**(附录 A §4 的操作化):质量门不达标时,
  必须先看长程依赖错误是否随深度/长度不成比例恶化——若是,归因 waiting-drift,
  Wait-CS 臂升级;若错误均匀分布,归因信息缺失本身(KV 真没了),Wait-CS 无用,
  应转预训练馏分方向。两类失败的开方完全不同,禁止混诊。
- **denoising 变体是强制项不是可选项**:若启用 Wait-CS 臂,直接上 σ≤0.1 噪声版,
  clean 版在原论文难任务上是假成功,不必浪费一轮臂位复证。

### 3. Wait-CS 移植的构造修正(相对附录 A §3 的更新)

附录 A 的候选构造有一处需要修正:Two Hops 的 frontier 不加约束是**刻意的**
(execution frontier 必须自由演化,约束它会破坏执行机制)。移植版:
- 对象位置:浅 prefill 被跳过写入的 prompt 段(pass-2/3 槽位)—— waiting 角色;
- **不约束 decode 区 frontier 与 answer 段执行位**;
- 目标:pass-1 写出的表征在 pass-2/3 应保持(收缩目标用模型自身 pass-1 输出
  的 detached 副本——与 L_anchor 的 detached-embedding 纪律同构,不需要外部标签);
- 成本会计更新:一次额外 denoise 前向 ≈ +30-50% 训练步时。bf16 车道(魔搭/百度)
  步时未知,**先跑通 gate-bias 主臂拿到步时实测,再决定 Wait-CS 臂的成本可承受性**
  ——不在无实测锚时承诺预算。

### 4. 对 loom/depthkv 线的侧向输入

loom v7 stage-2 预注册增补已登记"新通道训练的 waiting-state 一致性正则"——
精读确认该正则的正确形态是 **denoising 收缩**而非 clean 保持;且必须避开
execution frontier。v7 stage-2 点火时(等 v6 判决,目前冻结)按此形态写损失。

## 结案状态

- 精读欠账清偿(12-19 前完成,实际 12-14);
- ρ<1 复核预登记项结案:**收缩盆证据成立,passskip 主臂风险下调**;
- passskip 设计文档附录 A 不需要改写——本文档作为其精读增补丁,失败归因操作化
  判据以本文 §2 为准。
