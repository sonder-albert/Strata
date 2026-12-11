# head 轴 attention + top-N 选择:用户 steer 的核验与增量扫描(2026-12-07)

> 触发:用户 2026-12-07 提问——"attention 的有 token、有 ffn,那 head 之间为什么不能做 attention 或者某种类似的操作,
> 而且 loom attention 现在还没有 topn 的概念吧,可以试一试完全自由的 loom attention 和类似 deepseek sparse
> attention 那样取 topn 个的 head"。本文回答该问题并核验管线是否已覆盖,全部为结论增量,不重复
> crosshead-vertical-attention-scan.md(2026-12-06)的证据表。

---

## 一、三个核验结论(verdict first)

### 1. "loom attention 现在还没有 topn 的概念吧" —— 确认,且比你说的还要更远一步

Loom(2611.30634)全文精读确认:**连"精确实体级的 head 选择"都不存在,无论稠密还是稀疏。**
它的垂直 attention 读写对象是**压缩矩阵记忆 M 的 S 个槽位**(线性 attention 语义,q·M 稠密加权和),
head 的输出先经 MWrite 外积写入、与其他 head 的输出在槽位里**叠加(superposition)**——reader 读到的
从来不是"某个 head 的输出",而是槽位里的混合体。因此 top-N 无从谈起:没有实体可选。
全文 zero hit:top-k / top-N / gumbel / straight-through;one-hot 稀疏布线只在容量**证明**(Prop. 3.1(ii))
里作为理论可达上界出现,不是实现机制。
附录里唯一的 sparse 展望是"沿**序列**轴结合 sparse attention"(token 轴),与 head 轴无关。

含义:用户的两个提议——**完全自由 loom(精确实体稠密垂直 attention)** 和 **DSA 式 top-N head 检索**——
都是 Loom 明确绕开、从未实现也从未实验的形态。Loom 绕开的理由(naive loom attention 成本 O(L²TDw),
多一个深度因子)针对 train-from-scratch 全骨干替换;我们的 post-hoc zero-gated adapter + looped 注册表
不在其否定范围内。这个新颖性定位已在 crosshead-vertical-attention-scan.md 定稿,写作框架锁定为
"exact-entity vertical attention as a post-hoc adapter for looped transformers"。

### 2. "试一试完全自由的 loom attention 和 topn 个 head" —— 已在管线中,一字不差

这两个提议与 **loom v6 六臂实验**(2026-12-06 预注册,`loom-headattn-preregistration.md`)的两臂精确对应:

| 用户提议 | v6 臂 | 机制 |
|---|---|---|
| 完全自由的 loom attention | `headattn` | 每个 head 以 softmax 读取**所有上游 (layer,pass,head) 实体**,键/值为上游 head attention 输出切片,zero-gated pre-o_proj 注入,注册表 O(深度) 与上下文长度无关(E ≤ 12 core layers × 24 heads × 3 passes = 864) |
| DSA 式取 top-N 个 head | `headattn-topn` | per-(token, query-head) **硬 top-16 实体选择** + straight-through softmax 梯度——深度轴上的 DeepSeek Sparse Attention 直译 |

预注册判决树(数据落地前冻结,不事后改):
- **规则 A**:任一 headattn 臂 last10-mean 赢 LoRA 对照 ≥ 0.05 nats ⇒ 机制转移成立,stage-2 立项(写端可训练化);
- **规则 B**:topn ≈ dense(±0.05)⇒ **稀疏免费**,部署形态锁定 top-N(scan 从 O(864) 降到 O(16),Metal kernel 只需 16 实体 gather);topn 显著**优于** dense ⇒ "深度轴 DSA 式选择本身有帮助"是可发表级独立发现,优先社区 PR;
- stage-1 写端随机冻结,正面结果是机制**下界**证据(可训练写端只会更强);负面不死刑。

### 3. "head 之间为什么不能做 attention" —— 文献上能做且已有人做层内的,但层间/深度方向几乎是无人区

正交配系(不占新颖性,但要引用划界):
- **Talking-Heads**(Shazeer 2020):层内跨 head 混合 **attention logits/weights**——混合"往哪看",不跨层、不碰输出实体;
- **MEA**(2601.19611):层内跨 head 线性重组 K/V(HLC),dense,层内,副产品是 KV 压缩;
- **MoH / SwitchHead / NAMOH**(2410.11842 / 2609.38832 等):head 轴 top-k 存在,但选的是**激活**(谁干活),不是**检索实体**(谁听谁说);NAMOH 甚至用 head 分配 token 子序列做 token 轴稀疏。这是审稿人最容易混淆的一族,划界标准句已备好:"MoH 选的是 compute,我们选的是 memory/communication"。

真正的无人区组合(**novel-as-combined,置信 85-90%**):实体级跨 head attention + 深度轴硬 top-N +
looped transformer 挂载(跨 pass 实体注册表,pass-1/2/3 同一物理层作为独立实体)。looped/recurrent 文献
(ARLoop / What-Survives-a-Loop / DRT / MHAR)全部停留在层粒度或整条流粒度,无任何 head 粒度跨 pass 机制。

## 二、增量文献(2026-12-07 补扫,scan 之后新发/漏检)

| 论文 | 内容 | 与 v6 的关系 |
|---|---|---|
| NAMOH(2609.38832) | K-of-H head 激活路由,head 各管 token 子序列,token 轴稀疏收益 | 正交;head 激活轴 top-k 的最近代表,划界引用 |
| MEA(2601.19611) | 层内 dense 跨 head K/V 重组 + group norm,pretraining 更稳,KV 压缩副产品 | 正交;层内稠密 head 交互的有效性证据,支持"head 轴混合值得做"的大前提 |
| AttnEx(2612.01233,12-01 新发) | per-layer head 分配 + streaming top-k 的 sparse attention **indexer**(token 轴) | 方法借鉴:若 headattn-topn 赢,其 streaming top-k indexer 设计可移植到实体 scan 的 Metal kernel |

零命中维持:没有任何一篇在深度轴对 (layer,pass,head) 实体做 per-token 内容检索。

## 三、管线状态核验(2026-12-07 ~11:00)

- **loom v6 尚未点火**:Kaggle 周配额 30h 已耗尽(lla-probe push 被拒日志:"Maximum weekly GPU quota of 30.00 hours reached"),全部云端 kernel(loom v6 / depthkv v7 / lla-probe / dspark-v2fixed / engram-graft)处于 armed 等待状态,**配额 12-12 08:00 台北刷新**,watchdog 链(llapush/dkvv7push/v2fixseq/engramrepush/kchain)存活会自动按序发射。
- 无需任何额外实验动作:用户本次 steer 与预注册两臂完全一致,**没有新实验要加**。若 v6 判决后 stage-2 立项,增量项只有:写端可训练化(防坍缩)、N∈{16,32,64} 扫描、AttnEx 式 streaming indexer 的 Metal 移植评估。
- **inference 侧先验已入库**:headattn 实体注册表 O(深度) 而非 O(T),相对 sidecar/headcar 矩阵记忆(M∝T,长上下文每 token ~150KB 字节税)是结构性优势——这是"精确实体"路线相对 Loom 原生的部署侧论据,判决时先扣税再比。

## 四、一句话回答用户

你提的两个方向(自由跨 head attention、DSA 式 top-N head 选择)判断正确:Loom 确实没有 top-N 概念,
而且连精确实体都没有(它读压缩记忆槽)。这两臂正是 loom v6 已预注册的 headattn / headattn-topn,
实验设计、判决阈值、新颖性扫描全部就位,等 12-12 Kaggle 配额刷新后自动发射,不需要新增工作。
