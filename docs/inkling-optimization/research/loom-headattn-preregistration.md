# loom headattn 臂判决树预注册(2026-12-06,v6 确认轮适用)

> 预注册时间:2026-12-06,Kaggle 配额刷新(12-12)之前、v6 六臂实验点火之前。
> 适用范围:`run_loom_singleproc.py` 六臂(base / lora / headattn / headattn-topn / sidecar / headcar),
> 每臂 250 步,单进程单骨干,SparrowND+AdamW 优化器,样本序与初始化跨臂一致。
> 解析器:`~/dageno-modelbench/kaggle-loomsidecar/tools/parse_loom_verdict.py`(已含本文全部规则,本文是它的语义说明)。
> 本文档在实验数据落地**之前**写成,判决时不得事后修改阈值;如需修改,另开文档并标注为 post-hoc。

---

## 一、实验要回答的问题(用户 2026-12-06 steer 的精确化)

用户假设:attention 既然沿 token 轴做(水平)、FFN 沿特征轴做,那么 **head 轴(垂直/深度方向)也可以做 attention 或类 attention 操作**;Loom 原论文没有 top-N 稀疏概念,应测试:

1. **完全自由的稠密跨 head attention**(`headattn`):每个 head 以 softmax 读取**所有上游 (layer, pass, head) 实体**(键/值为上游 head 的 attention 输出切片),注入点 zero-gated pre-o_proj,实体注册表与上下文长度 T 无关(E ≤ 12×24×3 = 864 上限,~130KB/序列)。
2. **DSA 式稀疏变体**(`headattn-topn`):per-(token, query-head) **硬 top-16 实体选择** + straight-through softmax 梯度——深度轴上的 DeepSeek Sparse Attention 类比。

stage-1 有意限定:write keys/values 为**随机投影 + detach 常量**(不训练)。因此:

- 正面结果是路由机制的**下界证据**(随机特征对照下仍赢 ⇒ 机制本身有效,可训练写端只会更强);
- 负面结果**不构成机制死刑**,只降优先级——判决树如实编码这一不对称性(见四-5)。

对照纪律:`lora` 为参数匹配对照(4.31M,比 headattn 3.24M 多 33%——对 headattn 系是**保守方向**对照,打平时按 1.33× 参数差修正解读,偏向低估 headattn);`base` 为训练信号 sanity anchor;`sidecar`/`headcar` 为矩阵记忆族参照。

## 二、主判决规则(WIN 阈值 0.05 nats,last-10 mean 口径)

记号:`Δ(arm) = last10_mean(arm) − last10_mean(lora)`;负值 = arm 更好。噪声带宽 ±0.02–0.05 nats。

### 规则 A:headattn 系 vs LoRA(机制是否转移)

| 条件 | 判决 |
|---|---|
| Δ(headattn) < −0.05 或 Δ(headattn-topn) < −0.05 | **机制转移成立 → stage-2 立项**:写端可训练化(键训练 + 防坍缩约束)、Metal 推理适配设计、规模放大。 |
| −0.05 ≤ Δ ≤ +0.05(两臂都) | **parity → 按预注册 DROP 主线**,转 MoTA/ctrlgate 优先级。例外:若同时 topn-vs-dense 显示 sparse 无成本(规则 B parity),可把 headattn-topn 降级保留为"零成本免费午餐候选"存入 backlog,不投入 stage-2 训练预算。 |
| Δ > +0.05(两臂都) | **比纯参数增益更差 → 机制有害于该规模**,DROP;写报告说明随机写端混淆不豁免此判决(有害信号强于下界论证)。 |

### 规则 B:topn vs dense(稀疏化是否免费)

| 条件 | 判决 |
|---|---|
| \|last10(topn) − last10(dense)\| ≤ 0.05 | **稀疏免费 → 部署形态锁定 top-N**(推理 scan 成本从 O(E≈864) 降到 O(16),~2% FLOPs 税基本归零;Metal kernel 只需 16 实体 gather)。 |
| topn 显著优于 dense(< −0.05) | **DSA 式选择在深度轴上本身有帮助**(去噪/路由锐化效应)——这是可发表级别的独立发现,写进实验报告并优先社区 PR。 |
| dense 显著优于 topn(> +0.05) | **长尾实体携带真信息**:若规则 A 同时判定机制转移,stage-2 必须含 scan 优化设计(或增大 N 扫描 N∈{16,32,64} 曲线);推理成本重估。 |

### 规则 C:sanity 与截尾

- `lora − base` 应 < 0;若 ≥ 0,整轮训练信号存疑,所有机制判决降级为 INSUFFICIENT,先查训练管线再解读。
- 任一臂 TRUNCATED(steps < max(30, 60%×250=150)或 kernel 未完成):该臂判决为 **INSUFFICIENT DATA,不构成机制 kill**;12-12 后 500 步确认轮补判。v5(无 checkpoint 修复,headattn 必 OOM 截尾)的数据一律只作参考,不进判决。
- selftest 任一 FAIL:该臂数据作废,integration defect,先修再训。

### 规则 D:部署税修正(推理成本进入"显著赢"门槛)

LoRA 折叠后推理零成本;headattn-topn 有非零但很小的成本(16 实体 gather + 零增益时 fold 掉);稠密 headattn 的 O(E) scan 在 batch-1 decode 是显式税。因此规则 A 的"赢"在语义上是"赢到值得付部署税":

- stage-1 的 0.05 nats 门槛作为**初审**;进入 stage-2 前必须完成 Metal 侧成本实测(scan/gather 实测 μs/token),若训练增益换算的 tokens/s 收益 < 部署税,降级为 backlog。
- 反过来,**headattn 系的实体注册表 O(深度) 而非 O(T)** 是它相对 sidecar/headcar 矩阵记忆(M ∝ T,生产长上下文下每 token 150KB 级字节税)的结构性优势:sidecar/headcar 即使训练赢了,判决时必须先扣除长上下文字节税再与 headattn 系比较。

## 三、失败模式清单(判读时对照,防止把缺陷当结论)

1. **零初始化逃逸失败**:gate_inject 梯度在 step-0 已验证 > 0(smoke max ~150–210),但若 250 步后 gates 仍 ≈ 0(需 log gate norm——v6 payload 已含 [mem]/loss,不含 gate norm;**若判决依赖此项,解析前先从 kernel 输出核对,缺失则在确认轮补 log,不事后改本轮判决**),则"parity"应解读为"adapter 未激活"而非机制无效。
2. **随机写端坍缩混淆**:write_k 不受训,实体键的分布质量依赖随机投影质量;negative 结果不排除"可训练写端救活"——已在 stage-2 立项条件中编码。
3. **top-N 梯度偏差**:straight-through 的 dense-softmax 梯度与硬稀疏前向不匹配,top-N 臂欠训是已知噪声源;若 topn ≪ dense,先检查是否梯度失配(熵坍缩),再下"长尾有信息"结论。
4. **跨 pass 实体污染**:注册表跨 loop pass 共享是设计意图(pass-3 读 pass-1/2),但也意味着 pass 间分布漂移会进 logits;若所有臂(含 lora)在后 1/3 步数发散,先怀疑 shared-registry 稳定性而非机制。
5. **T4 bf16 编译禁用**(Tesla T4 cc7.5 不支持 bf16 inductor 编译)使 v6 eager 路径步时不可控;步时只影响配额效率,不影响判决数学,但若因此截尾按规则 C 处理。

## 四、判决后的行动映射

| 判决组合 | 行动 |
|---|---|
| A-win + B-sparse-free | stage-2:可训练写端(VQ-VAE 式 stop-grad / EMA 键更新,防坍缩;文献调研结论到时并入),N 扫描,Metal gather kernel 原型;同步写 HF/上游 PR 草稿(用户要求社区贡献)。 |
| A-win + dense-wins | stage-2 同上但加 scan 优化子课题;Metal 成本重估后再定部署形态。 |
| A-parity + B-sparse-free | DROP 主线;headattn-topn 作为零成本候选入 backlog,不投训练预算。 |
| A-loss | DROP,报告归档;写端随机混淆如实记录为限定条件。 |
| 全体 INSUFFICIENT | 确认轮(500 步,修 gate-norm 日志)再判,不立新方向。 |

## 五、与既有 settle 的接口

- Loom 原论文矩阵记忆路线**推理侧已关闭**(SKILL.md 12-05/12-06 条目:decode 84.6–92.3% of baseline,M∝T 字节税);本实验是 head 级路由机制的独立检验,**不是给矩阵记忆翻案**。sidecar/headcar 两臂仅为参照系,其"赢"不自动翻案——需先过长上下文字节税核算。
- 优化器 muon 系(SparrowND)为全臂统一,符合用户 standing order。
- 本线优先级:架构魔改(本线在内) > infra 重构 > draft;与 MoTA/ctrlgate 的竞争关系按规则 A-parity 出口裁决。
