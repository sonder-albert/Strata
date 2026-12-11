# Prefill pass-skip 适配训练设计（2026-12-04，ctrlgate 同族，Kaggle 排队第三位）

规格来源：SKILL.md L2453 既定判断——"prefill-pass-skip 实验需要同样的 gate surfaces：
更少 prefill passes = controller/message state 被塑造成只用了一部分 passes 的样子 →
训练 pass-count-conditioned controller bias"。本文件把这句话落成可训练 payload。
配套草案：`research/passskip/train_passskip_cloud.py`（py_compile 过，未上 GPU）。
**不动 `kaggle-train/payload/` 原文件；leader 审核后才入队。**

## 1. 部署面分析（机制的现实约束，先于训练设计）

`INK_PREFILL_PASSES=N` 已在引擎里（ink_metal_runner.h:3384 区）：纯 prefill step
只跑 N/3 个 loop pass，decode 保持全 3 pass。coda 层 visit 编号已做锚定修复
（reduced pass 下 coda KV 不会错位）。**但跳过 pass 的 prompt 段 K/V 是什么，
决定了整个适配问题的形状**——这是设计前必须钉死的事实：

1. **Metal 分配即零**：`mtl_rt.mm:311`——`alloc()` 对每个 buffer `memset(0)`。
   每 pass 的 KV/conv 存储槽按 visit 静态分配，浅 prefill 不写的 pass-2/3
   prompt 行**保持精确的零**（不是垃圾）。
2. **decode pass-2/3 attention 读到的因此是确定的病态面**：零 key 使
   q·k = 0，注意力 logits 只剩 relative-position bias 项；零 value 使这些
   位置对输出贡献为零——效果是 **softmax 分母膨胀而分子无贡献**（对真实
   prompt 内容的注意力被系统性衰减，衰减幅度取决于 position bias 在零区
   的分布），外加 conv taps 读零。模型从未在这种输入面上训练过，未适配
   时质量崩塌——`INK_PREFILL_PASSES` 注释自己就是这么警告的（"left as
   zeros/garbage...exactly the defect FP-Solve-style edited KV is meant to repair"）。
3. **这个面是确定性的、可精确复现的**——所以它可以被训练适配，而不需要
   任何推理期修复机制。这是本方案存在的根本理由：gate bias 不改变注意力
   读什么，但可以改变 decode 各 pass 对"被衰减的 prompt 上下文"的利用方式
   （controller/message state 决定 q/k/v/mlp 输入如何被门控混合）。
4. dspark tap 警告（ink_metal_runner.h:393-411）**不适用**于 prefill-only
   减 pass：decode 跑全 pass，final-pass tap 照常刷新。只有 decode-pass
   削减方向（LoopBridge 线）才踩那个坑。组合测试时仍需留意。

## 2. 机制

bias 库 `bias[kind][layer][n_cond][pass_slot][gate][2304]`：

- `kind ∈ {q,k,v,mlp}`（4 种 message gate，每层 4 个，12 loop 层）
- `n_cond ∈ {0,1,2}` = prefill 实际 pass 数 − 1（服务器级静态配置）
- `pass_slot ∈ {0,1}` = pass-1 / pass-2 消息（pass 0 无消息，与 ctrlgate 相同）
- `gate ∈ {forget, message}`

数学形式与 ctrlgate 完全同构：pre-tanh fp32 logit 上加性偏置

    forget = tanh(forget_gate_proj(gh) + b[n_cond][pass_slot][0])
    msg    = tanh(message_gate_proj(gh) + b[n_cond][pass_slot][1])

参数规模：4×12×3×2×2×2304 = **1.33M**（ctrlgate 的 3 倍，全是向量）。
**推理零新增 ops**：n_cond 在推理期是服务器静态量，fold 时按 (n_cond, pass_slot)
取出向量与 ctrlgate 完全相同的 broadcast add 注入点（ctrlgate-engine-integration.md
已审计的三个执行路径全部适用），kernel 本身一行都不用改。

**为什么 pass_slot 索引不需要改**：ctrlgate 的 per-gate counter mod 2 按前向内
消息触发顺序计槽。decode 前向永远跑全 3 pass，其槽位分布与 prefill pass 数无关
（消息由前一 pass 状态算出，单次前向内完整重建）——训练与部署的槽位语义天然
一致，这是复用 ctrlgate counter 机制不用改的关键论证。

## 3. 训练协议（两段式 teacher forcing，部署精确复刻）

每 step：
1. 采样 `N ∈ {1,2,3}`（默认 {1: 0.35, 2: 0.35, 3: 0.30}；N=3 腿锚定全 pass
   条件——见 §5 组合契约）。采样序列的 prompt/answer 切分点（prompt 长度
   ∈ [max(48, 0.25·len), len−max(32, 0.25·len)]）。
2. **段 P（no-grad）**：`config.loop_num_passes` monkey-patch 为 N 跑 prompt
   forward。HF 实现的 pass 循环是 `for loop_idx in range(1, config.loop_num_passes)`
   （modeling_inkling2_loop.py:1398），patch config 即精确复刻推理期 prefill。
3. **cache 手术**：向未执行 pass 的 loop 层 cache 槽（pass-1: ids 24-35，
   pass-2: ids 36-47）写入**零 K/V**（形状模板取 pass-0 槽 6-17）+ 零 conv
   state（`conv_states[state_idx]` 置零 + `has_previous_state=True`——精确
   复刻"已分配未写入"）。零是 detach 常数：浅 KV 面是输入条件不是梯度路径。
   `--surgery-witness` 首步断言槽位数/形状/prompt 长度匹配，防空转。
4. **段 D（grad）**：answer 段 teacher-forced 前向，**全 3 pass**（部署 decode
   语义），bias 按 `n_cond = N-1` 触发。CE 只算 answer 位置（部署目标就是
   decode 质量；prompt 位置是脚手架）。反传只更新 bias 库。

**梯度饥饿问题不存在**（设计论证）：prefill 期 bias 触发在 no-grad 段内，
但 N=2 时 prefill pass-1 用的 slot 0 与 decode pass-1 共享同一向量——decode
段的 slot-0 触发携带梯度。N=1 时 prefill 无消息、bias 不触发，全部适配压力
本来就该在 decode 段。这与 ctrlgate counter 机制是同一个共享论证。

**batch=1 per row**（与 ctrlgate 的全序列 padding 不同，有意为之）：
prompt/answer 边界是位置性手术目标，padding 会把假 prompt 位置注入零 KV
区——部署中不存在这种状态，padding 恰恰污染被训练的面。吞吐代价：step 时间
≈ 行数 × 全序列成本。Kaggle 9h 窗口 probe-scale 可行（默认 2 行/step ×
1500 step × ~6-9s/行 ≈ 5-7.5h，偏紧——**建议首跑 1000 步探针**）。长度桶
批化是文档化的后续优化，不进 v1。

**损失只算 answer 段**：是。prompt 段 CE 会训练模型在浅 prefill 下预测 prompt
自身——部署没有这个目标，且会消耗 bias 容量去修补一个不需要修补的面。
随机切分让模型见到各种 prompt 长度分布（48-400 token 区间覆盖 gsm8k 生产
prompt 分布）。

## 4. 与 train_ctrlgate_cloud.py 的 diff 级修改点

| ctrlgate 组件 | passskip 处理 | 性质 |
|---|---|---|
| `PassBiasBank` [4,12,2,2,2304] | 加 n_cond 维 → [4,12,3,2,2,2304] | 扩展 |
| `GateBiasPatch` counter mod 2 | **原样保留** + `set_cond()` per-step 条件 | 复用+小改 |
| `KVRouter` / `capture_last_kv` | **删除**——last-KV swap 是 ctrlgate 自己的适应通道，不是本任务的面 | 删除 |
| 单前向全序列 CE | 两段式（段P no-grad N-pass + 手术 + 段D grad 全pass answer-only CE） | 替换核心循环 |
| batch padding 全序列 | per-row batch=1 | 替换 |
| `--kv-prob` / `--gate-only` | 删除（无 KV swap） | 删除 |
| `--p1-weight` MoLT 浅层监督 | 删除——pass-1 CE 监督的是"浅 pass 预测质量"，与本任务的部署目标无关；保留会分散 bias 容量 | 删除 |
| `--init-bias-from` | **新增**：ctrlgate artifact 广播进所有 n_cond 槽初始化 | 新增 |
| `--n1-prob/--n2-prob/--prompt-frac-lo/--min-prompt/--min-answer/--surgery-witness` | 新增 | 新增 |
| 优化器/冻结/加载/NF4/witness 风格 | 原样 | 复用 |
| 保存格式 | `cond_pass_bias` + config 含 `n_cond_meaning` | 扩展 |

## 5. 与 ctrlgate v1/v2 的组合兼容性（必须论证项）

两个 bias 作用于**同一 pre-tanh logit**。若朴素叠加（部署时两个 fold 都加），
两者在训练中各自假设对方为零——加性不可独立，interference 无归属。三个选项：

- **A. 统一训练（推荐主路径）**：`--init-bias-from ctrlgate_adapter.pt` 把 v1
  bias 广播进全部 3 个 n_cond 槽作初始化，训练把浅 prefill 槽（n_cond 0/1）从
  v1 点移开，n_cond=2 槽收敛回 v1 附近。**一个 artifact 替代 ctrlgate 覆盖所有
  服务器配置**——N=3 部署行为 ≈ ctrlgate v1（兼容性质检变成训练内生的），
  无叠加问题。代价：artifact 依赖 v1 起点，v2 出来后需重训或继续训练。
- B. 独立训练 + 部署叠加：pre-tanh 加性不独立，只在两 bias 都小（|b|≪1，tanh
  近线性区）时近似成立——无训练期保证，**否决为主路径**，可作对照腿。
- C. 分段使用（passskip bias 只在浅 prefill 服务器用，ctrlgate 只在全 pass
  服务器用）：逻辑干净但放弃 n_cond=2 槽的联合优化，且每台服务器只能选
  一种配置——运营上把"pass 数"变成不可混布的二选一。**作为 fallback**。

选 A。验证协议里必须含 n_cond=2 的回归腿（见 §7），证明替代不劣于 ctrlgate 单用。

## 6. 优化器一致性（论证项）

与 ctrlgate 相同：**AdamW, weight_decay=0**。理由相同且更强：bias 全是 1-D
向量，Muon 的正交化在向量上无对象；hillclimb iter-039 血泪教训——高 pass
深度下小标量/向量 SFT 在默认 WD=0.01 下会被 silently 拉向零掩盖信号。
lr 沿用 3e-3 起步（ctrlgate 同参，probe 可比）。训练动力学预期相似：
zero-init → |bias|max 缓升，witness 行每 50 步报 |bias|max 与
|Δ(n_cond0 vs n_cond2)|max——**后者是本训练独有的反 vacuity 指标**：
若条件化不生效（两行差异恒零），bias 退化成 ctrlgate 复制，训练白费。

## 7. A/B 判决门（预注册，供证伪）

**收益假设（明确写出供证伪）**：
- prefill 成本削减 ~1/3（N=2）到 ~2/3（N=1）——loop core 是 prefill 成本
  主乘数（12/24 层 × 3 pass = 36/48 层执行在 loop core 内）
- 质量损失目标 **< 1pp gsm8k strict**（对照全 pass 基线）

判决门（全部对同一发布候选权重）：
1. **训练健康门**：1000 步内 answer-CE 下降且 |Δ(n0 vs n2)|max > 0.01——
   条件化生效的最低证据。不生效 = vacuous，直接停。
2. **引擎集成质量门**（GPU 排队）：INK_PREFILL_PASSES=N × adapter on/off，
   gsm8k strict n150：
   - 未适配基线预期显著掉分（§1 的病态面）——若**不掉分**，说明零 KV 面
     本就无害，**本训练线整体失去存在理由，负结果记录后退役**（这是预先
     写明的自杀条款）
   - 适配后 N=2 掉分 < 1pp 为 ADOPT，N=1 掉分 < 1pp 为 STRETCH
3. **速度门**：prefill tok/s 提升 ≥ 1.4x（N=2）/ ≥ 2.2x（N=1）——低于此则
   收益假设证伪（pass 数不是预想的成本主乘数）
4. **n_cond=2 回归门**：同 artifact 全 pass 部署 vs ctrlgate v1 单用，
   gsm8k strict 差距 < 0.5pp——证明统一替代成立（§5 选项 A 的验收）
5. **acceptance 副指标**：dspark 接受率不掉超过 2pp（decode 行为变化会
   传导到 draft 对齐——ctrlgate +23.8pp 的增益不能被你吃掉）

## 8. 风险清单（按严重度）

1. **零 KV 面可能比 gate bias 能表达的更深**（最高风险）：gate 只调制 q/k/v/mlp
   输入的混合，不改变 attention 读到的 KV 本身。若质量损伤主要来自 attention
   输出端的直接衰减（而非 controller state 错形），gate bias 天花板可能不够。
   缓解：这正是判决门 2 存在的原因；若天花板不足，退路是 loopgate 线的
   last-KV repair（两线本就共享"prefill pass-skip"解锁目标——SKILL.md L2256
   明确说 loop-gate+last-KV unlocks BOTH，我们是 cheap-first 探针）。
2. **N=1 可能不可救**：pass-0-only prefill 意味着 prompt 从未被任何 message
   通路加工，decode pass-1/2 的消息完全由 decode 自身重建。gap 太大时 N=1
   质量永远不达标，N=2 成为唯一生产档——可接受结局，不是失败。
3. **HF/engine conv 语义偏差**：HF conv 是"全序列可见历史"，engine SWA ring
   有窗口截断；prompt < 512 时差异小，长 prompt 下训练/部署面漂移。
   缓解：seq-len 512 的 probe 规模下影响有限；长上下文是后续校准项。
4. **训练吞吐**：batch=1 行循环使 9h Kaggle 窗口只够 probe-scale（~1000 步
   × 2 行）。若信号方向正确但欠拟合，第二轮加长度桶批化。
5. **v2 依赖漂移**：ctrlgate v2 在 A800 续训中，若 v2 显著优于 v1，
   `--init-bias-from` 应指向 v2 artifact——payload 已参数化，排队时确认。
6. **单调性/相互作用**：passskip 与 INK_DECODE_PASSES（LoopBridge decode 方向）
   是两个正交条件维度，组合部署（浅 prefill + 浅 decode）时 n_cond 语义不完整
   ——v1 只承诺 prefill 方向，组合是后续研究项，不要隐式假设覆盖。

## 9. 排队建议

payload 草案 `research/passskip/train_passskip_cloud.py`，入队序列第三位
（engram → loopgate/ctrlgate → passskip）。首跑参数建议：
`--steps 1000 --batchsize 2 --init-bias-from <ctrlgate_v1_or_v2.pt> --surgery-witness`。
9h 窗口内 1000 步 × 2 行/step 预算约 5-7.5h，留 eval/保存余量。
数据管线直接复用 `build_train_data.py` 产物（plain text 随机切分，
不需要 q/a 结构——v2 可加 gsm8k 风格 qa 切分作消融）。

---

## 附录 A(2026-12-11):Wait-CS 视角的复核 —— 一致性辅助损失的立项评估

**触发**:2612.15632《When Do Two Hops Suffice》全文精读(wave83,SKILL.md 12-11 13:20 条目)。
该文证明 looped 架构深推崩溃的精确机制是 **waiting-state drift**——未执行/等待位置
的表征跨 loop 漂移被污染,即使执行机制本身完好;修复手段是对 waiting 状态加
label-free 一致性目标(且必须 denoising 变体,clean 版在难任务上是假成功)。

**映射到本设计**:prefill 浅 pass 的"跳过段"在 deploy 面是精确零的 KV(§1.1),
在训练复刻面是"从未被 pass-2/3 写入的状态"。从 Wait-CS 视角重新描述本问题:

1. **被跳过的 prompt 段中间表征就是 waiting states**——它们等待的"输入"是
   永远不会到来的 pass-2/3 写入。gate bias 适配的是"如何解读被衰减的上下文",
   但没有任何东西训练这些位置周围的表征**不漂移**——按 Two Hops 的归因,
   这正是组成性失败滋生的位置。
2. **好消息**:本设计与合成链世界有一个关键差别——我们的 waiting 状态是
   **静态确定的零面**,不随 decode 步数演化(decode 每 pass 重写自己的槽位,
   零区只在 prompt 段)。漂移的时间维度(跨 loop 迭代)在 prefill 场景压缩成了
   固定的三轮 prefill 内,远比 2048-hop 链温和。gate bias 很可能足够——
   **但这正是 12-19 实验要回答的,不能预设。**
3. **Wait-CS 类辅助损失的候选构造**(若主实验质量门不达标时的后备臂,
   预登记不开工):
   - 对象位置:浅 prefill 下被跳过写入的 prompt 段位置(pass-2/3 槽位);
   - 目标:这些位置在 pass-1 写出的表征应在后续 pass 保持不变(收缩);
   - denoising 变体:对 hold/wait 状态注入 σ≤0.1 高斯噪声后要求 loop 映射
     收缩回 clean 表征(F_θ(S+ε)→S);
   - 成本:一次额外前向(denoise 副本),训练成本 +30-50%,Kaggle 配额会计
     需重估——**这是不默认开启的理由**。
4. **判据(预登记)**:主实验(gate bias only)若 gsm8k strict 降 <1pp 且 niah
   保留 ≥95% 则 Wait-CS 臂永久关闭;若质量门不达标且失败模式分析显示
   漂移特征(长程依赖错误率不成比例地高、随上下文长度恶化),则 Wait-CS 臂
   升级为第一优先修补方向——**禁止在失败归因完成前直接加项**(防"什么火都
   往上浇"的配方膨胀)。
5. **探针复用**:lla-probe(12-12 点火第三顺位)的 loop/head/layer 三轴谱
   天然包含跨 pass 表征漂移测量面——收割时对照 ρ<1 read-tolerance 框架解读,
   可提前给出 waiting-drift 是否存在的零成本证据。
