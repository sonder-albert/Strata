# loom v7 stage-2 设计文档(2026-12-07,预设计——不写训练代码,接口级伪代码深度)

> 写作时点:v6 六臂实验点火前、判决数据落地前。本文档是 stage-2 的**预设计**,
> 目的是让 v6 判决落地当天就能直接进入实现,而不是重新开设计周期。
> 证据基线:`loom-headattn-preregistration.md`(判决树,下称**预注册 §N**)、
> `crosshead-vertical-attention-scan.md`(wave68,下称**扫描**)、
> `headaxis-wave70-scan.md`(wave70,下称**wave70**)、
> v6 payload `train_loomsidecar_cloud.py` / `run_loom_singleproc.py`(只读引用,下称 **v6 payload**)。
> **幻觉引文清算**:LoFormer(2605.21646)/CARE(2605.20223)经 arXiv 一手核验为错配论文,
> 本文档不含任何对其的引用或归因;相应设计项的文献依据已按 wave70 修正重写。
> 约束:本文档不修改 v6 payload / kernel / watchdog 的任何文件;v7 实现另行开仓。

> **勘误(2026-12-07):文中两处引用"DenseFormer+ 训练不稳教训"的前提不存在**——
> 经 `headattn-topn-recipe-review.md` 对 DenseFormer(2402.02622)全文核查,原文没有
> CLA++/DenseFormer+ 训练不稳的任何记录;实际证据是 Dilated DWA(隔 k=2/4 层)近无损
> (深度轴稀疏化的正面证据)。两处引用按幻觉作废,**但它们支撑的设计决策不受影响**:
> 拉长 warmup、显式排程、两阶段 router 训练的独立依据是 DSA(2512.02556)/NSA(2502.11089)
> 工业配方,在本文 §3.1 修订 R1-R4 中已自足成立。Sparse-free 先验从中性偏负回到中性。

---

## 0. 设计对象一句话

v7 = v6 headattn 系的**可训练写端 + 稀疏路由正规化 + 坍缩防护**版本:
实体注册表结构(loop-pass × layer × head,zero-gated pre-o_proj 注入)不变,
write 端从"随机投影 + 全 detach"升级为"受控训练",router 从裸 STE 升级为
"两阶段 warmup + 探索/逃逸机制",并预核算 Metal 推理税决定部署形态。

---

## 1. 触发条件矩阵(v6 判决组合 → v7 子实验)

判决符号沿用预注册 §二:Δ(arm) = last10(arm) − last10(lora),负值为赢。

| v6 判决组合 | 触发条件(预注册出处) | v7 子实验 | 预算形态 |
|---|---|---|---|
| **A-win + B-sparse-free** | Δ(headattn) 或 Δ(topn) < −0.05,且 \|topn−dense\| ≤ 0.05(预注册 §四行 1) | **全量 v7**:可训练写端扫描(§2)+ router 配方(§3)+ 坍缩防护(§4)+ N 扫描(§6)+ Metal 原型(§8)。部署形态**直接锁定 top-N**(wave70 清单 6:mHC ~2 有效流 2609.05309 + delta-AttnRes 坍缩分析两条独立证据支持自发集中化) | screening + 确认两轮 |
| **A-win + dense-wins** | 同上但 dense 显著优于 topn(预注册 §四行 2) | 同上,**加 N 上扫** {16,32,64} 曲线优先于 {4,8}(预注册 §二规则 B 行 3);scan 优化子课题进 Metal 预核算;部署形态**待 Metal 重估后定** | screening + 确认 + N 曲线轮 |
| **A-parity + B-sparse-free** | −0.05 ≤ Δ ≤ +0.05(预注册 §四行 3) | **DROP 主线**,headattn-topn 作为零成本候选入 backlog,**不投 stage-2 训练预算**。例外见下一行 | 零 |
| **A-parity/A-loss + 坍缩归因** | negative/parity 判决且 diversity 探针满足:effective < ~4 且 top1_share > 0.3(预注册 §七判读规则)或 gate 未开(\|g\|max ≈ 0,预注册 §三-1) | **归因重试一次**:仅开 §3 的 gate-opening schedule + warmup 配方 + §4 防坍缩,写端仍冻结。这是"adapter 未激活"与"机制无效"的判别实验,不是机制重试 | 单轮 2 臂(dense+topn) |
| **A-parity/A-loss + 健康归因** | negative/parity 且 diversity 探针 healthy(effective ≥ 数十量级、分布有选择性) | **干净的机制负面,DROP**,报告归档;随机写端混淆如实记录为限定条件(预注册 §四行 4)。**注意 wave68 修正后的下界表述**:Δ 的置信表述为"随机键下的读端路由下界",因为 Loom ablation(qm 75.4% vs km 90.3%)显示读端动态性比写端关键——阴性时"可训练写端救活"的辩护力度弱半档(扫描末节 3) | 零 |
| **全体 INSUFFICIENT** | 截尾/selftest FAIL(预注册 §四行 5) | 确认轮(500 步)再判,v7 不立项 | 零 |

**矩阵的两条横切规则**:

- FFN 实体扩展(§7)在任何 A-win 组合下都**不默认启用**,仅当 v6 diversity 探针 effective 低于 Michel/Voita 冗余先验的数十量级时触发(wave70 清单 1)。
- 坍缩归因重试若仍 parity → 不再重试,机制判死;这是预注册 §七"重试一次再判死"的直接落地。

---

## 2. 可训练写端设计

### 2.1 核心矛盾与默认配置

v6 的写端是"随机投影 + 全 detach":实体键/值对下游读取是常量,`write_k` 收不到任何梯度
(v6 payload 注释已自述这一随机特征对照语义)。v7 要让键可训练,但**不能默认"键随梯度自由更新"**,理由(wave70 修正版,删除 LoFormer-D 幻觉归因):

1. **STE 渐近偏差风险**(Yin 2019 系批评文献,摘要级):硬选择+STE 在非平凡场景不是渐近成功配方。我们场景的结构性缓解是**实体已算完/已冻结**——dense-softmax 梯度不依赖被选择对象的反向流,梯度失配集中在 router 侧。若写端键自由快更新,等于在 router 已经失配的信号上再叠加一个无约束的移动目标,写-读耦合无任何稳定化机制。
2. **路由自举不稳定的一般形式**:键随路由梯度更新 → 被选多的实体键变得更易被选中(正反馈),而正反馈的制动器只能靠额外设计(归一化、节流、防坍缩)。在缺乏外部安全证据的情况下(LoFormer-D 案例已证伪),默认配置应落在**静态/慢更新端**,用扫描矩阵向快更新方向探索,而非反向。

**默认配置:慢更新 EMA 键;对照臂:键冻结(v6 行为)。**

### 2.2 键更新机制:shadow-EMA 节流(接口级伪代码)

设计选择:`write_k` 接收梯度,但**路由实际使用的键由滞后影子权重算出**,解耦"优化速度"与"键空间漂移速度":

```
bank 新增(非参数 buffer):
    Wk_shadow  : [n_loop, n_heads, head_dim, key_dim]   # write_k 的 EMA 影子,init = write_k init
bank 参数(不变):
    write_k    : 同上形状,接收 commitment-loss 梯度

每步训练结束后(opt.step 之后,eval 边界处统一执行):
    if step % F == 0:                                     # F ∈ {1, 10, 100} 更新频率
        Wk_shadow ← λ · Wk_shadow + (1−λ) · write_k       # λ ∈ {0.9, 0.99, 0.999}

forward 写路径(v6 写路径的唯一改动):
    keys = einsum('bthc,hck->bthk', ao, Wk_shadow[ll])    # 注册用键来自影子权重
    keys = RMSNorm(keys)                                   # §5 吸收项,零成本默认
    registry_keys.append(keys.detach())                    # detach 语义与 v6 完全一致
```

**commitment loss**(预注册 stage-2 输入 4,VQ-VAE 式反向承诺):

```
L_commit = β · mean over S of || k_e(t) − sg(q_{t,h}) ||²

其中:
  S = 本步全部被选 (query, entity) 对(topn 臂:硬选择集;dense 臂:router 质量 > 1/E 阈值的软选择集)
  k_e(t)      = einsum(ao_detached, write_k[ll])   # 非影子、梯度可通 write_k
  sg(q_{t,h}) = 选择该实体的 query 的 detach 副本
  β           = 0.25 起步(VQ-VAE 经典值),确认轮可扫 {0.1, 0.25, 1.0}
```

**关键实现纪律(直接继承 v6 的 OOM/污染教训)**:

- commitment loss 的键**在 checkpointed read block 内重算**,而非沿注册表保留梯度图。
  read block 签名改为 `read_block(x, k_snap_detached, v_snap, slot_idx_snap, rport, rdq, ginj, write_k_bank)`:
  路由打分用 `k_snap_detached`(纯常量,数学与 v6 相同);
  commitment 项在 block 内以 `einsum(v_snap[slot], write_k_bank[slot_owner])` 重算梯度键。
  若沿用"在 checkpoint 外持梯度键",36 个写位点的 [B,T,24,32] fp32 图驻留 ≈ 1.6MB × 36 ≈ **57MB/步(micro-batch 1)**——可承受但无必要,checkpoint 重算把它压回零驻留,与 v6 同一内存纪律。
- loss 汇总:`total = ce + β·L_commit [+ α·L_aux 可选]`;一次 backward 走完整图,无第二次反传。

### 2.3 扫描矩阵与预算

| 臂 | λ | F | 语义 | 先验 |
|---|---|---|---|---|
| frozen-keys(对照) | — | — | v6 行为,write_k 冻结 | 必须存在:一切"可训练写端增益"的参照系 |
| slow(默认) | 0.999 | 100 | 键空间近似静态,写端仅慢漂移 | 默认配置(§2.1 理由) |
| mid | 0.99 | 10 | 折中 | 扫描点 |
| fast | 0.9 | 1 | 接近自由更新 | 风险上限探针 |

全矩阵是 3×3=9 点;screening 轮(150 步/臂)预算下建议**自适应分批**:
第一批 4 点(frozen + 对角线 slow/mid/fast)定方向,第二批按第一批结果加密邻居点。
完整 9 点只在第一批显示频率与系数有交互效应时才跑满。
判决口径与 v6 相同(Δ vs frozen-keys 对照,0.05 nats)。

---

## 3. router 训练配方

### 3.1 两阶段 warmup + gate 开放排程(接口级伪代码)

> **wave73 修订(2026-12-07,v6 数据落地前;依据 `wave73-dsa-recipe-deepdive.md` 的 DSA/NSA/ST-MoE PDF 逐句核验,R1–R9 全表在该文档 §5)**
> 本节及以下 §3.2/§4 按修订后版本执行;被替换的原表述保留在注释行内以便追溯。
> 修订要点:(1) warmup 期**存在** dense 参照——router 自己的 dense softmax 分布,detach 后即可作 KL target,原稿"不存在独立 dense 参照"的注释错误;(2) DSA/NSA/MoD 三家工业级硬选择系统全部刻意绕开裸 STE,我们的 phase-2 必须加 selected-set KL,纯 STE 降级为对照臂;(3) Gumbel 噪声 σg0 从 0.5 砍到 0.1(ST-MoE §3.2:jitter 噪声降质量);(4) router 学习率分两阶段(warmup 1e-3 级 → joint 期降约两个数量级,DSA 10⁻³→7.3×10⁻⁶ 直译)。

**为什么是显式排程而不是依赖梯度自发**:预注册 stage-2 输入 8(delta-AttnRes/MHAR 先例)+ DenseFormer+ 教训(硬稀疏模块训练不稳、必须拉长 warmup,扫描注 3)+ 一个 v6 已暴露的结构性死锁——**router 的 task 梯度穿过 gate_inject,gate=0 时 router 无信号;gate 的 escape 又依赖随机梯度噪声**。显式排程把 escape 从噪声中解耦:

```
超参(确认轮可调,默认值带依据):
  W   = 200  # warmup 步数(修订 R1:原稿 50;DSA warmup 1000 步量级,我们数据量小取 200,
             # 确认轮扫 {50,200,500})
  G   = 20   # gate 开放 ramp 步数,W 的前段内完成
  τ0  = 2.0  # 初始 softmax 温度(探索)
  σg0 = 0.1  # Gumbel 噪声初始强度(修订 R3:原稿 0.5;ST-MoE §3.2 证据 jitter 降质量,
             # DSA/NSA 完全无噪声——探索靠温度退火而非噪声)
  lr_router_warmup = 1e-3   # 修订 R4(原稿未分阶段)
  lr_router_joint  = 1e-5   # 联合期降约两个数量级(DSA 7.3e-6 直译量级)

λ_open(t)  = clamp(t / G, 0, 1)            # gate 开放系数
τ(t)       = τ0 → 1.0 线性退火 over warmup
σg(t)      = σg0,    t < W                 # warmup 期探索噪声
           = 0,        t ≥ W               # 联合训练期衰减至零(wave70 清单 3)

注入(read block 输出处):
  attn_output += λ_open(t) · gate_inject · rd
  # t=0 时 λ=0:bitwise 不变性保持,selftest 语义不变(预注册 §三 selftest 纪律)

Phase 1(t < W,dense warmup):
  前向恒为 dense softmax(无硬选择),温度 τ(t),logits 加 Gumbel 噪声 σg(t)
  router 经 λ_open 已开的注入路径接收 task 梯度
  # 修订 R1(替换原"无 KL"注释):warmup 期 dense 参照天然存在——router 的 dense
  # softmax 分布本身。此阶段 router 吃 task 梯度即等价于 DSA warmup 的 dense-align;
  # 不需要显式 KL 项,dense 前向 + task loss 就是参照系本身

Phase 2(t ≥ W,联合训练):
  topn 臂切硬选择 + STE(公式与 v6 相同:w = sparse.detach() − dense.detach() + dense)
  σg = 0,τ = 1,λ_open = 1
  # 修订 R2(新增,核心件):router 另吃 selected-set KL——
  #   L_idx = D_KL( sg[p_dense] ‖ p_router )   只在 top-16 选中集上重归一化后计算
  # target 为同一前向中 dense softmax 在选中集上的限制分布(detach);
  # router 输入 detach,router 只吃 KL 不吃 task loss(DSA Eq.4 直译:
  # 防止 task 梯度把 router 拖向任务相关但选择质量退化的方向)。
  # STE 降级为 write 端辅助通路,不再是 router 的主梯度来源。
  # **必须增设对照臂 topn-pure-ste(无 KL,预算形态:与主臂同 screening 轮,
  # 每判决组合下 arm 数 +1)**:Yin et al. 2019(1903.05662)的
  # 渐近偏差批评在"冻结实体+STE"设定下无文献误差界,该对照臂是判别
  # "KL 必要"vs"STE 够用"的唯一实验证据,缺失则 negative 结果无法归因。
```

与 zero-gated 注入的交互顺序:**λ_open 排程在外,gate_inject 训练在内**——λ_open 是 loss 无关的确定性系数(不参与 autograd),gate_inject 仍是自由参数。λ_open 完成 ramp 后机制退化为 v6 形态 + 已预热的 router,因此 warmup 不改变机制的稳态语义,只改变到达稳态的路径。

### 3.2 load-balancing aux loss:降级为可选小系数正则

> **wave73 修订 R5:本节整条 aux loss 方案作废替换。** aux-loss-free bias 更新(DeepSeek 2408.15664 Algorithm 1 + 2412.19437 Eq.16)取代 Switch 式 `L_aux` 成为唯一二线防坍缩手段;α=0.01 的启用路径删除。理由:两家 DeepSeek 工业系统均在 aux loss 与质量间测得负相关并转向无 aux 设计;偏差项只进 top-N 选择、不进加权值,因此不污染实体检索的内容寻址语义。

**修订后方案:bias 更新(二线,温度重启无效时启用)**

```
每实体维护标量偏置 b_i(只加进 router logits 用于 top-N 选择,不进入加权权重——
选择受偏置影响,读取权重仍是纯净的内容相似度)
eval 边界更新:
  e_i = 实体 i 被选频率 − 均值频率(超载为正)
  b_i −= u · sign(e_i)      # u = 1e-3(2412.19437 γ=0.001 直译)
  # sign 版而非比例版:避免频率噪声直接放大成 logits 抖动
监控量 MaxVio = max_i(被选频率)/(均值频率) 作为触发与复原依据(§4)
```

~~原稿(作废,留档):预注册输入 2 原样写入 `L_aux = N·Σf_i·P_i`(Fedus 2022)……~~
原论证中仍成立的部分保留:实体检索语境下实体无容量约束,均匀化压力与深度轴路由自发集中化证据反向拉扯——这正是 aux-loss-free(只压极端不均,不强迫均匀)比 Switch aux(目标即均匀)更适配本场景的机理原因。

## [留档] 原 §3.2 全文

预注册输入 2 原样写入 `L_aux = N·Σf_i·P_i`(Fedus 2022);wave70 修正(wave70 Q3,证据:MoD 深度轴硬路由无 aux loss 也训稳,router 为标量打分+容量约束):

- MoE 里 aux loss 服务**专家算力均衡**;实体检索语境下**实体无容量约束**(被多选不耗额外资源),aux loss 的职能只剩防坍缩——与熵监控职能重叠;
- 且均匀化压力与"深度轴路由自发集中化"证据(mHC ~2 有效流 2609.05309 已核验 + delta-AttnRes 坍缩分析全文)**反向拉扯**——routing 本来就该集中,强迫均匀是在训一个错误的目标。

**落地:`α·L_aux` 默认关闭(α=0),仅在熵监控报警(§4)且温度重启无效时作为二线手段以 α=0.01 级小系数启用。** 防坍缩的一线组合是 §3.3。

### 3.3 坍缩逃逸:温度重启机制(新增设计项)

STE 锁死的因果链(wave70 Q3):router 过自信 → 选择分布熵坍缩 → STE 对未选实体的梯度恒为零 → 无法逃逸。检测已有(熵监控),缺逃逸。设计:

```
监控量(每 eval 边界计算,见 §4):
  H̄ = 全部 read site 的 router 熵均值(自然对数,归一化到 [0,1]:除以 log E)

触发器(训练循环内,eval 边界处判断):
  if H̄ < 0.15 持续 2 个连续 eval 边界 且 step ≥ W:
      τ ← τ0        # 温度重置回探索值
      σg ← σg0 / 2  # 半强度噪声
      退火重启:τ 在接下来 W/2 步内重新退火到 1.0
      restart_count += 1
  硬上限 restart_count ≤ 3;第 4 次触发不再重启,标记 arm 为
  [collapse-resistant-fail] 并输出日志——该臂判决时按"STE 失配归因"解读(预注册 §三-3)
```

温度重启只作用于 router softmax,不影响 gate 与注入幅度——逃逸的是**选择分布**,不是 adapter 的激活度。上限 3 次的理由:再多的重启说明集中化不是局部陷阱而是 loss 面形状,继续扰动是在和任务梯度打架。

---

## 4. 坍缩防护与监控埋点

> **wave73 修订 R7(监控增强)**:在既有熵监控之外增加两项——
> (1) **MaxVio**(被选频率最大值/均值,Loss-Free Balancing 2408.15664 §4.1 的量),bias 更新(§3.2 修订版)的触发与复原依据;
> (2) **per-token 选中实体的 pass 分布直方图**(pass-1/2/3 实体各占多少)——这是"深度/pass 轴路由自发集中化"是否在我们架构上复现的采集口,mHC ~2 有效流先例(2609.05309)的对应证据;若集中化出现,它同时是部署形态(减小 N/裁剪实体表)的输入。

> **wave73 修订 R8(判决解读必备引证)**:**2607.14427 是 looped 架构上学习型 per-token 路由的已发表失败先例**,任何 v7 negative 判决的解读节必须引用并对照——若我们的失败模式与其同型(路由未激活/退化),说明这是 looped 架构的系统性难点而非我们实现缺陷;若 bias/KL 改造后仍 negative 且模式同型,顺承证据链闭合,机制应降级而非再加补丁。

> **wave73 修订 R9(新颖性措辞纪律)**:对外写作(报告/HF/论文)的新颖性 claim 必须三轴同现——"cross-(layer, pass, head) exact-entity retrieval with hard top-N selection"。单独说 "depth-axis routing" 或 "cross-layer reuse" 均已被占:MoDA(2603.15619)占了跨层 depth attention 概念(稠密无路由),MLI(2611.03768)占了跨层复用 top-k 选择(推理期、无学习——注意 MLI 的冗余性实测同时是我们动机的强佐证,引用时应双面使用)。

### 4.1 训练期不变量

| 措施 | 落地 | 证据来源 |
|---|---|---|
| 键 RMSNorm 化 | `keys = RMSNorm(keys)` 在注册前(dense 与 topn 一致);**打分 logits 尺度由此固定**,温度 τ 的语义跨臂可比 | delta-AttnRes 全文配方(wave70 清单 2/9),零成本默认 |
| 值不归一化 | 值保留 head 输出原貌(v6 行为),幅度信息是实体内容的一部分 | v6 语义继承 |
| pass-index embedding | §5.2,单独消融开关 | 预注册输入 6;wave70 Q4:无外部先例,举证责任在我们自己 |
| 死实体处理 | **不做训练期抖动重置**,见 4.2 的否决理由 | — |

### 4.2 死实体抖动重置:否决,改为监控-only

预注册输入 3 的"死实体抖动重置"针对静态槽位键(VQ 码本语义)。v7 的键是**内容派生**的(ao 的投影),"重置一个实体的键"没有槽位可写——除非引入静态键,那是另一个机制(§2 已否决为默认)。且"死实体"在内容派生键下多半不是键坏了,而是**该实体内容对任何 query 都无信息**——这是数据,不是故障。落地:diversity 探针继续记录死实体比例作为判读证据(对照 Michel/Voita 冗余先验,扫描约束 5),训练过程不干预。

### 4.3 监控埋点清单(全部在 checkpointed read block 之外)

**v6 已发现的陷阱**(v6 payload 注释):计数器若放进 checkpoint 块,backward 重算会 double-count。v7 的纪律更严:**训练 forward 完全无计数**,全部监控走独立的 no_grad monitor pass:

```
每 eval 边界(eval_every 步)执行一次:
  with torch.no_grad():
      patch.probe_enabled = True          # 复用 v6 探针通道(它在 no_grad 下才计数)
      forward(固定 monitor batch,前 3 个样本,与 v6 diversity probe 同纪律)
      patch.probe_enabled = False

采集计数器(全部在 read block 外的聚合逻辑里读取):
  1. sel_count[ll]        # 沿用 v6:topn 硬选择频次 / dense 质量加权频次
  2. router 熵均值 H̄      # §3.3 触发器输入(训练期必需,这是它唯一的采集通道)
  3. mean pairwise cosine of keys   # 每 site 的注册键两两余弦均值,坍缩指标
  4. effective rank of keys         # 键矩阵谱熵指数,坍缩指标
  5. 跨 pass 同位实体对 mean cosine # 【新增,wave70 清单 5】:同 (layer,head) 不同 pass
                                    # 的实体键余弦——looped 注册表特有的对比度稀释风险,
                                    # delta-AttnRes §4.1 因果链(累积态冗余→键低对比→
                                    # softmax 近均匀)在 pass 维的转译
  6. dead fraction        # 从不进任何 head top-N / 质量阈值以下的实体比例
```

成本:每 eval 边界 +3 次 forward,与 v6 探针同量级(v6 预算已验证可承受)。
输出格式沿用 `[diversity]` 行并扩展字段,解析器规则随 v7 实现另行登记——**预注册 §七-2 的判读规则不变**(effective < ~4 且 top1_share > 0.3 = 坍缩归因)。

---

## 5. 实体定义:delta-form 与 pass-index embedding

### 5.1 delta-form:v6 已是,设计项删除

wave70 Q4(delta-AttnRes 2605.18855 全文精读,已核验为真):残差结构下 **sublayer 输出本身就是 delta**(vᵢ = h_{i+1} − hᵢ 恰等于 sublayer 输出)。head attention 输出 o_i 是不含累积流的 sublayer 增量——**v6 的实体定义已经是 delta-form**,原设计的 `head_output − per-layer-mean` 改造**删除**(减均值反而丢掉实体幅度信息,且无文献依据)。

从 delta-AttnRes 全文真正吸收的两条:

1. **键一律 RMSNorm 化再打分**(§4.1 已落地,零成本);
2. **additive + zero-init 转换的独立验证先例**:对比度 max 0.2→0.6(1.8×)、replacement 式转换有约 2000 步恢复尖峰而 additive+zero-init 无扰动——v6/v7 的 zero-gated post-hoc 形态与之同构,写作时直接引用(wave70 清单 9)。

### 5.2 pass-index embedding 加入实体键(接口级伪代码)

动机(预注册输入 6):同层跨 pass 实体训练初期近乎重复,pass 嵌入让 router 先学 pass 级偏好再学 head 级。wave70 Q4:**无外部先例,单独消融**。

```
bank 新增参数:
    pass_emb : [NUM_PASSES, key_dim]   # 3 × 32 = 96 个参数/全模型(所有层共享一份)
                                       # 参数量变化:+96,相对 bank 总量(~3.5M)可忽略

forward 写路径:
    keys = RMSNorm(einsum(ao, Wk_shadow[ll])) + pass_emb[pass_idx]
    # 顺序:先 RMSNorm 内容键,再加 pass 嵌入——嵌入幅度不被内容键的归一化吞掉
    # pass_idx 由 v6 已有的 pass_counter 机制供给(物理层 LOOP_START 触发计数)

打分不变:logits = q · keys / sqrt(kd)
```

消融开关 `--no-pass-emb`(零填充 pass_emb,等价移除),确认轮必跑开/关两臂——举证责任在我们自己(wave70 清单 7)。

---

## 6. N 扫描 {4,8,16,32} 成本/收益矩阵(batch-1 decode 字节账)

### 6.1 实体规模常数

注册表上限 E_max = 12 层 × 3 pass × 24 head = **864 实体/序列**,随深度增长,
read site 平均可见实体数 ≈ 420(按三角增长估算)。实体键 [key_dim=32]、值 [head_dim=128]。

### 6.2 单 token 字节账(全部 traffic 按 fp16/bf16 计;batch-1、每 token 36 个 read site)

| 项 | dense (Ē≈420) | top-16 | top-4 | 备注 |
|---|---|---|---|---|
| 键打分读 K | 420×32×2B×24h×36 ≈ **23MB** | 同左(打分须扫全键) | 同左 | L2 缓存命中后可低至 ~1MB(键总足尺仅 864×32×2B=55KB,全模型驻留 L2 可行);**保守取不复用** |
| 值读 V(非融合 per-head gather) | 420×128×2B×24×36 ≈ **92MB** | 16×128×2B×24×36 ≈ **3.5MB** | 0.9MB | dense 若融合 kernel(跨 head 共享 V 行读取)可降到 420×128×2B×36≈3.9MB,但 fusion 本身是工程量;**保守账用非融合** |
| 值读 V(融合 kernel) | ≈ 3.9MB | 1–3.5MB(取决于跨 head 选择重叠度) | ≈0.4–0.9MB | 融合对 dense 收益大、对 sparse 收益小(并集近似满 16 行) |
| FLOPs(打分+加权) | ≈ 95M MAC/token | ≈ 30M MAC | ≈ 25M MAC | batch-1 decode 是带宽绑定,FLOPs 不是约束 |

对照基线:M1 Max 单 token 权重流量 ~2.1–2.8GB(SKILL.md 流量模型),verify marginal ~15ms/row。

| 形态 | 增量流量/token | 占基线流量比 | 直观判决 |
|---|---|---|---|
| dense 非融合 | ~92–115MB | **3.3–5.5%** | 不可接受为默认部署形态 |
| dense 融合 | ~5–25MB | 0.2–1.2% | 工程量换免税,待 Metal 实测 |
| top-16 | ~4–27MB(取下限还是上限取决于键打分是否吃 L2) | **0.15–1.3%** | 候选部署形态 |
| top-4 | ~1–24MB | 0.05–1.2% | 与 top-16 差距主要在键打分,V 已不是大头 |

**矩阵结论(设计阶段先验,待 §8 实测修正)**:

- 字节账的支配项**不是 V gather,是键打分的 24-head 扇出**。N 从 16 降到 4 对流量几乎无感(省的是 3.5MB→0.9MB 的 V),除非 N=4 带来训练增益,否则**部署侧没有动力推到 4**;
- N 扫描的真正价值在**训练侧**(预注册输入 7,mHC 证据:N=16 可能已超过模型实际利用量):若 N=8 甚至 N=4 与 16 parity,说明实体有效多样性低,直接喂给 diversity 归因;
- dense 的 O(E) scan 非融合形态在 decode 是 92MB/token 级显式税——**这就是规则 B "sparse-free" 为什么值钱**:sparse 把部署税压进噪声层。

### 6.3 扫描设计

`--topn {4,8,16,32}` 四臂,topn 路径其余配置完全同一(同 warmup、同 EMA 默认、同 seed 纪律)。dense-wins 出口时加 64(预注册 §二规则 B 行 3)。收益口径:Δ vs lora(0.05 nats)+ 臂间互差;成本口径:§6.2 字节账 + §8 实测。

---

## 7. FFN 实体扩展(可选 arm `headattn-ffn`,条件触发)

**文献状态(wave70 Q1,已确认)**:delta-AttnRes 全文证明 attention 输出与 MLP 输出**占据不同子空间**、各自作为独立路由源且联合路由可训——扩展有托底;先例全部是稠密静态混合,无一例内容可寻址检索,**新颖性零威胁**。

**触发条件(wave70 清单 1)**:仅当 v6 diversity 探针显示 attention-only 实体多样性不足——effective entities 低于 Michel/Voita 冗余先验的数十量级——时启用。attention 实体多样性足够则不扩展(省推理税)。

### 7.1 接口级设计(含参数量推导的取舍链)

```
注册内容:每层 FFN sublayer 输出整块。否决两个候选:
  (a) 切成 per-head 大小 chunk 注册——FFN 无 head 结构,切块无文献依据且稀释信号;
      delta-AttnRes 以整 sublayer 输出为单源。
  (b) 值注册全维 2304 原貌 + per-head 读出投影 readout[ll,h][2304→128]
      ——参数量 12×24×2304×128 ≈ 84.9M,直接否决。
落地设计:值在注册时经共享低秩投影压到 128,键用全维投影:
    ffn_write_v_shared : [d_hid, 128]        # 所有层共用一份,294K 参数
    ffn_write_k        : [n_loop, d_hid, key_dim]   # 12×2304×32 ≈ 884K 参数
    键同样 RMSNorm + pass_emb(pass 语义对 FFN 实体一致)
参数量合计 ≈ 1.2M,对比 attention-only bank ~3.5M。
实体数增长:FFN 实体 per-(layer,pass) 各 1 个 = 12×3 = 36,
  E_max 864 → 900(+4.2%)——实体数增长很小,
  但压缩失真是真实代价:由"条件触发的探索臂"豁免,增益显著再回头看保真度。
读取路径:与 attention 实体完全同构——同一注册表、同一 softmax、同一注入。
```

**与 Loom FFNM 支路的区别(写作划界用)**:Loom 的 FFNM 是**独立支路**——专设一个 FFN 网络把产物写入矩阵记忆,主 FFN 输出只回残差流,两者是不同的向量;v7-ffn 注册的是**主 FFN 的真实输出本身**作为实体,无支路、无额外计算,只是投影注册。介质也不同:精确实体 vs dk 压缩槽。

### 7.2 成本警示

FFN 实体值若保真(2304 宽)则单实体 V 流量是 attention 实体的 18 倍,§6.2 字节账全线恶化——这是低秩投影方案的深层理由,也是"不默认启用"的成本依据。

---

## 8. Metal 推理成本预核算与 GO/NO-GO 门槛

### 8.1 预核算方法(三步,实测前不可进部署决策)

```
Step 1 静态字节账:§6.2 已完成——top-16 增量流量 0.15–1.3% 基线,dense 非融合 3.3–5.5%。
Step 2 微基准:在 strata-inkling-metal bench CLI 外挂独立 micro-bench(不进 engine):
  kernel A:fp16 键打分 GEMV 扇出  [24h × 864e × 32kd]  单线程组/head 或合并 dispatch
  kernel B:top-16 索引 gather + 加权和  [24h × 16 × 128]
  测 μs/dispatch 与 μs/token(×36 site 折算),对照 dispatch-boundary 气泡基线
  (~45% 空闲,SKILL.md 流量模型——小型 GEMV 在气泡期可搭便车,实际税可能低于带宽账)
Step 3 端到端:mock 注入(随机实体注册表)跑 100 token decode,对比 tok/s。
```

**结构化优势(预注册 §二规则 D)**:实体注册表足尺 O(深度) ≈ 864×(32+128)×2B ≈ **276KB/序列(fp16)**,全模型可驻留固定显存区,**与上下文长度 T 无关**;sidecar/headcar 矩阵记忆 M ∝ T 字节税(生产长上下文下每 token 150KB 级,36 read site 全量重读 ~5.3MB/token)随上下文线性恶化。上下文越长,headattn 系相对矩阵记忆族的部署优势越大——这是判决时"先扣字节税再比较"纪律(预注册 §五)的量化基础。

### 8.2 GO/NO-GO 门槛(预注册 §二规则 D 的落地)

```
训练增益换算 tok/s 收益的两条合法路径:
  路径 a(pass 削减):looped 模型特有——若 v7 adapter 的 nats 增益 ≥ pass-3→pass-2
     的质量差,则省一个 pass ≈ 直接 1.5× tok/s。需要 pass-ablation 数据支撑,
     确认轮加测(pass=2 的 base loss 参照)。
  路径 b(同 pass 纯质量):nats 增益不变现 tok/s,此时部署税必须接近零才 GO。

GO     :实测税 < 2% tok/s(约 640μs/token @ 32ms 基线),或路径 a 成立。
BACKLOG:税 2–5% 且无路径 a 证据——增益换算收益 < 部署税,降级 backlog(规则 D 原文)。
NO-GO  :税 > 5%(dense 非融合的静态账已在此区)——除非 dense 融合工程化,
         dense 形态不进部署讨论。
```

---

## 9. smoke/selftest 扩展清单

v6 三项(零初始化不变性——噪声地板 4× 容差;扰动敏感性;梯度可达)全部保留。v7 新增:

| # | 测试 | 通过判据 | 针对的失效模式 |
|---|---|---|---|
| S4 | **EMA 更新正确性** | 单步人造梯度后:`Wk_shadow` 不动(F 未整除);第 F 步后 shadow 严格等于 λ·old+(1−λ)·write_k(全张量 allclose,fp32 精确);frozen 对照臂 shadow 恒等于 init | EMA 实现错序(opt.step 前更新)、频率 off-by-one |
| S5 | **STE 梯度流** | topn 臂:硬选择 mask 下,被选实体 w 的前向值等于稀疏 softmax 值(逐元素);同时 `grad(router logits)` 在**未选**实体位置 \|g\| > 0(STE 语义核心) | STE 公式写反(detach 错对象)、mask 广播错 |
| S6 | **checkpoint 重算与 EMA/buffer 交互** | 同一输入两次 forward(中间穿插一次 backward 触发重算),注册表快照内容 bitwise 一致;EMA buffer 在 backward 前后数值不变(buffer 不参与 autograd 的证明);monitor 计数在训练步中恒为零(训练 forward 无计数的证明) | v6 已修复的 live-list 重算污染在 v7 新 buffer 下复发;计数 double-count(§4.3 纪律) |
| S7 | **commitment loss 梯度隔离** | 人造 loss 只用 L_commit(ce 项置零)反传后:`write_k` 有梯度,`read_q`/gate 无梯度——commitment 项不直接驱动 router | sg() 遗漏导致 query 被拉向键,路由自举正反馈失控 |
| S8 | **gate schedule 不变性** | t=0(λ_open=0)时 patched vs unpatched 沿用 v6 噪声地板判据;t=G 后 λ_open≡1 且不再变化(排程终结证明);eval 模式下 σg 恒为零(确定性证明) | 排程泄漏到 eval、ramp 永不完成 |
| S9 | **温度重启触发器** | 人造低熵 router(权重手工放大)跑 monitor,H̄ 读数 < 阈值;连续 2 边界后 restart_count=1 且 τ 重置;restart_count 达 3 后第 4 次不再触发 | §3.3 逃逸机制死代码化 |

执行纪律与 v6 相同:每 arm-kind 一次 admission gate,FAIL 即 abort(预注册 §三 selftest 行)。

---

## 10. 训练管线接口

### 10.1 T4 16GB 显存预算

v6 基线:checkpointed read block 已解决 ~250MB×36 sites 的 autograd 驻留(v6 payload 注释);micro-batch 化(LOOM_MICRO_BATCH 默认 1)+ chunked softcap CE 已落地。v7 增量:

| 增量项 | 显存估算 | 处置 |
|---|---|---|
| Wk_shadow buffer | 12×24×128×32×4B = **4.7MB** | 常驻,忽略 |
| pass_emb / 新参数 | <100KB | 忽略 |
| commitment 键梯度图 | checkpoint 内重算:**~0 驻留**(重算代价 ~3–5% 步时);若外置 57MB/步 | **默认 checkpoint 内重算**(§2.2) |
| monitor pass | no_grad,+3 次 forward 激活瞬峰(非驻留) | 与 v6 探针同量级,已验证 |
| Gumbel/温度噪声 | 逐元素,无额外驻留张量 | 忽略 |

结论:v7 显存增量在 **10MB 级**(不计 monitor 瞬峰),T4 headroom 不受威胁;步时增量主要来自 commitment 重算(3–5%)与 monitor pass(eval 边界摊销 ~2%),v6 的配额预算结构不需要重排。

### 10.2 crash-resume journal 兼容

v6 journal(run_loom_singleproc.py)已存 bank + opt_states + rng_state + step。v7 必须**全存**的增量:

```
ckpt 新增字段:
  'Wk_shadow'   : EMA 影子权重(不进 bank.state_dict——它不是参数,须显式序列化)
  'sched_state' : {restart_count, τ_current_phase}
                  # λ_open/τ/σg 的主体是 step 的确定函数,存 step 即可重建;
                  # restart_count 是 stateful 的(依赖历史 H̄),必须显式存
  'probe_accum' : monitor 计数器(可选——丢失只影响曲线连续性,不影响训练数学)
恢复语义:与 v6 相同——journaled loss 行重放 + 断点步续训,样本流/优化器态逐位恢复。
```

**纪律:journal 格式向后兼容——v7 loader 读旧 checkpoint 时缺省字段按 init 重建(等价于该臂从头训,可接受);v6 文件一律只读。**

### 10.3 优化器(用户 standing order)

`split_optimizers` 不变:矩阵 → SparrowND,向量/增益 → AdamW。
v7 新参数的分类:`write_k`/`ffn_write_k`/`read_q` 等投影矩阵 → SparrowND;
`gate_inject` → AdamW;**`pass_emb` 显式路由到 AdamW**——Embedding 类参数没有矩阵
语义,SparrowND 正交化不适用,以 named_parameters 名称匹配显式路由,不靠 ndim 猜测。
**EMA 影子权重不进优化器**(它是 buffer,不是参数);frozen-keys 对照臂的 write_k
`requires_grad_(False)`,与 v6 sidecar-static 的冻结纪律同型。

### 10.4 不变式继承清单(实现时逐条核对)

- 样本序跨臂一致:每臂 `np.random.default_rng(0)` + torch reseed(v6 纪律);
- patch 装卸:`close()` + gc + empty_cache,臂间零污染;
- selftest 先行,FAIL 不烧训练配额;
- `[diversity]` 行格式向后兼容(v7 扩展字段追加在行尾,不改动已有字段序);
- watchdog/配额纪律:v7 实现仓与 v6 payload 物理分离,点火前快照重建纪律沿用。

---

## 附:设计决策 → 证据来源对照表

| 决策 | 来源 |
|---|---|
| 触发矩阵各行 | 预注册 §四行动映射 + §七判读规则,逐行直译 |
| EMA×频率扫描保留、删除 LoFormer 归因 | wave70 结论 1/Q5 + 清单 4 |
| 静态/慢更新键默认 | wave70 Q3(STE 批评文献渐近偏差 + 实体已冻结场景的失配集中分析) |
| commitment loss β=0.25 起步、限于被选 (q,k) 对 | 预注册输入 4(VQ-VAE 式) |
| 两阶段 warmup,KL 语义落地为 dense 前向预热 | 预注册输入 1(DSA/NSA 直译)+ DenseFormer+ warmup 教训(扫描注 3) |
| λ_open 显式排程 | 预注册输入 8 + §3.1 死锁分析 |
| aux loss 降级为可选小系数 | wave70 清单 3(MoD 无 aux loss 先例 + 自发集中化反向拉扯) |
| 温度重启逃逸机制 | wave70 Q3 新增配方级输入(STE 锁死因果链) |
| 键 RMSNorm 默认 | wave70 清单 2(delta-AttnRes 全文) |
| delta-form 减均值设计删除 | wave70 Q4(v6 实体已是 delta) |
| pass-index embedding 保留 + 单独消融 | 预注册输入 6 + wave70 Q4(零先例) |
| 死实体抖动重置否决 | §4.2(内容派生键下无槽位语义) |
| 跨 pass 同位实体 cosine 监控 | wave70 清单 5 |
| N 扫描 {4,8,16,32} + dense-wins 加 64 | 预注册输入 7 + §二规则 B |
| FFN 扩展条件触发 + 低秩值投影 | wave70 清单 1/Q1(delta-AttnRes 子空间证据) |
| Metal GO/NO-GO 2%/5% 门槛 | 预注册 §二规则 D(部署税修正)的量化落地 |
| 优化器 SparrowND+AdamW 与 pass_emb 路由 | 用户 standing order + v6 split_optimizers 纪律 |
