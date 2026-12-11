# noloop 权重手术方法解剖与 sq10repack 适配评估

日期：2026-12-03。范围：`raspy135/Inkling-2-Mini-Unbound-noloop` 的手术方法学、
与 SQ10/sq10repack 权重栈的可移植性判决、与既有 ctrlgate/DSA/复读治理路线的优先级关系。
本笔记为只读调研产出；证据分四级标注：**[HF]**=官方模型卡（当前 main=v2）、
**[X]**=作者 X 帖子、**[实测]**=本项目权重/引擎级实测、**[推断]**=分析性结论。

---

## 判决摘要

**可移植 —— v1 编辑已在生产 SQ10 栈实测存活并已被采纳为生产基线；但"直接复用"的
正确含义是把 bf16 权重差量移植进打包流水线，而不是对 sq10repack 成品文件做在量编辑。**

一句话理由：noloop v1 是 merge 进 24 层 × 5 族共 120 个共享 attention 矩阵的
rank-8 LoRA 行为编辑（copy-survival hinge + KL 锚定，非 SVD/非方向擦除），编辑幅度
|ΔW|/|W|≈0.5% 在 Q8_ROW 量化噪声下行为存活（MMLU 79.0%/noparse 11.0%、GSM8K strict
86.7%，预注册门全过）；v2 则额外编辑了模型卡未公开的 7 层专家权重，完整复用 v2
必须走 direct-merge 路线而非 attention-only 差量移植。

---

## 证据

### E1. 公开手术方法：有模型卡，无公开训练代码

- **[HF]** `https://huggingface.co/raspy135/Inkling-2-Mini-Unbound-noloop` 的模型卡
  （本地快照 `research/wave40-sources/raspy135_Inkling-2-Mini-Unbound-noloop-readme.md`、
  `wave46-sources/noloop-readme.md`）完整公开了配方级信息：rank-8 LoRA（α=16，v1 4.37M /
  v2 4.00M 可训练参数）、目标矩阵清单、cycle-survival 损失语义、merge 方式。
- **[HF]** refs 查询确认：`v1` tag = `31faecb1`，`main` = `ba67af6b57`（"Update to v2
  anti-loop checkpoint"，2026-11-30 19:42 UTC）。**注意时序陷阱：v2 比本项目首次下载
  v1 晚约 6 小时发布**——早期管线一度全在 v1 上运行（[实测] PIPELINE-STATE.md
  2026-12-02 delta 2）。
- **[实测]** 作者 GitHub 只有推理引擎 `raspy135/SmallTide`（Rust，NVFP4/MXFP8 自适应
  专家加载）和 `tideLM`；**没有任何公开训练仓库、训练数据或评估脚本**。
  `https://api.github.com/users/raspy135/repos` 全列表核实（2026-12-03）。
- **[X]** 作者 X 帖子存在（https://x.com/realasrpy/status/1995497226261741908、
  /1995547326665953594 等，见其宣传串），内容是模型卡结论的复述+基准截图，
  **无超出模型卡的技术细节**。

### E2. "120 个矩阵"的确切构成：24 层 × 5 族，不按 pass 计

- **[HF v1 卡]** 120 = 24 层 × 5 族：`wq_du / wk_dv / wv_dv / wo_ud / gate_attn`，
  L0..L23 全部。对应 HF 模块路径 `self_attn.{q,k,v}_proj.linear`、
  `o_proj.linear`、`o_proj.gate_proj`（[实测] train_cyclesurv_cloud.py 映射表一致）。
- **[实测]** diff-extract 逐字节扫描（unbound↔noloop v1，1244 张量全量对比）确认：
  差异**精确等于这 120 张量，一张不多一张不少**；|ΔE|/|W| 均值 0.0050，与模型卡逐字吻合。
  证据：`research/diff-extract/delta_report.md` + `byte_scan.json`。
- **关键几何事实**（[实测]+[推断]）：是 24 层 × 5，不是 24 层 × 2 pass × ?——
  Inkling 的 loop core 12 层在 3 次 pass 间**共享同一份物理权重**，一个矩阵服务全部
  48 次层访。编辑按物理矩阵计，不按 pass 计；pass 间行为差异由 loop controllers /
  message gates 承载（这些 noloop 全部冻结未动）。
- **[HF v2 卡]** v2 声称 126 = L6..L23 × 7 族（新增 `wr_du` 相对位置投影 +
  `attn_sink`，冻结 Prelude L0..L5 与全部 `ctrl_*`）。
- **[实测] v2 实际编辑集 = 127 张量**：L6-23 × 7 族 + **层 3 gate_attn 单点
  （rel=0.24 重编辑异常）**——模型卡未记录的第 127 刀（PIPELINE-STATE delta 2）。
- **[实测] v2 还编辑了模型卡声称 byte-identical 的 7 个专家层**：layers
  4/9/13/18/20/21/22 的 `w13_weight` 各一条连续行带（0.2-0.3% 字节），编辑落在
  活专家的活行上（zero-scale 死区占比 0.000），是真实数值手术而非编码噪声
  （canonical-evidence.md "v2 隐藏 expert 编辑"两节）。**模型卡的 attention-only
  声明不实**；这 7 刀几乎肯定是 v2 行为收益（GPQA +5.6pp、跨轮工具循环抑制）的组分之一。

### E3. keep_kl 的含义与训练目标语义

- **[HF]** `keep_kl = 0.0090`：在**非循环位置**上、编辑后模型对冻结原版模型
  （teacher = 去掉 LoRA 增量的同一骨干）的前向 KL 散度均值，单位 nats；
  `keep_top1 = 97.53%` 是同一批位置上 argmax 一致率。它是"保真锚"指标，
  配合 β=5.0 的 KL 惩罚项，保证手术只破坏循环行为、不漂移正常分布。
- **[实测] 本地复刻实现**（`kaggle-train/payload/train_cyclesurv_cloud.py`，
  按模型卡配方还原）确认了完整机制：
  - 循环检测：token-id 周期扫描（p ∈ 8..192，第 3 次出现起算，前向持续 ≥8 token）；
  - copy-survival 惩罚：对周期位置的"复制 token"概率做 hinge `relu(surv − 0.02)`——
    hinge 而非 −log，达标后梯度归零，避免把 attention 面推向任意破坏；
  - KL 锚：`β × KL(teacher‖student)`，仅作用于非循环非 pad 位置；
  - 离线 SFT（teacher forcing，非 RL rollout），数据为合成损坏转录
    （v2 卡声称 308 条真实多类别训练迹线，含跨轮工具循环与多语言）。

### E4. 与相关方法的关系定位

| 方法 | 与 noloop 的关系 | 证据级别 |
|---|---|---|
| SVD/低秩扰动 | 表面上像（rank-8），但秩来自 LoRA 参数化而非谱分解；**不是**对 W 做 SVD 后定向扰动 | [推断] |
| refusal-direction / activation steering 转权重 | **不是**。无"方向擦除"步骤；编辑方向由梯度训练涌现，不是解析构造 | [HF]+[推断] |
| act-inverse 闭式编辑（FP-Solve 类） | **最接近的对照族**。FP-Solve 用 Cholesky 岭回归闭式解编辑 loop 控制矩阵（零反向传播）；noloop 是梯度下降 + KL 锚。两者独立验证了同一结论：**loop 行为控制面集中在 attention 的小矩阵集合上** | [实测]（wave41 fpsolve.py 与 diff-extract 对照） |
| LoopCD / 推理时对比解码 | **正交且互补**。noloop 是权重编辑（推理零成本）；LoopCD 是解码时 pass 间对比（本 checkpoint 上已判决机制无效，见 loop-model skill "LoopCD SEALED"） | [实测] |
| REP / SAE steering | 无直接关系；noloop 不做表示工程 | [推断] |
| ctrlgate（我们的 additive pass 偏置） | **可组合的对照族**：ctrlgate 偏置 message-gate logits（推理时加法，可折叠）；noloop 编辑 attention 权重本体。两者编辑面不重叠，权重几何上预期正交 | [实测]+[推断] |

**方法学本质（[推断]）**：noloop 是"带 KL 锚的行为 LoRA 微调后 merge"，属于
task-vector 家族而非权重几何手术家族。它能 work 的机制解释：thinking-loop 由
attention 反复重读已生成重复片段自维持，编辑 attention 的时序混合面直接打断
copy 回路，而专家/MLP（知识与计算本体）一字节未动所以能力无损——这与
GPQA 78.3%→83.8% 不降反升一致（去掉过思考本身有益）。

### E5. SQ10/sq10repack 上的存活证据与量化交互

- **[实测] 前提修正**：SQ-10 pack 里 attention 投影**不是 BF16 高精度**——
  `wq_du/wk_dv/wv_dv/wr_du/wo_ud/gate_attn` 全部编码为 **Q8_ROW**（行内 int8 + fp32
  行 scale，44dB SNR 有损步），见 `tools/pack_unbound_strata.py` 头部注释与
  Q8_SUBSTR 清单。高精度保留的是 norms/controllers/vision（F32）与专家
  （nvfp4/mxfp8 verbatim）。sq10repack（`requant_sq10_repack.py`）只转码专家体
  到 SQ footprint，trunk section 原样继承，attention 仍是 Q8_ROW。
- **[实测] 编辑存活**：noloop-sq10.strata（v1 编辑经同一打包流水线量化后）
  canonical MMLU 79.0%/noparse 11.0%（门 ≤15% 过）、GSM8K strict 86.7%
  （门 ≥80% 过、超 hybrid 3.4pp），q44 预注册判决 **ADOPT**——0.5% 的编辑在
  Q8 量化噪声下行为存活（canonical-evidence.md q44 节）。编辑幅度与量化噪声
  同量级但方向性内容未被淹没，因为 0.5% 是相对 Frobenius 范数的**系统性方向
  扰动**，而量化噪声是无方向的。
- **[实测] bf16 差量无损性**：bf16(W_unbound + bf16(E)) 与 W_noloop 逐元素一致率
  99.999996-100%（diff-extract 全部 120 张量），差量可以 bf16 存储（~0.27GB）
  无损移植。
- **[实测] 共存性**：run5 GRPO 在同一批 attention 矩阵上叠加了等量级扰动
  （relG≈0.004），但与 noloop 编辑方向余弦均值 +0.0004（近正交）、编辑方向
  retention = 1.000——**两个低秩行为编辑在权重空间不互相稀释**（行为层交互
  只能 bench，权重层已证无干扰）。

### E6. 与 unbound v3 的依赖关系

- **[HF]** noloop 锚定的 teacher 分布就是 unbound v3（commit 14d5c3e1），
  KL 锚、循环检测阈值、merge scale 全部在 unbound 行为分布上校准。
  编辑后继承 unbound 的 reduced-refusal 特性（模型卡自己声明）。
- **[推断]** 几何上是权重差量，原则上可移植到任意同源 checkpoint（我们的
  run5/merged 系列就是这么做的）；但**行为上未在 stock base 上验证过**——
  若基座行为分布与 unbound 差异大，copy-survival 的目标点会漂移。
  本项目以 unbound 谱系为基座，这一点**兼容且无额外成本**。
- **[实测]** q43 判决：unbound RL 的 termination 纪律在 SQ10 量化下存活，
  unbound 谱系作为基座成立；noloop 在其上叠加的 anti-loop 编辑进一步把
  noparse 从 14.0% 压到 11.0%。

---

## 方法学解剖（汇总）

```
v1 配方（全部 [HF] 公开 + [实测] 复刻验证）：
  画布:   24 层 × 5 族 BF16 attention 矩阵（共享权重，不按 pass 计）= 120 张量
  参数化: rank-8 LoRA, α=16, 4.37M 参数, 其余全冻结（专家/控制器/vision/MTP 不动）
  目标:   L = hinge(copy_surv − 0.02)[循环位] + 5.0 × KL(teacher‖student)[非循环位]
  数据:   合成推理转录 + 就地周期注入（v2 升级为 308 条真实多类别迹线）
  merge:  FP64 合并 + RNE BF16 舍入（v2 额外乘 scale=0.75）
  验收:   keep_kl = 0.0090 nats / keep_top1 = 97.53% / cycle_surv 0.9466→0.0293

v2 增量（[HF]）：
  画布扩大到 L6-23 × 7 族（+wr_du/attn_sink）；跨轮工具循环抑制（turn-entry CE mask +
  AGENT KL 锚 β_legit=18）；最早发作螺旋检测；句末 <|end_message|> 概率下限 0.08；
  FP8-KV-aware（STE fake-quant）；多语言覆盖。
  [实测] 模型卡未公开：层 3 gate 重编辑（第 127 刀）+ 7 层专家 w13 行带编辑。
```

---

## 复用路径

### 路径 A：差量移植（v1 已验证、v2 attention 部分已验证）—— 推荐主路径

**适用**：把 noloop 编辑叠加到我们自己的 unbound 谱系合并权重上，产出 sq10repack 包。
**注意**：编辑发生在 bf16 画布上、打包时量化；不存在"对 sq10repack 成品文件直接编辑"
的合法操作——Q8_ROW 是有损编码，在量编辑会破坏行 scale 语义且无法保证 RNE 一致性。

```bash
# 1. 提取差量（CPU-only，O(单张量) 内存；已有资产可复用）
#    v1: research/diff-extract/edit_deltas_fp32.npz（120 张量，已验证无损）
#    v2−v1: v2-upgrade/v2_minus_v1_attn_fp32.npz（已提取，127 张量含 L3 异常）
$PY v2-upgrade/extract_delta.py <newer.safetensors> <older.safetensors> out.npz attn

# 2. 应用到目标合并权重（bf16 RNE 算术）
$PY apply_attn_delta.py --base tinker-run5/merged_run5_noloop \
    --delta v2-upgrade/v2_minus_v1_attn_fp32.npz --out tinker-run5/merged_run5_noloopv2

# 3. 验证（字节重算等值必须 1.00000000 + 负对照 untouched byte-identical）
$PY v2-upgrade/verify_patch.py <base.safetensors> <out.safetensors> <delta.npz>

# 4. 打包 + sq10repack 转码
$PY tools/pack_unbound_strata.py --hf <merged_dir> --sq10 sq10.strata --out <X>-sq10.strata
$PY strata-fork/tools/requant_sq10_repack.py --src <X>-sq10.strata --out <X>-sq10repack.strata
```

**验证指标（预注册门，q44/q75 协议）**：MMLU canonical n500 noparse ≤15%；
GSM8K canonical n150 strict ≥80% 且不低于对照 3pp 噪声带；HARD 循环率行为抽查；
noparse tail 必须是连贯推理（cap 截断型）而非 ramble-loop。
**已有产物**：`run5-noloopv2-sq10-sq10repack.strata` 已存在（2026-12-03 打包）——
本条路径的工程量**已经完成**，剩余只是 canonical 验收链跑完。

### 路径 B：完整 v2 的 direct-merge（含隐藏专家编辑）—— v2 全收益的正确路线

extract-apply 只抽 attn 族，**会丢失 7 层专家编辑**（q75 拼合体失真教训）。
正确做法是把我们的 adapter 直接 merge 进 `hf-noloop-v2` 原始画布，
专家侧用 nibble-exact 拷贝保留 v2 的非 canonical 字节（零 scale 死区 don't-care 位 +
−0 编码，值级 rel diff = 0.00e+00）：
- merge 工具零 delta 块必须 nibble-exact 字节拷贝（已修复，run5→v2 direct MERGE_OK，
  untouched 1004 全等）；
- 一切 nvfp4 byte-diff 检测先扣零 scale 死区，否则假阳性。

### 路径 C：配方复刻自训（换基座/换锚点时的退路）

`kaggle-train/payload/train_cyclesurv_cloud.py` 已实现完整配方（周期检测、hinge、
KL 锚、Sparrow 优化器），云端 T4×2/L4 量级即可（4.37M 参数 LoRA）。
适用场景：基座换成非 unbound 谱系、或要把循环抑制与 ctrlgate/LoopBridge 做联合训练。
不适用场景：仅仅想拿到 noloop 效果——差量移植零训练成本且已验证，自训是重复劳动。

### 不可行/不要做的事

- **不要在 sq10repack 成品上在量编辑 Q8_ROW 矩阵**：行 scale 与 int8 网格语义下
  0.5% 扰动会被舍入网格吞掉或放大成不可控噪声，且无法做 bf16 RNE 验证。
- **不要相信"attention-only"字面声明做 v2 复刻**：漏掉 7 层专家编辑的 v2 是残缺品。
- **不要对同一权重重复叠加同一差量**（retention 已证 1.000，双倍叠加 = 过冲）。

---

## 与 ctrlgate / DSA / 复读治理路线的优先级关系

**结论：noloop 不是候选方向，是已经生效的生产基座；它与 ctrlgate 正交可叠加，
与 LoopBridge 有明确的组合实验排期，与 DSA 无优先级冲突（不同层位）。**

1. **复读治理（noloop 本体）= 已完成 adoption 的最高优先级成果**。
   q44 ADOPT 后 noloop-sq10 就是生产候选与质量对照基线；v2 升级链（q75）是
   零训练成本的 free win（GPQA +5.6pp + 跨轮工具循环抑制 + 多语言），
   阻塞项只剩 canonical 验收与 pack provenance。这条线**不需要再论证价值，
   只需要走完验收**。
2. **ctrlgate（production positive，strict +4.0pp / speed +2%）与 noloop 编辑面
   不重叠**：ctrlgate 偏置 message-gate logits（推理时加法），noloop 编辑 attention
   权重本体。两者可组合，真正待决的是 ctrlgate × LoopBridge 的交互测试
   （两者都是 decode-path 加法改动，从未组合跑过）——noloop 不在该交互的关键路径上。
3. **LoopBridge（decode 3/2，1.37×）与 noloop v2 trunk 的组合是已登记的开放实验**
   （IMPL-SPEC "明确不做"清单第 4 条：等 v2 验收后）。数学上不一致
   （LoopBridge adapter 在 stock trunk 上训练），但 v2 编辑仅 0.4-0.5%，
   且 diff-extract 已证低秩行为编辑在权重空间近正交共存——组合实测的
   先验是乐观的。排期上它在 v2 验收**之后**，不阻塞。
4. **DSA = 无冲突的后台长线**。4K context 下 DSA decode 在 Apple Silicon 实测
   负收益（gather 1.99-3.95× 慢于连续 masked attention），其价值在 ≥32K 长上下文
   容量，与 noloop 的行为编辑层位完全无交。
5. **FP-Solve/可变 pass 是唯一有机制竞争关系的路线**：两者都声称 loop 行为
   控制面在小的 attention/控制矩阵集合上。但两者目标不同（noloop 治复读、
   FP-Solve 治 pass 数可变），且都是小扰动编辑——若未来同时落地，
   需要 diff-extract 式权重几何相容性检查 + 行为 bench，预期可共存但需实测。

---

## 证据资产索引

| 资产 | 路径 |
|---|---|
| v1 编辑差量（120 张量 fp32，已验证无损） | `~/dageno-modelbench/research/diff-extract/edit_deltas_fp32.npz` |
| v2−v1 差量（127 张量） | `~/dageno-modelbench/v2-upgrade/v2_minus_v1_attn_fp32.npz` |
| 逐字节全量扫描 | `~/dageno-modelbench/research/diff-extract/byte_scan.json` |
| v2 隐藏专家编辑坐标 | `/tmp/v2_expert_edits.json`（易失；结论已固化进 canonical-evidence.md） |
| 配方复刻实现 | `~/dageno-modelbench/strata-fork/docs/inkling-optimization/kaggle-train/payload/train_cyclesurv_cloud.py` |
| 模型卡快照 v1/v2 | `~/dageno-modelbench/research/wave33-sources/community/noloop-readme.md`、`wave40-sources/raspy135_...noloop-readme.md` |
| q44 ADOPT 判决 | `~/dageno-modelbench/research/canonical-evidence.md`（q44 节） |
| 移植工具链 | `v2-upgrade/{extract_delta,verify_patch}.py`、`apply_attn_delta.py`、`tools/pack_unbound_strata.py`、`strata-fork/tools/requant_sq10_repack.py` |
