# LoopD (2612.03418) → Inkling-2-Mini 集成规格(leader 精读全文后撰写)

日期:2026-12-04。论文 PDF 本地镜像:/tmp/loopd-2612.03418.pdf(5 页,已全文精读)。
前置文献:wave54-floodgates.md / floodgates-gatea.md / wave56-survey.md §A1。
状态:**draft-alignment 阶段的架构输入,实施门控 = bf16cap 摄入判决**(与一切 draft 训练相同)。

## 1. LoopD 确切机制(精读修正 wave56 摘要的两处精度)

1. **drafter 只读 first-loop KV cache**(shallow),不是 deep cache——这是它与 Floodgates 的关键分叉。
   因为不依赖深 cache,drafting 不必等 verify 完成,才能藏进流水线。Floodgates 用 deep cache
   换接受率但失去流水线位置。Inkling 的 tap {5,23,41,48} 是 deep 侧——**LoopD 路线意味着
   需要一套新的 shallow 出口适配,或重新评估 tap 深度的成本-接受率权衡**。
2. **mask diffusion 而非 AR 链**:k 个 mask token 附加在最新 token 后,在单个 shallow loop 里
   一次去噪成 k 个 draft(block 内双向注意、对 prefix 因果注意)。训练权重 = 学习的 mask embedding
   + shared stack 的 attention/MLP LoRA(rank 64),只在 mask 位置激活,AR 权重全冻结——
   **AR 分布在构造上不变,bitwise-exact 是免费的**。
3. **蒸馏损失**(Eq.1):每位置 ||p−q||₁ + λKL·KL(p‖q) + λCE·CE(q, teacher-argmax),λ=0.1。
   第一项 = 2×TV 距离,其补正是 lossless verify 的接受率——**直接优化接受率上界**,
   这比 DFlash2 纯 CE 训练在目标对齐上更直接(值得并入我们的 draft 重训损失设计,
   与 SPEC-OPD/REAL/FreDraft 的 modern 管线判决同槽)。
4. **数据**:24,080 条自生成序列(UltraChat/GSM8K-train/MATH-train/Magicoder/CodeAlpaca prompt,
   模型自己 greedy 回答,≤4096 token),LoRA rank 64,3 epochs——规模很小,
   我们的 run9 轨迹池(1.3M tokens writeback 子池)已超过它的量级。
5. **调度消融(全文最有信息量的表)**:同 drafter,仅改调度——轮流 draft/verify 2.3-2.8×;
   朴素跨深度流水 2.8-4.8×;token-tree + fallback 3.5-5.8×。**加速的一半以上来自调度器
   而不是 drafter**。fallback 的机制:draft 被拒时树可以从 early-exit 分支继续,
   流水线必须丢弃所有依赖被拒 token 的工作。
6. k=3 block,A100 batch1,LoRA fuse 进 split-K linear kernel。

## 2. 对 Inkling R=2 的成本-收益重估(不能直接搬 Ouro 数字)

**结构差异**:Ouro R=4 dense,流水线深度 4;Inkling 生产 R=2(24 层 core×2 物理 pass——
注意与早期文档"固定 3-pass"表述的统一:core 循环 2 次,visit 总数含首末段为 3 个相位),
流水深度只有 2,跨深度藏匿空间减半。

**R=2 下 LoopD 各组件的收益重估**:
- mask rows 挂在 first-loop forward 上:确实不占 sequential step(机制同 merged-verify),
  但 **verify 行宽成本在 Inkling 不是近免费的**——wave28d 已终审:M8 时 unique experts
  ~24/visit ≈ 3.2GB/step(路由熵物理成本,kernel 无解),每行边际 ~12-15ms。
  "verifying a block costs about as much as advancing a single token" 在 dense Ouro 成立,
  在 MoE Inkling 不成立——k=3 的 verify 成本 ≈ 3× 单行边际中不可摊销的部分。
  **净收益 = 接受率×节省的 sequential 深度 − 行宽边际成本**,而 D-cut 校准器本来就是
  为这个权衡设计的——LoopD block drafting 接入后,D-cut 的输入从"chain 深度"变成"block 宽度",
  同一套 cost table 机制直接复用。
- fallback branch 的价值在 R=2 反而可能更高:流水线浅意味着一次拒稿的浪费占比更大,
  能从不重启继续就是纯赚。但 Inkling 的 early-exit 分支存在性本身依赖 shallow 出口质量
  ——pass-2 一致率 ~2% 的未适配状态 fallback 是空壳,**fallback 的价值完全挂在
  shallow-adapter 训练的成功上**(与 LoopD drafter 本身同一个适配,不增加新依赖)。

**判决:LoopD 对 Inkling 的可移植核心按价值排序**:
1. **蒸馏损失 Eq.1**(TV+KL+CE,直接对齐接受率上界)——立即可并入 DFlash2/DSpark 重训配方,
   不依赖任何调度改造。这是低成本高确定性的第一件。
2. **token-tree fallback 调度**(early-exit 分支续走)——ink_serve.h 推测管线的中期改造,
   依赖 shallow-adapter 存在。
3. **mask diffusion block drafting**——最高风险最高收益:单 forward 出整块 vs DFlash2 的
   AR 链逐 token;但训练范式全新(mask embedding + 双向块注意),Inkling trunk 从未见过
   mask token,OOD 风险比 Floodgates 的 AR drafting 更高。**排在做完 1 和 bf16cap 判决之后**。

## 3. 与现有路线的关系矩阵

| 组件 | 与 DFlash2/DSpark | 与 ctrlgate/LoopBridge | 与 write-back 蒸馏 |
|---|---|---|---|
| TV+KL+CE 蒸馏损失 | 直接替换/增强现有 CE 训练 | 无关 | 同款 loss 家族(completion-only CE 是退化版) |
| mask embedding + LoRA | 替代 AR 链 draft 头 | ctrlgate 的 per-pass bias 是更轻的浅适配,可先做 | 无关 |
| fallback 调度 | ink_serve 管线改造,独立于 drafter 选型 | 无关 | 无关 |
| shallow-only cache 条件 | 与 tap 深度选择冲突,需要 A/B | 无关 | 无关 |

## 4. 行动序列(门控明确)

1. **[现在可做,零 GPU]** 把 Eq.1 的 TV+KL 项写进 dflash2 重训配方的损失设计文档
   (dspark-v2-onpolicy-design.md 增补),成本 = 文档工作。
2. **[bf16cap 判决后]** 若走 SQ-10 capture 重训:drafter 损失函数加入 TV/KL 项,
   作为单变量 arm vs 纯 CE。验收 = 接受率 pos1/pos2 分解 + mean_step。
3. **[GPU 空闲窗口]** ink_serve.h fallback-branch 调度的静态设计(不涉及训练):
   现状 copy-prop 已是一种 fallback 形态(repeat-suffix 分支),tree 化是泛化。
   设计文档先行,A/B 用 INK_VERROW_DUMP 计量。
4. **[远期]** mask diffusion drafting 原型:前提 = shallow-adapter(ctrlgate/LoopBridge)
   已验证浅出口 informative + write-back 或 pass-count RL 已有训练通路。
   风险预注册:mask token OOD 若使 block 接受率 < AR 链的 60%,路线关闭归档。

## 5. 反证与边界

- Ouro 数字全部 batch-1 A100;MoE 行宽成本差异如上,不得外推倍率。
- LoopD 未测长上下文(KV cache 压力下的行为未知);Inkling SWA-1024 结构下
  first-loop cache 覆盖范围受限(滑窗),长程依赖的 draft 质量可能劣于 deep-cache 路线——
  这是 shallow-only 条件的结构性弱点,论文没有回答。
- FlashLoop(Yang & Liu 2026,同作者)被引用为互补的 per-loop 成本削减(免训练,
  token-sparse updates + sparse attention + KV-residual quantization)——**新条目,
  不在任何已结案清单**,下一个 wave 必须精读评估。
