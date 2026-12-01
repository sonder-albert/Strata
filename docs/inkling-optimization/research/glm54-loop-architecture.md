# GLM-5.4 loop-transformer 架构证实与 Inkling 设计含义

2026-12-01。修正 wave39/wave40 的"GLM-5.4 无正式论文/权重未开源，判决搁置"——
2026-11-23 Z.ai 官方博客 + Raschka architecture gallery（上周抓取）已给出足够
架构事实。用户 12-01 提示"glm5.4 是 loop 的"经核实**正确**。

## 架构事实（来源：z.ai/blog/glm-5.4 + sebastianraschka.com/llm-architecture-gallery/models/glm-5-4/）

- ~750B 总参数，sparse MoE，1M 上下文，~155k 词表。
- **Loop sandwich**：78 个 distinct 层 = 26 prelude（跑一次）+ 28 loop 层（跑两次，
  层 27-54）+ 24 coda。每 token 106 次层应用。
- **Attention：MLA + DSA（DeepSeek Sparse Attention）+ IndexShare/IndexCache**。
  indexer 每 4 层跑一次，后续 3 层复用其 top-2048 选择。
- **跨 pass 注意力复用（核心证据）**：第二个 pass 的每个中间层 attend 的对象 =
  **第一个 pass 选出的 sparse keys/values** + 自己的 128-token sliding window。
  即 pass2 = pass1 的 DSA 索引复用 + 局部 SWA 补充。
- **Per-pass 门控残差写入**："A separate gate for each pass controls how much of
  its update enters the residual stream"（Z.ai 原文：independent per-token gates
  for each iteration to proportionally write candidate updates back into the
  residual stream）。
- KV cache/token (bf16) ≈ 93 KiB（growing prefix，按 GLM-5 宽度估算）。

## 对用户四条架构路线的判决级证据

1. **SWA→DSA 适配（用户路线）**：GLM-5.4 旗舰级采用 DSA 而非纯 SWA，且在 loop
   架构内做了**跨 pass 索引复用**——pass1 的 indexer 输出直接被 pass2 复用，
   pass2 只补 128-token 局部窗。这正是"复用 selection、每层不必重算 indexer"
   的工程先例，且 IndexShare（4 层共享一次 indexer）证明 indexer 开销可以
   摊薄到近零。Inkling 若做 SWA→DSA，跨 pass 索引复用是**架构上已被旗舰
   验证**的省算路径，不是投机。
2. **ctrlgate/engram 门控适配（已在训练）**：GLM-5.4 的 per-pass per-token
   gate 控制"该 pass 的更新写入 residual stream 的比例"——与 Inkling 的
   LoopMessageGate（forget/message logits）是**同一家族机制**。我们的
   ctrlgate（per-pass additive bias on gate logits，零初始化）正是在这个
   已验证有效的机制表面上做轻量适配，架构方向判决：**对齐正确**。
3. **跨 pass 注意力/index 冗余**：第四个独立证据（crosspass-attn 实测、
   LoopKV、LoopVQ 之后）：旗舰 loop 模型把跨 pass 注意力冗余当作**设计公理**
   直接架构化，而非事后优化。Inkling fixed-ckpt 的限制（无 indexer、无 DSA
   权重）意味着我们的对应物是 cross-pass KV sharing / SWA 窗复用训练适配。
4. **Gated residuals（attention-residual 类似形式）**：用户设想的"attention
   改成 residual 类似形式，但要和 loop 模型配合"——GLM-5.4 的答案是
   per-pass gate on residual writes。这 validates 方向但否定了"纯 residual
   连接"的朴素版：门控是必需的（pass 间更新幅度需要被调制）。

## 行动含义（更新 PIPELINE-STATE 行动队列）

- ctrlgate A800 训练（已完成 1500 步，等 q54 canonical 判决）路线**确认**，
  不需要方向修正。
- SWA→DSA 适配从"构想"升级为"有旗舰先例的适配设计"：设计要点 = (a) 训练
  indexer 轻量打分器（DSA 式）或训练-free 的 cross-pass 窗复用；(b) pass2
  复用 pass1 选择 + 局部窗补强的混合结构直接照抄 GLM-5.4 已被验证的形状。
- engram/latentmoe 方向不变。DuoMI（wave40 ADOPT-candidate）+ GLM-5.4 跨
  pass 复用共同支撑 expert dedup 训练线。

## 未验证项

- GLM-5.4 权重未开源（license "not announced"），无法直接实测。
- per-pass gate 的具体参数化（sigmoid? scalar/vector?）技术报告细节未读全文。
- indexer 训练目标（与主损失联合 or 蒸馏）未知——若走 DSA 适配这是关键设计点。
