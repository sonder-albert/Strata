# LoopExit（2612.17080）深度阅读笔记（2026-12-14）

Meituan。144M-770M dense 八轮 + 51B KDA/69B MLA looped MoE 真实训练验证 + 4×GPU serving 实测。
全部数字训练后口径（retrofit CPT 2-10% 额外 token），**不是 training-free**。

## 机制三段式

1. **中段退出**：prefill 时只有最后 w 个 prompt token 进入后半 Core rounds（R/2 之后），
   早退位置读到的是"中点 KV"（前半轮产出的共享 KV）+ 宽度 w 的局部 SWA 窗。
2. **Coda-Prelude 逆序配对**：Coda 层不配自己的 KV，逆序配对读 Prelude 层的 KV
   （mirrored 最优，deepest-uniform 几乎持平——配对方式鲁棒）；Coda 只处理最后一个
   prompt 位置且不存 KV。
3. decode 路径全部 R 轮原样不动——**省的是 prefill，不动 decode**。

## 关键数字

- prefill compute −48.6%、persistent KV −48.6%，validation perplexity **−1.39% 改善**
  （不是持平，是更好）、五任务 acc +0.41pp。唯一同时双赢的变体。
- 消融决定性证据：**shared distant KV 和 local SWA 缺一不可**——
  纯 SWA（无共享 R4 KV）+1.32% 恶化；纯共享 R4 KV（无 SWA）+1.56% 落后 full。
- TTFT：128K 1.92×、256K 1.93×、8K B=32 batch 1.64-1.74×；
  decode TPOT 0.97-1.04×（中性偏微正）；end-to-end 64-token batch latency 1.56-1.66×。
- 对照死刑复核：orig LPT（R1 KV）perplexity +0.62% 恶化——
  **跨轮 KV 共享用浅轮 KV 是有毒的，与我们跨-pass KV 共享死刑互洽**；
  但 matched-writer LPT（深轮写者 KV）−0.82% 改善——**共享 KV 无罪，
  罪在浅轮 KV 的表示深度不足**。这细化了我们死刑判决的边界：
  死的是"浅轮 KV 复用"，不是"任何跨轮 KV 共享"。
- same-layer deepest-writer 一致最优（比 cross-layer swap/stepped/reversed 低 0.7-1.0%）：
  晚轮检索依赖同层表示对齐+最深写者深度。

## 对我们路线的判决含义

1. **prefill passskip 臂结构必须重设计**：原训练-free pass 跳过方案的正确对照几何是
   "中点退出+共享中点 KV+局部 SWA 窗"三件套，不是单纯跳过。
   且 LoopExit 的 retrofit 依赖性（perplexity 改善是训练后数字）意味着
   **纯 training-free 的 passskip 期望上限应下调**——无 retrofit 的变体大概率
   落在"纯 SWA"或"纯共享 KV"的恶化区间。预注册的判决门（质量保留率）维持，
   但臂结构加入 SWA 窗是必要条件而非可选。
2. **perplexity 逆降现象本身是最有价值的情报**：全 prefill 深轮计算对大多数位置
   不仅浪费而且有害（噪声累积假说：深轮对长尾简单 token 过度计算反而引入漂移）。
   这与 Inkling 复读/过度思考病灶同族——pass 深度不是免费午餐，对弱位置是负资产。
   值得写入 ctrlgate/looped-depth 线的动机证据库。
3. **Coda-Prelude 逆序配对是免费 KV 减半**：Inkling 架构若有 Coda 层（需核对
   Prelude-Core-Coda 划分在 Inkling 的对应——hf configuration 已知有 loop 结构但
   coda 划分待核），该配对可作为独立的训练-free 候选臂：不改计算只改 KV 接线。
   **立项候选：coda-mirror-KV 探针**（GPU 实验，local 可做，加入 gpu_queue 候选池）。
4. 预算/容量含义：retrofit CPT 2-10% 在 bf16 卡到位后可做；Kaggle T4 步时问题下
   不做为 12-19 窗候选。

## 行动分派

- passskip payload（HOLD 中）：点火前按上述第 1 条改写臂结构——责任=架构线 leader，
  截止=passskip 预定点火窗（原 12-19 第三顺位，现需重新评估是否让位）。
- coda-mirror-KV 探针：GPU-free 设计 + 本地 GPU 实验候选，排到 sq10-loopbridge 组后。
- retrofit 版 LoopExit：归档进 bf16 训练队列（depthkv/engram 同列）。
