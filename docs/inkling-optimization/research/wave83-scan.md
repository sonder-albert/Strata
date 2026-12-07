# wave83 扫描(2026-12-07):LOON / LoopD / Recurloop + HF 社区新货

> arXiv 增量(cs.CL looped/recurrent-depth,12-01 至 12-07)+ HF Inkling-2-Mini 模型 hub 增量。
> 前三篇为决策级,逐篇给含义;其余登记。与既有台账去重:MoTA/What-Survives/MoLT/TALA/Floodgates/SpecLoop 已入库。

## 一、决策级

### LOON(2612.05572,12-03)—— 与 M1 Max 场景结构同构的 training-free 系统设计

移动 NPU 上的 looped LM 自投机解码系统,**无训练**。三个机制全部是带宽/流水工程:
- **StepPack**:同一步内就绪的 token 跨 round 共享投影权重批量计算——round 是循环维,
  同一权重块只流一次,多 token 复用。这本质上是把 loop pass 之间的权重复用显式化,
  **与我们的 megakernel/CB 哲学同向**:权重复用窗口从"单 token 3 pass"扩到"跨 token 跨 pass"。
- **流水化传输**:NPU 算当前块时传输下一块——M1 Max 统一内存没有传输成本,但等价物是
  **dispatch 与计算的 overlap**(我们 TPROF 里 run_graph 同步等待是已知税);
- **RoundKV**:按 round 分组 query、KV 按 attention kernel 原生布局写读——布局工程,
  与 strata KV layout 优化同族;
- **TileCheck**:输出投影的备用矩阵行提前检查中间 draft,错误续写提前终止——
  **零成本提前否决**,对 dspark verify 路径有直接借鉴:verify 的 early-reject 可以在 logits GEMM 内完成,
  不需要额外 kernel launch。
- 结果:27 配置组合(3 手机 × 3 looped 模型 × 3 bench)全面 1.31-3.94× 吞吐,精度无损,能耗下降。
**登记含义**:LOON 证明 looped 自投机的系统侧余量独立于模型侧(draft 质量)存在;
其四机制中 StepPack/TileCheck 是 CB server v2 PassComposer 设计的新论据——
verify rows 的早否决应融进 forward_batch 输出头而不是事后 host 检查。
优先级:infra 重构阶段(第二序)阅读全文,非当下。

### LoopD(2612.03418,12-02)—— diffusion drafting,击败 Floodgates 同族

- 单个浅层 loop + 轻量 LoRA 适配作为 **diffusion drafter**,并行起草一整块未来 token;
- token-tree scheduler:draft 与深层 verify **同一步前向**完成(drafting 不占序列步),
  early-exit 预测作为 fallback 分支,rejected draft 不停流水线;
- Ouro-1.4B 五 bench:最高 **5.76×** 加速、逐位无损、**优于 LoopSpec 和 LoopAhead 每个 bench**,
  序列递归步数/token 最多降 8.7×。
**与 Floodgates(2611.33896)的关系**:同族(浅 loop 多块起草 + LoRA 适配),LoopD 的增量是
diffusion 式并行生成(非顺序起草)+ 与 verify 同步执行。两者都是 draft-alignment 阶段的
**最高优先级配方候选**,与 tarat122 自蒸馏/algr 长窗口路线竞争——评估顺序:
先比"起草器成本"(LoopD/FG 的 LoRA 适配 vs dspark 独立 MTP 头),再比接受率。
登记:draft-alignment-plan.md 候选表新增(候选 E);不抢占当前架构魔改优先级。

### Recurloop Transformer(2612.03907,12-02)—— 标题级登记

"Superposition Across Depth and Tokens"。摘要级信息不足,可能涉及深度-序列联合 superposition,
与 TALA/loom 的信息组织方向同族。登记待读,优先级低。

## 二、HF 社区增量(12-07 snapshot)

| 模型 | 含义 |
|---|---|
| evijit/Inkling-2-Mini-unslop-story-SFT + LoRA | 去"AI 腔"叙事微调,社区审美向;与 unbound/noloop 同族的后训练生态信号 |
| muzerai/Inkling-2-Mini-Merge(GGUF/MLX-5bit/bf16) | 合并模型(配方未读);MLX 5bit 是 MLX 生态采用度信号 |
| nikolaus714/Inkling-2-Mini-GGUF(2 天 2059 下载) | GGUF 分发量仍是社区主流通道——nvfp4 PR 的社区价值排序应参考:llama.cpp 已有 NVFP4 down-proj(wave82),strata 的差异在 Metal 原生 trunk |
| algr-net/Inkling-2-Mini-dspark-long-algr | 已入库(wave82),0 下载属新发正常 |
| HishMish/luau-3d-neon-distill、kai-decider 等 | 垂类蒸馏生态活跃,无决策级 |

社区信号汇总:后训练微调生态(SFT/merge/distill)比推理引擎生态更活跃——
这强化了"实验记录+架构改进发 HF/上游 PR"的社区价值定位(用户 standing order)。

## 三、本波行动

1. draft-alignment-plan.md 候选表加 LoopD/Floodgates 合并条目(候选 E,diffusion/parallel drafting 族);
2. LOON 四机制引用进 cb-server-v2-design.md 的 PassComposer 一节(StepPack/TileCheck);
3. 无新增实验;不动当前优先级。
