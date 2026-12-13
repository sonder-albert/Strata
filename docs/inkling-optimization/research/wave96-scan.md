# wave96 补扫（2026-12-13，覆盖 12-07→12-13 间隙）

扫描范围：arXiv looped-transformer/spec-decode 新条目 + nanoattention/TensorFold 上游进展
+ HF Inkling 社区。动机：配额墙等待期 GPU-free 推进。

## 0. 幻觉防火墙事件（本轮扫描的第一产出）

搜索命中 MixLoop(2612.11618)/PiedPiperKV(2612.10995)/ARLoop(2612.11145)/LoopDiGraph
(2612.11339)/LoopDAG(2612.11481)/Atropos-KV(2612.11237) 六个"arXiv 条目"——
**逐个核验全部货不对板或不存在**：11618=扩散模型 speciation、10995=TileWeaver 压缩、
11145=HJB 方程、11339=图像理解、11481=核物理、11237=自仿射集。这六个引用是
搜索引擎摘要层的幻觉拼接（标题与编号完全不匹配），与 LoFormer/CARE 事故同族。
**纪律重申入防火墙名单：任何第二波转述的 arXiv 编号必须打开摘要页核对标题，
编号-标题不匹配即整链禁引。** 本轮真实增量只有两项（LoopMax 已有判决除外）。

## 1. LoopMax(2612.11533) — 重复确认，无新增判决

12-09 已精读 SPLIT 判决（机制1 ADOPT 候选/机制2 结构性 REJECT/机制3 DEFER，
research/loopmax-integration-assessment.md）。本轮重新撞上只因 wave95 后清单
之外再扫——核验补充两点此前未记录的细节：
- 训练成本：8×H200 并行、lr 1e-4 cosine、混合损失 λCE+(1-λ)·分布匹配，
  anchors 每序列 512——确认不是小预算实验，Inkling MoE 版成本只会更高。
- serving 数字（SGLang H200，concurrency 1-16）最高 14.3× on Huginn，
  但全部 dense 小模型口径，MoE verify 经济学未测——维持原判决不动摇。
行动：无（draft 矩阵排序 LoopMax > Floodgates > LoopAhead 已在 SKILL.md）。

## 2. nanoattention v0.3.75+ M1 Max 工程日志（mrexodia fork）— 零件清单增量

Qwen4-35B-A3B 车道（非 Inkling）在 M1 Max 64GB 上打到 **104.7 tok/s 几何均值**
（DFlash2 v8 verify，2560/2560 exact greedy parity；raw M=1 decode 71-79 tok/s）。
对 strata 的可移植零件（wave42 挖矿之后的增量）：
1. **weights-as-operand-A dspark verify MMA 下沉到 rows>=2**——覆盖 in_proj/o_proj/
   lm_head/hyper_down_gate/hyper_up_mix/shared GLU 全套。我们 INK_MOE_MMA 速度阴性
   已结案（0.84×），但那是 expert MMA；operand-A verify MMA 是**批内 verify rows 的
   GEMV→GEMM 变形**，与 MoE-MMA 不同轴。对应我们 merged-verify 的 rows 路径，
   可进 CB server 阶段的 kernel 候选清单（先测再判，成本独立性未证）。
2. **统一 4-way split-K routed MoE b2..b8** + shared-expert down_proj——
   batch 2-8 的 MoE verify 分片策略，同样是 serving 而非 batch-1 零件。
3. **prefill 100% FP32**（mean_KL 0.0160 vs stock FP16 1.2726，80× 改善）——
   注意这是 Qwen4-4bit 的口径：FP16 prefill 的 KL 退化在 4bit 权重上被放大。
   我们 sq10 路线的 prefill 精度口径未测过——**候补探针：strata prefill fp16 vs fp32
   的 mean_KL 对照**（GPU 一小时级，排队自由度低，非阻塞）。
4. **KV cartridge 异步落盘 + 42.7ms reload**（2186 tok，bit-exact）——
   multi-session 换入换出的工程参照，CB server 远期。
5. 3-gram context-copy 旁路：verbatim code copy 场景 176 tok/s——
   与我们 copy-prop REJECT 判决**表面冲突实质不冲突**：他们的 3-gram bypass
   是 n-gram matcher 家族（oracle 命中场景），copy-prop 死的是长拷贝置换 MTP 链的
   经济学。互证"短 n-gram 免费命中"与"长 copy 置换有害"是两件事。

Inkling 车道本身 nano 侧无新进展（最后 Inkling commit 12-06，MLX presets fix）。

## 3. TensorFold 上游动态

EXL3 PR 仍开（无 merge 动作），但主干 12-12/12-13 连续提交 tool-arguments schema
规范化 + **metal: register the paired-head runtime source with loader options**——
paired-head runtime 是 Inkling loop 结构的相邻机制，值得在 nvfp4 PR review 互动时
留意 maintainer 对 loop-aware runtime 的口味。行动：无（勿打扰 maintainer 纪律）。

## 4. HF Inkling 社区

HF API/搜索本轮全部不可达（网络层），未获新情报。unbound-q10 社区量化
（run16 预注册里的参照系）发布状态未核验——不阻塞任何在轨决策。

## 5. 本轮判决汇总

- 无 ADOPT/ADAPT 新增；无方向变更。
- 幻觉防火墙新增六条禁引编号（见 §0）。
- 零件登记：operand-A verify MMA(rows>=2)/split-K MoE b2..b8 → CB server kernel 候选；
  prefill FP32-KL 对照探针 → 候补低优先级 GPU 腿。
