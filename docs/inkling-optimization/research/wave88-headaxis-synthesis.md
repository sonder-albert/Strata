# Wave88 裁决:head 轴垂直路由 — Loom/topN 研究整合与 v6/v7 车道映射(2026-12-07)

输入:wave85-loom-deepdive.md(Loom 论文一手深挖)、wave86-headaxis-topn-scan.md(topN/跨 head 稀疏先验扫描)、design/headattn-metal-deployment.md(既有部署核算)、kaggle-loomsidecar v6(在跑)。本文是**裁决与映射**,不是新实验注册——v6 预注册(loom-headattn-preregistration.md)继续有效,本文只修正其理论坐标。

## 1. 三条决定性新事实(全部一手核验)

1. **Loom 论文真实且代码已开源**(arXiv 2611.30634v2,北邮+彩云;github.com/Caiyun-AI/LoomFormer 含 JAX/Triton 栈与 LoomPythia-2.8B 权重)。社区零复现、零 looped-model 移植;"DeepSeek-V4.1-Flash loop 适配 Loom" 查无实据,按幻觉处理。**top-k 全文零命中**——用户提的 topN 稀疏化是 novel delta,必须自证。
2. **纯省算力动机的 topN 在 24 heads 下无意义**。intra-pass dense head mixing ~0.6% horizontal attention FLOPs;Loom dense 版也只花 2.0-3.7% FLOPs。topN 的正当角色只剩两个:(a) 使 **cross-pass** 混合(864 candidates, dense ~20% horizontal FLOPs 不可接受)可负担;(b) MoH 证据支持的质量效应(稀疏加权和不输甚至略胜 dense,MoH-LLaMA3-8B 75% heads +2.4pt)。
3. **looped 架构做 cross-pass head mixing 不需要 Loom 的压缩矩阵记忆**——前序 pass 的 head 输出已算完、精确可得,无序列化问题、免压缩、免近似。这是 looped 模型相对普通 transformer 的独有结构性优势,也是文献空白(KV Replay 2611.19446 复用的是 KV 不是 head output mixing;LoopTitan 的 LOOM 痕迹证据弱)。

## 2. 与 Inkling 现有机制的关系(归因前置条件)

Inkling 已有 Block-AttnRes(深度块向量静态 query 混合,wiring rank 1)+ controllers 幅度门(node gating)。Loom/headattn 是 head 粒度、per-token 动态内容路由(rank ≤ 2n)。**正交不冗余,但增量收益必须相对 AttnRes-only baseline 归因**——wave86 kill criteria 第一条("所有臂增益 <0.5pt → 机制被 AttnRes 吸收")并入 v6 判决树。

v6 在跑的 headattn-topn 设计(共享 rport 64 维端口 + per-head read_q 32 维 + top-16 + zero-init gate_inject)与 wave85/86 的最优设计空间一致:跨 pass 候选、硬 top-N gather、zero-init 无损起点。**v6 预注册不需修改**;以下修正只影响解读与后续臂的设计:

| 原假设 | 修正后 |
|---|---|
| topN 省算力是动机之一 | topN 的唯一正当性是 cross-pass 可负担性 + 质量效应;报告与 PR 中不得再用省算力论证 |
| headattn 是"Loom 移植" | headattn 是**比 Loom 更简单且更精确**的形式:候选免压缩,无 matrix memory,无 MShift;Loom 的 d_k slot 压缩在 looped 场景是纯损失 |
| dense 对照不必要 | wave86 的 kill 判据要求 dense 上界对照——v7 stage-2 臂设计时补 B-dense(成本上界)与 A-N8(router 平行性对照) |

## 3. v7 stage-2 臂设计修订(预注册增补,待 v6 verdict 触发)

触发条件不变:v6 parse_loom_verdict 判 A-win(headattn 有效)。增补臂:

1. **B-Nsweep**:N ∈ {4,8,16,32},over 864 cross-pass candidates。测量 topN 分布熵(pass 间 vs pass 内占比)——若 >95% 选择落在同 pass,cross-pass 无真实使用,机制退化为 intra-pass,按 MoH 对照裁决。
2. **B-dense**:cross-pass dense 上界对照(dense 也赢不了 baseline → 机制本身无效)。
3. **A-N8**:intra-pass router-style(MoH)对照——隔离 content-based cross-pass 的增量;并行安全但表达力弱。
4. **训练配置沿用 DSA 两阶段 KL warmup 配方**(headattn-topn-recipe-review 已审)、无 aux loss;若 head 使用率坍缩再评 aux。

部署经济学不变(headattn-metal-deployment.md):registry 553KB/token fp32 的字节税是真约束,规则 D(增益换算 tok/s < 部署税则降级)继续有效。fp16 注册表 + per-(ll,h) gate 折叠是既定减压手段。

## 4. 其他 wave87 裁决(一并登记)

- **AIMuon → ADOPT-testable**:Muon + gradient-momentum residual 二次 matrix-sign 修正,三 scale 少 6.5-10% steps;~50 行改动。执行序:先过 test_muon_engram_unit.py CPU 套件,再 2-3M token 对照臂确认 LoRA 规模收益不缩水。**纳入所有后续 45M 级训练臂的默认优化器候选**——但在对照臂落地前,正式实验仍用 SparrowND+AdamW 不改(优化器变量不得与架构变量混淆)。
- **SpecZip → ADAPT(draft 阶段)**:PCA-RWF bit 分配 + drafter 第一层投影消去;前置未知 = Inkling 跨 pass hidden 方差谱(persistence 0.055 暗示可能需 per-pass PCA 基)。归入 draft-alignment 阶段设计输入,不占当前 GPU。
- **SealKV 勘误**:正确 arXiv ID 2612.02036(wave69 误记 2612.02990,实为 DLA)。skill 已同步修正。
- **paddock**:Metal nvfp4 第二个活代码库(per-tensor dispatch),nvfp4 dense-SF4 PR 后续维护时参考其 shader。
- **tqllm reality check**:Metal 端 DFlash2 只 +8% vs nanoattention 2.59×——收益瓶颈在 engine verify 路径,印证系统侧优先于 draft 质量侧的既有判断。

## 5. 引用

- wave85/86/87 三份原始报告(同目录);Loom: arxiv.org/abs/2611.30634, github.com/Caiyun-AI/LoomFormer
- MoH: arxiv.org/abs/2410.11842(github.com/SkyworkAI/MoH);MoA: 2210.05144;SwitchHead: 2312.07987;NAMOH: 2609.38832;KV Replay: arxiv.org/abs/2611.19446
- 部署核算: design/headattn-metal-deployment.md;训练配方审查: research/headattn-topn-recipe-review(见 PIPELINE-STATE 索引)
