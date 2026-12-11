# wave78 社区侦察报告:looped/Inkling 生态增量(2026-12-04 → 12-07)

日期:2026-12-07 · 侦察员:wave78 · 只读扫描
一手来源:HF API(model card / createdAt)、arxiv.org API、github clone。社区数字均标注出处与硬件,未横向引用。

---

## 1. Loom attention(2611.30634)跟进——零增量,确认

- arXiv `all:"loom attention"` 全文检索(12-07):仅命中论文自身 v2,无跟进/引用论文。Semantic Scholar 该文尚未被索引,arxiv abs 页无引用徽章。
- GitHub `loom attention rewirable` / `rewirable circuits` 仓库搜索:**零复现实现**。
- ⚠️ 消歧:HF 上 `loom-fun` / `hrx-loom` 是 **AMD ROCm 推理栈**(Strix Halo `.loom` 打包格式),与 Loom attention 论文**无关**,不要混淆。
- **判决:loom 线无紧迫度变化**,维持 wave77 的新颖性空白结论。

## 2. Floodgates 开源实现状态——比预期完整,但无 Inkling 复现

`MisakiTaro0414/floodgates`(45 ★,最后 push 2026-11-26,即 12-04 窗口前;窗口内**无新提交**)shallow clone 核验:

- **代码完整**:`train.py`/`train_raven.py` 训练脚本、`datagen/` 数据生成(build_mix + 7 套 prompts)、`floodgates/drafters/`(dense/raven 两套 drafter)、`engines/`(含 batch/decode kernels)、全套 `benchmarks/`(greedy/sampling/serving,对比 DFlash/WaveFront/dense 基线)、`tests/`、132 个文件。Apache-2.0,torch 2.11 + A100-80GB 为论文数字出处。
- **预训练 drafter 已放出 7 个**(HF `MisakiTaro0414/floodgates`):Ouro-1.4B/2.6B(±Thinking)、Recurrent-Llama-3.2、Recurrent-TinyLlama、Huginn,自述 speedup 3.70x–6.73x(GSM8K,bs=1,greedy,作者 A100 自测数字)。`scripts/download_checkpoints.sh` 一键拉取。
- **关键缺口:没有 Inkling drafter**(Inkling 不在 7 个 base model 里),社区也未见 Inkling/Ouro 第三方复现数字(HF/GitHub 零命中)。
- 引用:新增 2 篇 citing——2612.03418 LoopD(已知)与 **2611.37142 "Towards One-Loop Inference for Looped Language Models"**(11-27,首 loop 输出外推预测终态以省 loop,与 TALA 同族,值得看 abstract 级)。
- **判决:floodgates 训练配方可直接复用到 Inkling draft 对齐阶段(脚本 + 数据管线现成),但 Inkling 适配仍需自己做,无社区捷径。**

## 3. Inkling 生态新模型(12-04 后 HF 新建;以 createdAt 一手核验)

**决策相关:**

| 仓库 | 创建 | 内容 | 出处/硬件 |
|---|---|---|---|
| `algr-net/Inkling-2-Mini-dspark-long-algr` | **12-05** | intuit DSpark drafter 的**长 prompt 微调**(MLX,bf16,`long_trunk.safetensors` 0.64GB)。自述 ≥1024 token prompt 更快、短 prompt 打平,已是 `dkrisman/inkling-kernels`(oMLX 0.8.5)默认全场景 drafter | 作者自述,oMLX/MLX,Apple 平台;E107/E108 记录于其 NOTES.md,未复核 |
| `Chriserer/Inkling-2-Mini-Unbound-v3.1-DFlash2-Basalt` | **12-05** | 社区手工把 **incoai DFlash2 drafter 合入 Unbound v3.1** 的 NVFP4 Basalt pack。用户自述动机:Unbound v3.1 换用 dspark 后掉速,换回 DFlash2 恢复;其机器自述 90+ tok/s decode / 2000+ prefill | RTX 5060Ti 16GB+64GB RAM,Basalt,**单用户未复核数字** |
| `vanch007/Inkling-2-Mini-Unbound-v3.1-pi-adapted-oQ8e-mtp` | 12-04 | Unbound v3.1 + harness-hub pi-adapted GRPO LoRA 合并的 MLX oQ8e + MTP | 61 dl,无 bench |
| `nokeepai/Inkling-2-Mini-Unbound` **v3.1** | **11-30(窗口前 4 天,需确认是否已知)** | v3 之上加 "Prime add-on" 权重补丁,专治**思考复读 loop**(重复段落/重复工具调用)。基线只记 v3,若未评过 v3.1 这是增量 | 5630 dl;注意其 drafter 组合与原版不同,影响我们的 draft 基准可比性 |

**值得注意但非核心:**
- `injaneity/Inkling-2-Mini-D-LSA`(12-06):latent sparse attention adapter,triton,fineweb-edu 训练——**首个 Inkling 长上下文稀疏注意力 adapter**。
- `lorn666/grpo_inkling2mini_search_r1_bs128_policy`(12-04):Search-R1 GRPO RL 产物(tinker),证实社区在用 NeMo/tinker 配方做 RL,与已收录配方一致。
- `Episte/inkling2-mini-kernel-nullspace`(12-04):RLVR/GRPO continual-learning 实验,nullspace 方向。
- `batteryphil/Inkling-2-Mini-OO-48E-PRIME-Quant`(12-06):2-bit bare-metal 实验性 quant,玩具性质。
- `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`(11-26,新发现):ISTA-DASLab 官方 GSQ/RCO mixed-precision 量化,`Tdamre/Photon-Unofficial-Inkling-2-Mini`(12-06)已基于它做 sub-bit KV + turboquant 派生。
- 其余为常规 GGUF/MLX/abliterated 搬运,零信息增量。

## 4. GLM-5.4 技术报告——**未落地**

- arXiv 检索 `ti/abs:"GLM-5.4"`:**零命中**。
- z.ai/blog/glm-5.4 为纯 JS SPA,服务端渲染无内容;Raschka architecture gallery 的 "Technical report" 链接**仍指向该 blog**(即无独立报告 PDF)。gallery 已记架构细节:27–54 层跑两遍(26+28×2+24=106 次层应用/78 个独立层)——但**无官方 loop 细节披露**(训练方式、loop 内共享/独立参数、KV 处理均未公开)。
- HF 无 zai-org 官方 GLM-5.4;仅 PreTrainBench 复现 seed。
- **判决:继续 watch;架构级借鉴目前只能靠第三方逆向,不足以作为设计依据。**

## 5. arXiv 2612 段新论文(looped 直接相关,均一手核验 abstract)

| arXiv | 日期 | 判决 |
|---|---|---|
| **2612.05572 LOON**: Efficient Self-Speculative Decoding for Looped Language Models on **Mobile NPUs** | 12-03 | **直接威胁/佐证**:跨 round 流水线自投机在移动 NPU 上,与我们跨 pass 流水线思路正面重叠,**必精读**(novelty 收窄风险) |
| **2612.04683 Loop Deeper or Branch Wider? Final-Loop Mixtures** | 12-02 | 末 loop 双分支并行 + 学习 gate 混合两路 next-token 预测,替代加深 loop(150M 上 2→3 loop 仅 -4.9%→-1.1% ppl 增益递减)。**loop 级"宽度换深度"新方法,影响 pass 预算设计**,值得精读 |
| **2612.02990 DLA: Decomposed Latent Attention**(v2) | 12-02 | 跨 loop KV:存全维均值 + 低秩 contrast codes,各 loop 按需重建 KV;DLA-SW 滑窗变体。**与 LLA 同族但机制不同(均值/对比分解 vs 低秩轨迹),需对照评估** |
| **2612.03067 Shallow Training, Deep Gains** | 12-02 | **浅层 reward 微调可迁移到深 loop 部署**(Ouro/Huginn 等 6 个 looped 模型,匹配训练预算下浅训几乎全胜)。直接影响我们 RL/对齐阶段的成本模型——**不必按部署深度付训练钱** |
| 2612.00989 Speculative Loop: draft depth empirical(Huginn) | 12-01 | 小模型 draft 深度实证,与我们 draft-depth 审计同题但仅限 Huginn 规模,参考级 |
| 2612.01990 RIVET: MoE self-speculative expert tailoring | 12-01 | 免训练 MoE 专家级稀疏 draft 路径;**Inkling 是 MoE,expert-tailoring 思路或可用于 verify 降本**,参考级 |
| 2611.37142 Towards One-Loop Inference(补,floodgates 引用) | 11-27 | 首 loop 输出外推终态,与 TALA 同族,abstract 级跟进 |

其余 2612 spec-decoding 工作(HeadStart、CurveK、Cadence、LinearSpec 等)面向稠密/VLM 模型,与 looped 无直接耦合,略。

---

## 增量判决汇总

1. **LOON(2612.05572)必须立刻精读**——移动 NPU 跨 round 自投机与我们流水线方向正面重叠。
2. **Floodgates 管线可直接复用**(训练/数据/bench 齐全 + 7 个 pretrained),Inkling 适配无社区捷径但脚手架现成。
3. **DFlash2 vs DSpark 之争出现社区实测信号**:Unbound v3.1 用户因 dspark 掉速手工换回 DFlash2(5060Ti 单点证据);`algr` 长 prompt 微调 drafter 已成 inkling-kernels 默认——draft 选型应重估。
4. Unbound **v3.1**(11-30)若未评过需补评:Prime add-on 治 loop-repetition,且 drafter 组合变了,影响基准可比性。
5. Loom attention 零跟进;GLM-5.4 报告未落地——两条线维持 watch,不投入。
6. Final-Loop Mixtures / DLA / Shallow-RL 三篇进精读队列(分别影响 pass 预算、KV 压缩路线、RL 成本模型)。
