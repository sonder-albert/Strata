# 社区贡献追踪表(2026-12-07 建档)

用户 standing order:"相关的实验记录和架构改进与集成都要提交到 huggingface 以及上游的相关 pr 或者开一个 pr;测试要测主流 bench 一轮之后看看有没有什么问题再提交"。本表是唯一事实源,每行一个可交付物,状态实时维护。

## 已交付

| # | 交付物 | 位置 | 状态 |
|---|---|---|---|
| 1 | nvfp4/SF4 dense-trunk Metal kernel + repack 验证 | upstream PR [Niko1221/Strata#7458](https://github.com/Niko1221/Strata/pull/7458) | **OPEN,等 review**。验证矩阵关闭:bit-exact 5/5、gsm8k 95.3/70.7 vs 94.0/65.3-69.3、mmlu 噪声带内、loopstress 24/24。rebase 到 03bb4f48b 完成 |
| 2 | CUDA build fix | upstream PR #7492 | OPEN,等 review |
| 3 | fork 实验分支全部研究产物 | github.com/sonder-albert/Strata `inkling-metal-opt` | 持续推送(文档+工具+harness+判决记录) |

## 就绪但阻塞

| # | 交付物 | 位置 | 阻塞 |
|---|---|---|---|
| 4 | ctrlgate-v1 发布包(1.7MB adapter + 全部证据) | `~/dageno-modelbench/release/ctrlgate-v1/`,`publish.sh` 就绪 | **hf auth login(用户)**。scope note 已含 RL-组合负迁移披露 |
| 5 | M1 Max community benchmark report | `community/m1max-inkling-benchmark-report/README.md` | 等主流 bench 五件套(gpqa 跑着)+ CB 激活数据。骨架+spec网格+成本模型+bfcl+老三样已填 |

## 候选待立项(判决依赖)

| # | 交付物 | 依赖 | 备注 |
|---|---|---|---|
| 6 | loom headattn-topn 论文/PR("深度轴 DSA 式 top-N") | loom v6 训练判决(算力阻塞) | 新颖性零命中已三波核验;zero-shot 探针结论影响归因写作 |
| 7 | CB server v2 serving 栈 PR | 84 激活三腿判决 | PassComposer/verify-merge/prefix-cache 激活证据齐后开 |
| 8 | sampled-spec 生产经济学报告 | 已测完,可并入 #5 | spec decode 开放流量净负的证据本身是反直觉社区贡献 |
| 9 | ~~LoopCD integration~~ **已结案 12-07** | gsm8k canonical 判决:质量完全一致(strict 0.653=base)、速度慢 10%(snapshot+axpby 固定开销)→ 健康 SQ-10 上**不启用定稿**;价值场景仅量化退化(Q2/Q3)模型,我们不生产该形态。nanoattention v0.3.4 已 152 tok/s token-identical 占领生态位——无双倍理由不单开 PR | 结案 |

| 10 | run10-format-step16 模型权重发布 | termination 系列全部终审完毕(已结案) | RL 配方+证据链完整,可发 HF model card;需 hf auth |

## 已结案不发布(负面结果归档在 fork 文档)

- LoopBridge pass-reduction(-20pp strict)、跨 pass expert 复用(路由随机)、LorExperts 转换(flat 频谱)、LoomKV fp16(高字节熵 7.5/8)、CurveK/oracle +4%、D-cut(-7.7%)、packed-repair(中性+发散)、ctrlgate×RL stacked(反向迁移)。
  负面结果本身的社区价值:报告 #5 的 "what doesn't work" 章节收录,不单开 PR。

## 更新纪律

每次 verdict 落地时同步本表;发布前必须在主流 bench 上验证(standing order);hf 发布的模型卡必须含 scope/limitation 披露(ctrlgate-v1 模板)。

## 2026-12-07 新增候选

| # | 交付物 | 依赖 | 备注 |
|---|---|---|---|
| 11 | tarat122 selfspec-p1 第三方 draft 的 Metal 移植评估 | draft 对齐阶段开工(优先级末位) + GPU 空档 | 配方公开(r64/α128/120 attn 模块/89.3% teacher-forced一致率),H200 eager 1.93×。本机适配悬而未决:M1 Max 权重流主导,draft 每 token 一次全模型 1-pass forward(~1/3 权重流) vs dspark tap 近零成本——tarat122 用质量(89.3% vs 我们 i=1 0.105)换成本,经济交叉点必须在 merged-verify parallel 口径实测,禁止从 H200 eager 数字外推。引擎先决条件:pass_override/reduced-passes 已存在(runner.h:315/516),缺的是 foreign-LoRA merge → strata draft ckpt 管线 + verify 侧 trunk 不带 adapter 的隔离确认 |
| 12 | engram int8 tables(15.9GB)Kaggle dataset | engram-int8-convert CPU kernel 完成(运行中,零配额) | int8/row 量化实测 0.6% 误差,单 dataset 放得下;dataset 建成后 engram-graft kernel 解冻(12-05 死因根除) |

## 判决更新

- packed-repair(#负面归档)补充:LOON amendment  item 1 已被本次测量结案,cb-v2 设计文档已同步状态。
- tile-quantization audit 落地:rows=8 甜区(-12.7ms 残差,n=113)入 CB v2 设计;rows=16 超线性(+31ms,单 cell 来源)标记需控变量复测——**该复测可作为 GPU 空档搭车腿,不单独占腿**。
