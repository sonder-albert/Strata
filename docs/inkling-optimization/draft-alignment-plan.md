# Draft 对齐阶段 — 预注册实验矩阵(2026-12-01)

用户排期: arch 魔改 → infra 重构 → **draft 对齐(最后)**。本文档冻结 draft 阶段的实验设计,arch/infra 阶段结束时即可直接执行,不再临时设计。

## 现状盘点(证据锚点)

| 资产 | 状态 | 证据 |
|---|---|---|
| sq10-dsparkdistill.strata | 已产出,mtp_ft 蒸馏进 DSpark schema | prefix_run 接受 len 1.088(q 系实测) |
| incoai DFlash2 | 官方接受 len 4.8-4.96(H200/sglang/bf16 target) | incoai README(声称,未独立复现) |
| 我们 SQ-10 上 DSpark | 接受 len ~0.77/7 | 本地实测 |
| capture 点位 | **已审计关闭**——引擎 tap 语义与训练目标逐位一致 | SKILL.md wave34b |
| selector 余量 | oracle top-16 是 6.79,实际 4.27,selector 只回收 1/5 | incoai 官方数据(wave34) |

## 预注册问题 1: SQ-10 量化错位贡献多大?(零训练,最先做)

**实验**: bf16 target + incoai DFlash2 draft 测接受 len,与 SQ-10 target 同 draft 对比。
**判决价值**: 若 bf16≈4.9 而 SQ-10≈1-2,量化错位是主因 ⇒ tap 数据必须用 SQ-10 分布采集(on-policy,已有先例);若 bf16 也低,问题在架构/selector,训练策略完全不同。
**执行路径(按成本升序)**:
- (a) 云端 A800/Colab:SGLang 官方镜像 + bf16 权重 + DFlash2,直接复现 incoai 协议——最便宜的真相测试,1-2 小时 GPU
- (b) 本地:hf-bf16 52.8GB 在 64GB 机器上理论上能跑 strata(无 GPU 余量,内存吃紧),不做
**预注册判决阈值**: bf16 accept_len ≥ 4.0 ⇒ 量化错位是主因;< 3.0 ⇒ 架构/selector 是主因;中间值 ⇒ 两者都有份,按比例分配训练预算。

## 预注册问题 2: tap 数据采集口径

依赖问题 1 的判决。若量化错位主因:
- INK_TAPDUMP 在 SQ-10 production serve 上重采(on-policy),数据配方沿用 wave 记录的 DFlash 配方(随机 anchor、位置衰减 γ≈5-7、KV-injection 5 层均匀采样)
- capture 点位已审计关闭(wave34b),采集管线无需改

## 预注册问题 3: 复训架构选择(DFlash2 vs Floodgates vs DSpark++)

| 候选 | 机制 | 成本 | 接受 len 上限 | 决策点 |
|---|---|---|---|---|
| DFlash2 复训 | block-8 并行 draft,selector 链 | 与 dspark-distill 同管线 | 4.9+(incoai 证据) | 默认项 |
| Floodgates LoRA | 单 loop 全参数+deep-KV 条件+mask token | 训练成本高(需 deep-KV 基建) | 理论上界最高但 Inkling 3-pass 结构上限 1.3-1.8× | 与 DFlash2 同数据 A/B,一刀见血 |
| DSpark++(DLoop/TreeSpark/DMTP) | 现有 DSpark 叠加免训练增益 | 零/低训练成本 | DLoop +5-41%(正交),DMTP +17-24% | 先行,不等复训 |

**决策规则**: 先上 DSpark++ 免训练增益(DLoop confidence-gated drafting + DMTP first-token anchoring——都是推理侧改动,在 infra 阶段尾巴就能做);复训立项时 DFlash2 vs Floodgates 在同一 tap 数据集上对比接受率/成本,胜者进 serve。

## 预注册问题 4: selector 质量(最大的未开采余量)

oracle top-16 余量 6.79 vs 实际 4.27——**selector 只回收 1/5 余量,这是接受率最大的单点损失**。
- CoPyro(copy proposals 进 drafter mask inputs):+2-5%,零训练,可与 INK_COPY_PROP 组合
- TreeSpark(DSpark 直接升级,+23-32% 接受 len,无额外 target forward):训练侧候选
- NarrowSpec(draft 宽度可减半/四分之一):省 verify 成本
- 测量纪律: 任何 selector 变更必须过 target-regenerated baseline 对照(fancy objectives 在该基线上缩水到零的教训,wave32)

## 预注册验收门(全是 canonical bench,不是短 JSON)

draft 阶段任何产物上线前:
1. **spec-check BITWISE-EXACT**(铁律,greedy verify 下输出与无 draft 完全一致)
2. **接受 len 在 sharegpt+wildchat 真实流量**上测量(不是合成 benchmark)
3. **tok/s 端到端**: prose/code 双域,必须显著超过 no-spec(31 tok/s)和现状(42 tok/s)
4. **termination-rate 不劣化**(wave32 验收要求)
5. GSM8K/MATH-500 canonical 复测(quality 零回退)

## 不做清单(已判死,勿重启)

- ngram/history drafting(真实流量实测死路)
- 固定深度 drafting(prose 上 25.78→22.90 回归)
- host-side verify + rollback(系统性分布错位)
- 温度后校准(greedy verify 下 argmax-invariant,已判死)
