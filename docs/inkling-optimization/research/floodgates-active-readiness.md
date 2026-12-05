# Floodgates ACTIVE 分支冷启动资产勘察 — 可执行性做实

日期: 2026-12-04。定位: wave54-floodgates-deepdive.md §3.1 ACTIVE 预案的落地尽调。fg-probe 未出数,本文档只做资产清点与成本重估,不构成点火建议。仓库: `~/dageno-modelbench/research/floodgates/repo/`(MisakiTaro0414/floodgates, Apache-2.0, 本地 depth-1 clone)。

标注: [代码] repo 源码事实 / [论文] 作者声明 / [实测] 我方测量 / [推断] 分析外推。

---

## 1. 论文配方的真实代码形态(先纠一个认知偏差)

README/scripts/train_ouro.sh 的论文配方是:

```
python train.py --k 12 --rank 64 --anchors 64 --no-state --no-noise --rounds-max 1 \
  --steps 32000 --batch 8 --lr 4e-4
```

`--no-state --no-noise --rounds-max 1` 三个旗标把 drafter.py 里的大量机制全部关掉: **论文版没有 flow matching、没有 noise interpolant、没有 state 跨轮 carry、没有多轮 refinement**。drafter.py 是作者的研究工作台(flow-matching/commit/gumbel/feedback 全是副产品实验),论文主结果就是最简形态:[代码 train.py, scripts/train_ouro.sh]

- slot 输入 = 可学习 mask 向量 m(零初始化)广播到 k 个 slot + slot 0 是刚 emitted 的 token embedding;
- 一次 forward:全部 slot 并行过 shared block 一遍,LoRA 只在 slot 行激活(context 行无 LoRA);
- loss = 每个 slot 对真值的 token 级 CE,prefix-decay 权重 w_j ∝ e^{-(j-1)/4},**纯 token 级监督,无 hidden-state distill、无 KL**;
- `--ctx-loop` 默认 None = slot attend final-loop 的 K/V;Raven 系加 `--shift`(next-token 对齐,k 个 mask 出 k+1 个 draft)。

Inkling 对应:**我们是 prelude-core-coda 结构(有 prelude/coda + attn_res),应对标 Raven 分支(train_raven.py + `--shift`),不是 Ouro 分支**。Ouro 是整体循环,Raven/Inkling 是核心块循环——slot 读取的是 core 输出经 coda 的 head。[推断]

## 2. 可抄清单(逐文件判决)

| 文件/类 | 行数 | 判决 | 说明 |
|---|---|---|---|
| `datagen/gen_data.py` (+build_mix) | 119+40 | **直抄,改两成** | 格式即我们要的 `{prompt_ids, output_ids}` jsonl;四域 prompt 构造(gsm8k 3-shot/math 4-shot/MBPP+CodeSearchNet/fineweb-edu)全实现。需改: 打 SGLang server → 打我们 strata serve 或云端 vllm 实例;Inkling chat template 段落要重写(参照其 gsm8kchat 分支的做法) |
| `drafters/drafter_raven.py` RavenSelfDrafter | ~400 | **结构直抄,层实现重写** | mask_emb 零初始化、LoRA 类(A 随机/B 零)、masks() block_diag 双向 slot attention、build_batch 锚点采样、prefix-decay CE、Markov head(mk_a Embedding + mk_b Linear 零初始化)——这些是**与模型无关的纯 PyTorch 逻辑,全部可搬** |
| `models/raven_min.py` RavenMin | ~300 | **必须重写** | 这是 Huginn/Recurrent-Llama 的最小实现。Inkling 差异面: MoE experts(128 选 8)、ShortConv 层、SWA 滑窗层、attn_res/message 跨 pass 门控、qk-l2-clip、final_logit_softcapping、3-pass core loop。**这是整个移植的最大工作量**——需要一个可微的 Inkling HF/torch 前向,而论文模型的 forward 是简单 dense decoder |
| `forward_context(keep_kv_loop=)` | ~30 行 | **概念直抄** | teacher-forced 一次 forward 攒 per-loop KV;Inkling 版要攒 pass-3(final)的 core KV。注意 Inkling 每 pass 有独立 KV cache,final-loop cache 就是 pass-3 cache,语义直接对应 |
| `train_raven.py` 训练循环 | ~200 | **直抄八成** | resume 机制、AdamW+sched、log jsonl、ckpt 全套。与模型无关 |
| `evaluation/eval_accept_raven.py` | ~280 | **参考重写** | 离线 acceptance 评测协议;我方验收必须在 merged-verify 内实测,离线只作训练期监控 |
| `engines/`(全部) | ~2000 | **不抄** | CUDA/Triton/catlass 推理引擎,与我们 Metal 部署无关 |
| `baselines/` | — | **不抄** | LoopSpec/WaveFront/DAS 对照实现,已在论文数字里 |
| HF pretrained drafters | — | **不可用** | 全部是 Ouro/Raven/Huginn 权重,无 Inkling |

**关键架构差异——MoE 的 LoRA 挂点问题(论文没有答案)**: 论文模型的 FFN 是 dense MLP(gate/up/down 三个投影),LoRA 直接挂。Inkling 的 FFN 是 128 experts × top-8 MoE,full coverage 意味着 12 物理层 × 128 experts × 3 投影 = 4608 个 LoRA 挂点,rank-64 时**仅 FFN 部分就 ~2.4B 参数**——比论文全部 drafter 参数(60-121M)大 20-40 倍,完全破坏"轻量 adapter"前提。[推断]

对策选项(按推荐排序):
1. **只挂 attention(q/k/v/o)+ router,experts 不动**: 12 层 × 4 attn 投影 × 2 × 2304 × 64 ≈ 28M,加 router/mask_emb/Markov ≈ **~30M 级**。赌的是跨位提取能力主要在 attention 的 cache 读取路径——门 B 证据(deep cache 0.95 可读)支持这个赌注:信息已在 cache 里,缺的是"怎么读",不是"怎么算"。
2. attention + 共享投影位置(若 Inkling experts 有共享分量,config 显示 n_shared_experts=0 — **没有**,此选项不存在)。
3. 每个 layer 只给 top-N 常驻 expert 挂 LoRA —— 引入 routing 依赖,训练/部署语义复杂化,不推荐首发。
4. **rank-32 全身缩水版**作 cheap-leg 对照(论文 ablation 说掉点,但我方起点高)。

**首发建议: 选项 1(attention-only LoRA, ~30M)为主腿,论文 full-FFN 的期望值不可达,穷举无意义。这是与论文配方的实质性偏离,必须在验收门里用 τ 数字自己证明自己。**

## 3. 数据通路 verdict: **够启动,不够达标**

**好消息——监督信号形式**: 论文训练是纯 token 级 CE,**不需要 hidden states、不需要 logits distill**。数据就是 `{prompt_ids, output_ids}` 的自生成序列。[代码 train.py loss][论文 §7.2]

**我方已有资产的盘点**:

| 资产 | 内容 | 能否用 |
|---|---|---|
| `/tmp/traj_*.jsonl`(INK_TRAJ_LOG) | prompt_ids + gen_ids,temp 0.6,gsm8k/ctrlgate/hybrid 各几百条 | **格式对**,量差 2 个数量级,温度不是 greedy |
| `tinker-run8/trajectories/run10-format-step*.jsonl` | Tinker rollout 轨迹(训练侧,think_ids 完整) | 格式对但**是训练中的 policy 采样,不是 base 模型 greedy**——域不匹配(论文要求 target 模型自己的 greedy continuation) |
| run9 harvest | 同上 | 同上 |

**缺口清单**:
1. **量**: 论文 22K 序列(thinking 模型 9.5K),我方现有合规轨迹 <1K。需要一次专门的 datagen 运行:Inkling base(SQ-10 或 bf16)greedy 续写 GSM8K train(7.5K)+ MATH train(7.5K)+ 代码(3K)+ 散文(4K)。**这是一次 GPU 批量生成任务,成本估计: 22K 序列 × 平均 ~400 token ≈ 9M token,strata M1 Max ~40 tok/s 单流不现实;云端 A800/vllm bf16 批量 ~2-4h 量级。[推断]**
2. **格式转换**: traj jsonl → `{i, prompt_ids, output_ids}` 的论文格式是平凡脚本(prompt_ids 已有,output_ids = gen_ids,去掉非 greedy/非 stop-reason=stop 的行)。
3. **域配比**: 我方现有轨迹几乎全是数学。代码/散文两域完全缺失——而论文 ablation 隐含四域混合对泛化必要(BBH/代码 bench 的 acceptance 依赖)。
4. **hidden states 不需要** — 明确回答任务问题: **只有 token 序列就够了**,这是论文配方的设计优点(冻结模型自身提供 context KV,监督是纯 CE)。我方数据通路缺的纯粹是**量、温度口径(greedy)、域覆盖**,不缺任何信号维度。

verdict: **通路形式够用,存量数据不够。点火前必须安排一次 22K 规模的 greedy datagen,这是 ACTIVE 分支的第一笔确定性 GPU/云开销。**

## 4. 成本重估(诚实区间)

论文数字的分母: Ouro-1.4B(dense, 1.4B 参数, R=4) 6.3h@H200;Huginn-3.5B 14.7h@B300。32K steps × batch 8 × 64 锚点。

Inkling 的特殊性逐项修正:

| 因子 | 方向 | 幅度 [推断] |
|---|---|---|
| 模型更大(26.9B total 但 active 3.5B, frozen forward) | ↑ 成本 | forward 每 token 权重流量 ~Ouro-1.4B 的 5-8×(MoE total weights 主导 memory-bound 训练 forward) |
| **drafter 只有 1 个 core pass(不是 3)** | ↓ 成本 | 反传只过单 pass 的 12 层,计算量是论文 R=4 模型的 ~1/2 到 3/4(pass 数 3 vs 4) |
| context forward 无梯度(no_grad) | — | 与论文相同,不计入 |
| 64 锚点 × k+1 slots 的 CE + lm_head(201K vocab!) | ↑ 成本 | Inkling vocab 201K vs Ouro ~150K 量级,lm_head 是显著项;每 step slots = 8×64×9=4608 行 × 201K logits,fp32 CE ~3.7GB logits 瞬态——**需要 chunked CE 或 microbatch** |
| attention-only LoRA(选项 1) | ↓ 成本 | 反传不需进 experts 内部(但梯度链仍穿过 expert forward,内存不变,计算略减) |
| activation 内存与 loop 深度无关 | ↓ 风险 | 反传只需存 1 个 pass 的激活,不存在 3× 爆炸 |

**单卡时间估计(32K steps 全量)**:
- **A800 80G**: H200 的 0.5-0.7× 算力,MoE forward 更重 → **20-40h 单卡**。memory 可行性: bf16 权重 54GB + optimizer(adapter fp32 小) + 激活 microbatch 化后 10-20GB → **可行但紧**,batch 8×64 锚点大概率要拆成 micro-batch 2-4。
- **Kaggle T4×2**: 权重 54GB > 2×16=32GB(且 T4 实际 15GB/卡)→ **不可行,排除**。
- **Kaggle P100**: 16GB 单卡,同排除。
- **降级路径**: 16K steps(thinking 配方)+ k=8 + attention-only LoRA + 锚点 32 → 计算量约为全量的 1/4 → **A800 5-10h**,适合作为首个 pilot。

**附加开销**:
- datagen 22K 序列: 云端 A800 vllm bf16 批量推理 ~2-4h(可复用训练同一实例的开机时间)。
- **bf16 权重获取**: Inkling-2-Mini bf16 HF 权重 ~54GB,需下载到云实例(磁盘注意:本地 110Gi 不够,必须在云端做)。
- SQ-10 偏差配对评测: 训完后在本地 strata 实跑 acceptance(GPU 队列 1-2 腿)。

**总计(ACTIVE 全路径)**: A800 实例 ~25-45 GPU·h 主路径 + datagen 2-4h + 本地验收 2-4h GPU。pilot 路径(16K/k8/r32-ish)可压到 **A800 8-14 GPU·h 含 datagen**。[推断,置信度中等:最大不确定项是 MoE forward 在 PyTorch 非融合实现下的效率,论文 engine 是自写 CUDA 而训练是普通 PyTorch]

## 5. go/no-go 检查单(fg-probe ACTIVE 后点火前逐项核对)

| # | 检查项 | 状态 | 负责人建议 |
|---|---|---|---|
| 1 | fg-probe h1 ≥ 0.60 且 nd1 变体不矛盾 | 等探针 | leader 判决 |
| 2 | Inkling 可微 torch 前向(raven_min 等价物):MoE experts/ShortConv/SWA/attn-res/3-pass core,数值对拍 HF 或 vllm 参考输出 | **不存在,最大工程量,估 2-4 天** | 训练线 owner(需熟悉 inkling2 arch;vllm 69028 的 PyTorch 实现是最佳参照,已 merge 可抄) |
| 3 | LoRA 挂载面决策签字: attention-only(~30M) vs 含 experts(2.4B 不可行)——本文建议 attention-only + rank64/32 双腿 | 待 leader 决 | leader |
| 4 | datagen 运行: 22K greedy 四域序列(Inkling base,A800/vllm 或本地排队) | 未安排 | 云实例 owner;格式转换脚本是 trivial 配套 |
| 5 | A800 实例预算与窗口: 主路径 25-45 GPU·h 或 pilot 8-14 GPU·h | 未授权 | **用户授权项(付费资源)** |
| 6 | 训练 loop 移植: train_raven.py + drafter 纯逻辑(可抄 80%),接 #2 的前向 | 依赖 #2 | 同 #2 owner |
| 7 | SQ-10 配对验收协议: 同一 adapter 在 hf bf16 自评 vs strata SQ-10 merged-verify 实测 acceptance 对拍 | 协议未写 | 验收线 owner(复用 canonical dropdir) |
| 8 | merged-verify 挂载点 engine 改造: probe 行的训练后版本(读 adapter、替换零初始化 mask 为训后 m、Markov head 进 chain) | 仅在 ACTIVE 确认后启动,**engine 改动,不在本任务范围** | engine owner |
| 9 | 排期纪律确认: 排在 ctrlgate/engram/D-cut 收尾之后 | 既定 | leader |

**最少阻塞路径**: #2(可微前向)是唯一的长周期硬依赖;#4/#5 可以并行准备。若 #2 评估后发现工程量超过 4 天,建议先跑 pilot 规模验证 acceptance 上限再决定是否全量投入。

**no-go 触发器**: 探针 GRAY/CLOSED;或 #3 评估认为 attention-only 上限不足且 expert-LoRA 成本不可接受;或 #5 预算不批。

## Cross-links

`wave54-floodgates-deepdive.md` §3.1(ACTIVE 预案原案)/ `floodgates-analysis.md`(门 A/B 实测)/ `floodgates-maskrow-probe-design.md`(探针)/ `wave56-survey.md` §A2(浅深度训练降本——若 #6 启动可复用)
