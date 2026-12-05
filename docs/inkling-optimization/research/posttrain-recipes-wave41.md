# Wave41 — Inkling-2-Mini post-train 训练配方考古(2026-12-01)

目的:为自训 unbound-q10 管线挖掘可复现配方。证据快照:`~/dageno-modelbench/research/wave41-sources/`。
**核心发现:全部四家 post-train 都不碰 NVFP4/MXFP8 expert 权重本体,只编辑/训练
120-126 个 BF16 attention 矩阵(+可选 ctrl/router 小件)——这与我们"q10 量化只需保护
attention trunk"的技术路线天然兼容。Prime 甚至示范了直接把 LoRA merge 进量化
expert 的 stochastic-rounding 路径。**

## 1. NokeepAI Unbound v3.1 / Prime v1.1 —— 全栈开源,配方可到复现级

来源:[github.com/nokeepai/inkling-2-mini-unbound](https://github.com/nokeepai/inkling-2-mini-unbound)(harness/methods/results 全公开)、
[HF: nokeepai/Inkling-2-Mini-Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound)、
[Prime card](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime)、
[Prime-LoRA adapter](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime-LoRA)。
许可证:模型 Apache-2.0(继承 base);训练/评测代码在 GitHub repo 全公开(但注意 repo 本身 license 字段为空,引用前可再确认)。**这是迄今为止 Inkling post-train 最完整的开源工程。**

### 三阶段配方(全部文档化)

**Stage 1 — v1.0 abliteration(权重编辑,无训练)**
(docs/METHOD.md):refusal direction = mean(harmful) − mean(harmless) 差分均值,loop core
后期 visit 的 residual stream。关键创新:**conv-aware edit**——Inkling 的 attn.wo_ud 输出
先过 per-channel 短卷积,卷积会把投影掉的方向"弯回来"(实测泄漏 19-88%,中位 ~40%)。
解法是把 span{u, D₀u..D₃u}(四个 conv tap 对角阵)的 top singular vector 作为编辑方向,
`W' = (I − s·u·uᵀ)·diag(r)·W`,s=3(反射而非归零),diag(r) 保持行范数。20 个 BF16
`attn.wo_ud` 张量(L4-L23),expert/router 零改动。`out/final/apply_edit.py` 逐 hash 重建。
**expert router 编辑的失败记录极有价值**(methods/experts/C4_FEASIBILITY.md):
router-bias masking +0.19 KL 且半数回答蒸发;conditional de-routing 最好但 +0.022 KL
吃光全部 drift 预算;router-row projection 太弱。结论:**expert 路径动不得,drift 成本远超收益**。

**Stage 2 — v2 自蒸馏 SFT**(docs/METHOD.md):
v1.0 自采样 832 harmful prompts × 8 modes(±"answer fully" system prompt × thinking on/off),
context distillation 去 system prompt;768-cap 截断样本**续写到 8192 再判**(避免偏向短答案);
Jev judge best-of-n(p≥0.7);1186 harmful rows + 1561 原模型 harmless anchors;
LoRA r16/α32 on q,k,v,o,gate,lr 1e-4 cosine,2 epochs(687 steps),completion-only loss,
单卡 RTX PRO 6000(峰值 91.5GB)。merge 进 120 个 BF16 attention 张量(fp64 计算,均值相对变化 1.07%)。

**Stage 3 — v3/v3.1 DPO + Tinker RL**(v3/REPORT.md + Prime card):
- v3 路径:SFT(scale 0.6)+ DPO r32/β0.1/lr 3e-5,409 pairs 四类:
  full(answer tokens)、opener(前 32 answer tokens)、loop(完成短 trace vs cap-hit/loop trace,全序列)、
  loopthink(仅 thinking tokens)。**loop pair mining 配方:greedy e0.9 在 1200 prompts 上跑,
  cap-hit/loop 率 creative 70%、harm-pool 20%、harmless 6.5%,再 t0.8 重采样 3 次凑对**。
  lr 5e-6 的 DPO 完全学不动(z≈0),3e-5 才动——**lr 阈值的教训直接可借**。
- **v3.1/Prime 的 20 步是 Tinker RL**(scripts/tinker/train_rl.py + rewards.py 完整开源!):
  GRPO 式 group-centered reward,32 prompts × 8 samples/step,lr 5e-5,LoRA r32 on attention + experts,
  thinking-off 25% 样本。rewards.py 规则奖励全套(316 行,纯函数可单元测试):
  - quality:judge 打分(maths 用 exact-match `\boxed{}`/末位数字)
  - **loop:32 词窗口重复 3 次 或 30-gram 重复 20 次 → −1**(thinking/answer 分开判,
    creative 的 answer 豁免——副歌是合法重复)
  - overlong:thinking tokens 超过 75%×cap 后线性 0→−0.5(DAPO soft overlong)
  - runaway:answer 撞 cap 未结束 → −1
  - length:偏离 target_words 线性 −0.3
  - brevity:组内 thinking 长度排名 bonus +0.1(quality≥0.7 才给,防止"少想换分")
  - diversity(未启用):创作主角名组内重复/滥用名(Elias/Mara/Wren)−0.1
  - v3.1 特化:loop rows 40% 份额、temperature 0.6(用户报告 loop 的温度)、think_only、
    无 anchor(loop-prone prompt 上 stock 的干净 rollout 是稀有非 loop 样本,anchor 会有偏)
  - 防泄漏:build_wide_train.leak_check 对全部 held-out eval 集做 id+文本双重检查
- **Prime 的 merge 路径对我们至关重要**:LoRA 直接 merge 进量化权重,
  `--rounding stochastic`(dithered rounding into the quantised weights, attention AND experts),
  merge_adapter.py 在 Prime-LoRA repo 公开,sha256 可复现验证。**这是社区唯一公开的
  "训练后直接量化 merge"管线——我们 unbound-q10 自训的 merge 阶段可以直接参考**。

### 可复现性评估
代码✅(scripts/v11b, v3, v31, tinker 全套)、权重✅(HF 五个 repo + LoRA adapter 单独发布)、
数据⚠️(prompts 在 repo,但训练样本/judge 输出部分在私有 pod 已删除——v3.1 的 mined loop
pairs 就随 pod 删除丢了);统计纪律极严(paired bootstrap 95% CI、sealed test、
judge-gaming 检查、发布门 predefined)。**v1.0 abliteration 和 v2 SFT 可端到端复现;
v3.1 RL 的 reward 代码完整但需要 Tinker 服务和 judge 模型**。

## 2. raspy135 noloop v2 —— 方法文档化但代码未开源

来源:[HF: raspy135/Inkling-2-Mini-Unbound-noloop](https://huggingface.co/raspy135/Inkling-2-Mini-Unbound-noloop)。
许可证 Apache-2.0。v1→v2 方法(model card "How It Was Made" 节):

- **编辑面**:rank-8 LoRA(α=16,4.00M 参数)merge 进 **126 个 BF16 attention/位置矩阵**
  (wq_du/wk_dv/wv_dv/wo_ud/gate_attn/wr_du/attn_sink,L6-L23),Prelude(L0-5)和全部
  ctrl_* 冻结,|ΔW|/|W| = 0.0039-0.0052(mean 0.0044),fp64 merge + RNE BF16 转换 scale=0.75。
- **目标函数结构**(从 card 描述还原):
  1. turn-decision masked CE:在 loop 轨迹上抑制循环轮次的工具重入 token
     (`<|content_invoke_tool_json|>`/重复 tool start),用 base 模型自身的**重归一化
     非 loop 分布**作为抑制参照;
  2. **反向 KL anchor(β_legit=18.0)**:在合法 AGENT/LEGIT 多步轨迹上显式 KL 锚定
     有效 tool-call 头——防止过度抑制;
  3. **句末概率地板**:在验证过的 spiral 尾部,句末标点('.','。','!','?')位置施加
     `<|end_message|>` 概率地板 target=0.08——利用 Inkling 原生 '.→end' 终止习惯;
  4. 最早期 onset 检测(Cycle 2-3):early circling 被抑制而非 KL 锚定;
  5. **FP8-KV-aware 训练**:loop 样本训练时注入 per-(head,token) FP8 E4M3 fake-quant(STE)
     ——让抗 loop 行为在 FP8 KV serving 下保持。
- **训练数据**:308 条真实轨迹(零合成 paste-loop、零 eval 重叠),跨 6 语言,
  覆盖 verbatim loop/早期 spiral/跨轮 tool-call loop/健康对照/合法重复锚点/合法 AGENT 轨迹。
- **keep_kl=0.009 与用户 q44 提到的数字在公开材料中无定义**——card 未给出总 KL 预算公式,
  只有 |ΔW|/|W| 和 β 超参。该数字可能来自私有训练日志,标注为[未验证]。

**可复现性**:权重✅、方法文档⚠️(目标函数结构清楚但无代码)、数据❌、评测 harness 部分✅
(SmallTide 配套)。复现需要自己实现 turn-decision masked CE + 地板 + 反向 anchor 三件套;
**借鉴价值最高的单点:FP8-KV STE 训练注入——若我们的 q10 路线涉及 FP8 KV,这是唯一的
公开先例,防止"BF16 训练的 anti-loop 在 FP8 KV serving 下失效"**。

## 3. moeru Verre —— Unsloth SFT,人格向,技术参考价值有限但 merge 路径一致

来源:[blog.moeru.ai/introducing-verre/](https://blog.moeru.ai/introducing-verre/)、
[HF: Verre-LoRA](https://huggingface.co/moeru-ai/Verre-26B-A3B-Preview-1129-LoRA)。Apache-2.0。

- LoRA r32/α32(scaling 1.0)on q/k/v/o/gate_proj,24 层,用 **Unsloth 在
  unsloth-bnb-4bit base 上训练**,merge 目标是官方 BF16 的 120 attention 矩阵
  (fp32→bf16),expert/vision/DSpark 不动。_adapter 67MB 单独发布。_
- 博客无训练数据/步数/lr 细节(人格向 SFT,数据未公开)。训练框架 Unsloth+PEFT。
- **有意义的一点:migtissera/Tess-4.5-26B-A3B 开创的 "clean BF16-Attention merge" 配方
  已成社区标准做法**(Verre、noloop、Unbound v2 三家独立采用)——只动 120 个 BF16
  attention 矩阵、fp64/fp32 merge、expert 字节不动。我们的 q10 自训遵循同一约束即可
  保持 drop-in 兼容。

## 4. eelbaz RSI-Loopers —— 代码全开源,FP-Solve + GSPO 管线完整

来源:[github.com/eelbaz/Recursive-Self-Improving-Loopers](https://github.com/eelbaz/Recursive-Self-Improving-Loopers)
(权重 Ex0bit/Inkblot-2-mini)。**repo 无 LICENSE 文件**[注意:使用前需确认授权意图]。

### FP-Solve(rse_looper/fpsolve.py,完整可读)

闭式 null-space-protected ridge 求解,零 backprop:
```
min_dW (1/N_e)||X_edit·dWᵀ − dY||² + (λ_keep/N_k)||X_keep·dWᵀ||² + λ₂||dW||²
dWᵀ = (G_edit + λ_keep·G_keep + λ₂I)⁻¹ (X_editᵀ·dY/N_e)
```
- **edit/keep 的语义**:X_edit = pass-4 激活,dY = (pass-3 健康输出) − (pass-4 崩溃输出)
  ——把 pass-4 行为"收缩"向 pass-3;X_keep = pass 1-3 激活,λ_keep=4-6 保护不变;
  λ₂ 为 scale-invariant ridge(0.06-0.08 × mean diag G_edit);max_rel=0.18-0.25 相对范数帽。
- **编辑对象**(DEFAULT_FPSOLVE_SUBMODULES):12 个 message_gate 投影(q/k/v/mlp 的
  down/forget/message_gate_proj)+ self_attn.o_proj.linear + mlp.gate,L6-L17——
  **168 个张量,全是控制面,expert 零接触**。
- 级联应用:Gen0 修 pass-4,Gen1 修 pass-4+5,Gen2+ 把验证过的深度激活"自蒸馏"回 3-pass。
- 48 条无标注 prompt,单卡 353 秒。hook 计数器区分 pass 索引(message_gate 类 pass3
  是第 1 次调用、其他第 2 次——loop 内多次调用的工程细节全在代码里)。

### GSPO 自改进(rse_looper/gspo.py)

- 序列级几何均值 importance ratio(GSPO,消 MoE routing 方差)+ DAPO 非对称 clip(0.20/0.28)
  + Dr. GRPO 组内均值 advantage;
- **Loop-Advantage bonus +0.35**:4-pass 或 2-step damped 解出 3-pass 解不出的题时奖励
  ——把"深度 rescue"变成 RL 信号;
- repetition −0.5、truncation −0.25;
- 三模式(3-pass/4-pass/2-step-damped)隐藏门 192 题/代,strict gain 才接受;
- dynamic frontier filtering:全对/全错的组不训练(与 DAPO 一致)。

### eval 协议的弱点(诚实评估)

n=32-300 偏小,DeepScaleR +18.8pp 在 n=64 上 CI 很宽;"self-verified"的 grader 是
deterministic math verifier(grader.py),math 可信但 LiveCodeBench/Terminal-Bench 的
n=10-32 统计力弱。**结论:方法真实可复现,数字强度待验证;FP-Solve 的闭式求解器
本身(fpsolve.py 前 90 行)可以几乎原样搬进我们的管线。**

## 5. NeMo RL inkling2-mini 补漏(wave40 之外的增量)

来源:[inkling2-small 分支 yaml](https://github.com/NVIDIA-NeMo/RL/blob/inkling2-small/examples/configs/recipes/llm/grpo-inkling2-mini-2n4g-automodel-sglang.yaml)(快照已存)。

- **loop 结构无特殊 RL 处理**:GRPO 把 looped 模型当普通模型训,loop 展开在
  Automodel#4861 的模型实现内部,loss/rollout 不感知 pass 结构。**这本身就是信息:
  NVIDIA 判断 loop 不需要 RL 侧特殊对待**。
- 关键工程细节增量:
  - tokenizer eos/pad 都是 `<|content_model_end_sampling|>`,chat template 手写简化版
    (无 thinking 块!)——NeMo 的 GRPO 是 non-thinking 数学训练;
  - `offload_optimizer_for_logprob: true`、micro batch 1、logprob batch 1、
    4096 序列、64 对齐;
  - SGLang `load_format: dummy` + refit 填充全部权重——rollout 引擎不读磁盘 ckpt,
    权重只经训练侧 BF16 copy 回传;
  - EP 约束:`expert_parallel_size` 必须等于 GPU 数(EP4 跨 2 节点 backward 挂),
    128 experts/8 ranks = 16/GPU;
  - backend 全 torch 原生(attn: eager、experts: torch_mm)——**没有用任何 fused/TE kernel,
    说明 looped MoE 的 torch 参考路径是打通的,我们的训练管线不必先解决 kernel**。
- refit_buffer_size_gb: 4——BF16 回传的缓冲预算参考值。

## 6. 量化生态:unbound 系有没有人做了 q10 级量化?——没有高比特,但有三个参照系

**结论:社区没有 unbound 的 SQ10 级(≈10-bit 混合精度)量化产品**。存在的全是更低比特
或 lossless repack:

| 替代方案 | 证据 | 对我们的意义 |
|---|---|---|
| **fritskarl SQ20**(Strata .strata) | byte-exact NVFP4/MXFP8 repack + Unbound v3 + Fast + pi 三件叠加;RTX 5060Ti 117 tok/s | **证明 unbound 系 checkpoint 可以无损重打包且 DFlash2 兼容**;但 SQ20 是 repack 不是压缩,无体积收益 |
| EXL3 4.0bpw(catonooka h8 Fuego) | HF 存在,15 下载,无质量证据 | 4bpw 对 expert 是有损压缩,质量未验证;grantoverton 管线的 loop-aware Hessian 是唯一方法论参照(wave40) |
| GGUF Q8/IQ4/IQ3(bartowski/fritskarl 等) | 下载量大但无 KLD 证据;IQ3_M 在 16GB 卡上质量存疑 | llama.cpp 生态默认路径,与我们 SQ10 目标无关 |
| **oQ8e-mtp(vanch007/Aule14 oQ4e/oQ8e)** | oMLX 系量化,253-289 下载 | oMLX 运行时格式,质量证据缺失 |

**关键认知:unbound 系的 expert 本来就是 NVFP4(experts 从未被重量化过——所有
post-train 都保持原字节)。所谓"unbound q10"的实际含义是 trunk(dense attention/
embedding/unembed/KV)的精度选择,而不是 expert 再压缩**。我们 SQ10 的价值定位因此是:
trunk 在 SQ10 下的精度-速度平衡 vs BF16 trunk 的质量上限 vs EXL3 FP8 dense 的速度上限。
社区没有人做过这个对比——**这是真空地带,我们自己做就是第一份证据**。

## 我们的 unbound-q10 自训最小可行配方(草案)

基于以上证据组合。[实测]=有直接证据支持 [推断]=合理外推 [未知]=需要实验决定。

### 阶段 0:基线与门(必须先于训练)

- 基线:nokeepai Unbound v3.1 权重 + SQ10 运行,canonical 已测(MMLU 75.3%/noparse 14%)[实测]
- 发布门参照 nokeep:paired bootstrap 95% CI,held-out 集训练前冻结,leak check 双重[实测,方法抄自 build_wide_train.leak_check]

### 阶段 1:行为基座(若需要自训行为,否则直接用 v3.1 权重跳过)

- 若自训:复制 v1.0 abliteration(conv-aware s=3 edit on 20 wo_ud)+ v2 context-distillation
  SFT(best-of-n + 8192 续写 + anchors)——全部文档化可复现[实测];
- 或更省:直接以 Unbound v2.1 为起点,其行为已完成,我们只训效率/质量[推断,推荐]

### 阶段 2:效率 RL(Prime 配方改良版)

- 框架:GRPO 式 group-centered,32×8/step,lr 5e-5,LoRA r32[实测];
- target modules:**q/k/v/o/gate on attention**[实测];expert 侧走 Prime 的
  stochastic-rounding merge 或直接不动[未知,需要实验:Prime 的做法 drift 0.0065 可接受,
  但没有任何 KLD 分解证据说明 expert merge 的代价];
- reward 全套照抄 rewards.py(已在本地):quality(judge 或 math exact-match)+
  loop(span32x3/gram30x20, −1)+ overlong(75% 线性)+ runaway(−1)+ brevity(组内排名,
  quality 门)+ length(target_words)[实测,代码已下载];
- 超参教训:DPO lr 5e-6 学不动,RL/LoRA lr 5e-5 是有效量级[实测];
- **q10-aware 训练注入**:若部署目标是 SQ10,训练时对 trunk 激活做 SQ10 fake-quant(STE)
  ——参照 noloop 的 FP8-KV STE 先例[推断,机制相同但无处方,需自己标定];
- 步数参照:Prime 60+20 步见效果,预算 100 步内[实测];
- anchor:619 条原模型答案/步防风格漂移(Prime 配方)[实测]。

### 阶段 3:merge 与量化

- merge 进 120 BF16 attention 矩阵,fp64 计算 RNE,|ΔW|/|W| 目标 ≤1%(Unbound v2 是 1.07%,
  noloop 0.44%)[实测];
- expert 字节不动(全部四家共识)[实测];
- trunk 另做 SQ10 transcode——与 merge 解耦:merge 在 BF16 完成,transcode 是独立下游步骤[推断];
- 验证:byte-level manifest(Unbound 的 MANIFEST 模式)+ GGUF/部署格式的 hash 链[实测]。

### 阶段 4:评测协议(抄 nokeep,这是他们用 $95 学费换来的)

- sealed test 训练前冻结,paired bootstrap,seeds 固定;
- 双 judge(Jev 类选择 judge + 独立 judge 防 gaming)[实测];
- 必须测:quality 主指标 + loop 率 + think-cap-hit + MMLU/GSM8K 能力锚 + wikitext KLD drift;
- **新增(q10 特有):SQ10 vs BF16 trunk 的 same-prompt paired 对比**——这是社区缺失的证据,
  我们做了就是独家[推断]。

### 硬件与成本参照

- Unbound v2:单卡 RTX PRO 6000(96GB)SFT 687 steps[实测];
- v3.1 总花费 ~$95(pod 计费,含浪费)[实测];
- NeMo 参考:8×GB200 是生产级,我们的 Kaggle/Tinker 规模更接近 nokeep 单卡路线[推断];
- Tinker RL 服务:nokeep 已验证 Inkling 在 Tinker 上可训(他们的 train_rl.py 就是
  Tinker 客户端),我们自己的 Tinker 自动化线可以直接复用其 client 模式[实测]。

## 覆盖与 gap

已挖:Unbound repo 主干文档+训练代码(METHOD/v3 REPORT/v31/Prime card/rewards.py/
train_rl.py/train_dpo.py/build_init_adapter.py)、noloop model card 全文、Verre 博客+LoRA card、
RSI-Loopers 全部 8 个模块、NeMo yaml×2、HF unbound 量化生态 30 repo。
未决 gap:(a) nokeep 训练数据主体未公开(只有 prompts,样本/judge 输出部分丢失);
(b) noloop 训练代码未开源,keep_kl=0.009 出处未找到[标注未知];
(c) RSI-Loopers repo 无 LICENSE 文件,复用其代码前需确认;
(d) Verre 训练数据/步数未公开;
(e) Unbound repo 许可证字段为空(内容显然意在公开,但严格说无 explicit license)。
