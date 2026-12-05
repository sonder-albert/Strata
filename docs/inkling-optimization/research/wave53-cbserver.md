# Wave 53 — Continuous batching / serving 吞吐的生产级证据

调研日期:2026-12-03 · 预算:10 次 web 搜索(实际用 9 次,第 10 次留给后续)
证据基线:nanoattention `56a44b9`(2026-12-03 克隆)、Strata `inkling-metal-opt` 本地代码与 `docs/inkling-optimization/`、vLLM / SGLang / Sarathi-Serve / SpecDecode-Bench / vllm-mlx / oMLX 公开文档。

---

## 1. 先修正问题的前提:152 tok/s 不是 batching 数字

这是本次调研最重要的一条,也是唯一会改变 cb-server v2 方向判断的一条。

nanoattention 仓库自己的设计文档写着:

> "One sequence at a time; no multi-row padded batches."
> — [docs/MEGAKERNEL.md §8 Limits](https://github.com/justrach/nanoattention/blob/main/docs/MEGAKERNEL.md)

旋钮表里更直接:

> `batch` | 1..4096 (default 64) | token rows per prefill forward; **decode is always 1 row**

也就是说,nanoattention **根本没有 serving 层的 continuous batching**。它的 152 tok/s 是**单序列 + dflash2 投机解码**,由三块叠出来:

| 组成 | 数字 | 出处 |
|---|---:|---|
| base(无投机,单序列) | **59.82 tok/s** | `benchmarks/inkling-eval-v034-idle.json` 中 `arms.base.decode_tok_s` |
| draft(投机,同一任务) | 132.97 tok/s,mean_step 3.96,accept 0.702 | 同上 `arms.draft` |
| 加权全任务 | **152.21 tok/s**,mean_step 4.629,accept 0.759 | 同上 `summary` |
| 16K 实际上下文(调优档) | 166.83 tok/s | [docs/SPECULATIVE.md](https://github.com/justrach/nanoattention/blob/main/docs/SPECULATIVE.md) |
| 真实五轮 agent 流量 | **22.83 tok/s** | 同上,"history drafts had poor acceptance" |

所以正确的对照不是 "152 vs 40",而是:

- **单序列 base:59.8(M3 Ultra,819 GB/s)vs 你们 31(M1 Max,400 GB/s)**。按带宽归一 `59.8 × 400/819 ≈ 29.2`,和你们的 31 基本重合。
- **单序列 spec:152(M3 Ultra)vs 你们 42(M1 Max)**。带宽归一 ≈74,差距来自 acceptance 长度(他们 mean_step 4.63,你们约 2.5)和每步固定开销,不是 batching。
- **聚合 40-50 tok/s** 是"4 条流各掉到 10-12"的结果,不是"批处理把 31 抬到 40"。

你们自己的 wave33 已经下过同样的判决("152 是 M3 Ultra 数字,带宽归一到 M1 Max ≈29-32,禁止横向引用")。本报告的任务不是重复它,而是回答:**既然单序列已经同效率,那 4 倍差距的叙事该换成什么,以及 cb-server v2 的三个特性还剩多少价值。**

### 1.1 它到底怎么做到的(kernel / layout / batch 结构)

- **执行结构**:24 个物理层展开成 48 个 visit(loop 层重复访问),每个 visit 有独立 KV 和 conv 状态;专家权重 **NVFP4/MXFP8 原地读取**,不转置、不重打包。([MEGAKERNEL.md "Inkling 2 Mini"](https://github.com/justrach/nanoattention/blob/main/docs/MEGAKERNEL.md))
- **dispatch 压缩**:`inkling.json` preset 把 decode 的 dispatch 从 1,643 降到 **1,259 每 token**,prefill 从 1,874 降到 1,869;手段是 projection 融合(q/k/v/gate 共用一次 launch)、GLU 融合、norm 三连融合、conv 融合、`d2_gate` host 侧门控、`concurrent_scratch` 去 barrier。
- **单周期单 wait**:host 每步只同步一次,accept 在 GPU 上算(argmax + 有限性检查),commit/propose 接力;这是他们 152 的主要工程来源之一。
- **batch 结构**:prefill 有 batch(默认 64,最大 4096),decode **永远单行**。所以它的"batching"只是 prefill 的行并行,和 vLLM 的 continuous batching 不是一个东西。
- **没有的东西**:paged KV、prefix cache、slot 调度、preemption、多序列 KV 隔离。它的 `nano session` 只做单序列快照。

### 1.2 "token-identical" 的证明强度:比听起来弱

三点必须分清:

1. **benchmark 的 Parity 列 = 贪心 token ID 相同 + logit 容差**,不是 bit-exact。`docs/MEGAKERNEL.md` 给的验证口径是 `atol=0.125, rtol=0.005`,而且**对 MLX 的 parity 是失败的**:

   > "the third generated token differed and the maximum logit difference was **0.429**, outside the fixed `atol=0.125`, `rtol=0.005` gate. The reference comparison should therefore return nonzero."

2. **bit-identical 只对特定 knob 集合成立**。Qwegn 那 6 个优化相对 pre-Qwegn 是 `max_abs = 0.0, rms = 0.0`(560 个真实 token、feed=1/8、top-1 和 greedy 全匹配)。这是"同一算术顺序下的重构",不是"和参考实现 bit 相同"。
3. **Lean 证明覆盖的是整数/索引/调度**,不是 Metal 浮点:

   > "It does **not** prove Metal execution, floating-point parity, the history draft's quality, or speed."

这对你们的启示很直接:**byte-exact 只能靠"同一 reduction order + 同一 batch 组合"来保证,不能靠容差**。你们 cut 0 记的 near-tie argmax flip(prob<0.4)正是这条边界的现实版,而且它是所有 merged-pass A/B 的前置条件。

---

## 2. 权重带宽瓶颈下的 batching 经济学

### 2.1 公开的 Apple Silicon 曲线:5 并发只有 1.5–3.4×

vllm-mlx 在 **M4 Max 128GB** 上给了一张可复现的表(5 并发请求,不是 8):

| 模型 | 单请求 | 5 并发 | 加速 |
|---|---:|---:|---:|
| Llama-3.2-1B-4bit | 299.1 | 613.0 | **2.05×** |
| Llama-3.2-3B-4bit | 137.6 | 208.1 | **1.51×** |
| Qwen3-0.6B-8bit | 328.1 | 1111.8 | **3.39×** |
| Qwen3-30B-A3B-4bit | 98.1 | 233.3 | **2.38×** |
| Qwen2.5-1.5B-4bit | 196.9 | 322.2 | **1.64×** |

来源:[vllm-mlx continuous-batching guide](https://github.com/waybarrios/vllm-mlx/blob/main/docs/guides/continuous-batching.md)

规律很清楚:**模型越小、越 compute-bound,批处理收益越大;3B 级 dense 只剩 1.5×**。Inkling-2-Mini 每 token 激活约 4B 参数(48 visits × top-8/128 experts),量级在 3B 与 30B-A3B 之间,预期收益 **1.5–2.5×**,不是 4×。

### 2.2 你们自己的 M1 Max 曲线:1→8 是 2.6× 上限,serve 只兑现 1.3–1.6×

Strata 在 M6 / SQ-10 fp8 上的 `--bench` 实测(`docs/inkling-optimization/SKILL.md`):

| M slots | step | agg tok/s | per-slot |
|---:|---:|---:|---:|
| 1 | 27.2ms | 36.8 | 36.8 |
| 2 | 40.5ms | 49.4 | 24.7 |
| 4 | 61.5ms | 65.0 | 16.3 |
| 8 | 82.8ms | **96.6** | 12.1 |

拟合 `cost(M) = 19.3ms + 7.9ms × M`。这意味着:

- dense trunk 已经完全摊薄(如果不算 MoE,8 槽应该跑到 295 tok/s);
- 边际 7.9ms/token 全是 **MoE expert scatter**:39 个 loop visit × 每 token 约 8 个不同专家 × 约 156KB ≈ 48MB 额外 DRAM/token;
- 8 槽相对单槽 **2.63×**,4 槽 1.77×。

而真实 serve 流量(`SKILL.md` "Parallel slot scaling measurement"):

- solo 24–70 tok/s(内容相关)
- 2 streams on parallel=2:**39.5** 聚合
- 4 streams on parallel=4:**49.9** 聚合(+26%)
- 单流延迟从 67–71 掉到 59.8–66

**bench 的 96.6 和 serve 的 49.9 之间的差距,就是 cb-server v2 真正该关掉的口子**,不是"再加槽"。

### 2.3 为什么 MoE 的批处理比 dense 更差

MoE-Inference-Bench([arXiv:2508.17467](https://arxiv.org/abs/2508.17467),H100)的系统性结论是:**batch size、序列长度、FFN 维度、专家数**四者共同决定吞吐,MoE 的瓶颈不是"专家总量",而是**每次前向实际读到的专家权重**;论文把 pruning / fused MoE / 投机 / 量化 / 并行策略放在同一矩阵里比较,说明没有任何单一 batching 参数能救 MoE 的访存。

翻成你们的语言:**每 token 的字节数由"top-8 活跃专家"决定,不由"128 个专家总量"决定**;批处理只在多条流命中同一专家时才摊薄。你们实测的跨 pass 专家重叠 `p01=0.65/8`(接近随机 0.5),说明**跨 pass 去重(community 里的 XShare 类)上限很低**,这和 wave32d 的结论一致。

### 2.4 外部最佳实践:decode 优先,prefill 限块,不要指望"批得越大越好"

- vLLM 官方:**chunked prefill 打开时,`max_num_batched_tokens` 小(如 2048)ITL 更好,因为"fewer prefills slowing down decodes";大(如 16384)TTFT 更好**。([vLLM optimization docs](https://docs.vllm.ai/en/latest/configuration/optimization/))
- mlx-lm 的 `BatchGenerator`(Apple Silicon 上 vllm-mlx / oMLX 的底座)**先跑 decode,再单独跑一遍 prompt forward,而且 generation batch 满了就直接 early return,不处理 prompt**:

  ```python
  generation_responses = self._generation_batch.next()
  ...
  # Exit early because we already have our hands full with decoding
  if len(self._generation_batch) >= self.completion_batch_size:
      return prompt_responses, generation_responses
  ```

  来源:[mlx-lm/generate.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py) `BatchGenerator._next`

  这是 Apple Silicon 上最主流的 continuous batching 实现,它的选择是 **decode 与 prefill 分 pass,且 decode 优先**——和"merged verify during prefill"正好相反。

---

## 3. merged verify during prefill:文献支持"分块",不支持"同批"

### 3.1 vLLM:代价写得很明白

> "Smaller values (e.g., 2048) achieve better ITL because there are fewer prefills slowing down decodes. Higher values achieve better time to first token (TTFT)."
> — [vLLM optimization docs](https://docs.vllm.ai/en/latest/configuration/optimization/)

vLLM 的调度是 **decode 优先,prefill 吃剩余 token budget**;它把 prefill 塞进同一个 step 是为了**不让 prefill 无限期饿死**,不是为了省权重带宽。

### 3.2 Sarathi-Serve:chunked prefill 的收益是"容量",不是"每步更便宜"

Sarathi-Serve(SOSP'24,[arXiv:2403.02310](https://arxiv.org/abs/2403.02310))的摘要数字:

- 尾延迟约束下,相对 vLLM 的 serving 容量:**2.6×(Mistral-7B,A100)/ 3.7×(Yi-34B,2×A100)/ 5.6×(Falcon-180B + pipeline parallelism)**;
- 机制是 **stall-free batching**:把 prefill 切成 near-equal 的 chunk,把新请求加进 batch 而**不暂停正在进行的 decode**,从而"minimize the effect of batching on latency";
- 注意:摘要给的是**容量**,不是"每步更便宜"。

关键点:**它优化的是 tail TBT 和 goodput,不是"prefill 行顺带摊薄了 decode 的权重流"**。后者在带宽受限设备上不成立,因为 prefill 行本身就是带宽/算力大户。

### 3.3 SGLang:混批是默认关闭的开关

SGLang 的服务参数里,`--enable-mixed-chunk` 的说明是:

> "Enabling mixing prefill and decode in a batch when using chunked prefill."
> 默认值:**False**

而 `--chunked-prefill-size` 默认 **4096**,设为 `-1` 才关闭 chunked prefill。

来源:[SGLang server arguments](https://docs.sglang.ai/advanced_features/server_arguments.html)

这是本次调研里最直接的一条工程证据:**SGLang 把 chunked prefill 默认打开,但把"prefill 与 decode 同批"默认关闭**。也就是说,混批是一个显式策略,不是一个默认更优的架构。这和你们把 `INK_VERIFY_MERGE_PREFILL` 放在 env 后面的做法一致,区别是你们还没有 A/B 数据来决定默认值——而 SGLang 的默认值已经替它回答了。

### 3.4 投机解码与 batching 的交互:batch 一大,投机收益就没了

SpecDecode-Bench(MLSys 2026, Liu et al.)在生产级 vLLM v0.10.1.1 / H100 上测得:

- **验证阶段占总执行时间 42%–95%**,随模型规模和 batch 上升;
- Llama3.1-8B + GSM8K + EAGLE:batch 1 **1.73×** → batch 128 **1.21×**;
- Llama3-70B:batch 1 1.96× → batch 32 1.72×;
- SGLang 树式验证 k=21:batch 1 有 1.85×,**batch 64 在所有负载上跌破 1×**。

来源:[SpecDecode-Bench 解读](https://papers.lqhl.me/papers/SpecDecode-Bench-MLSys26)(MLSys 2026)

这条对你们最要命:**8 槽 merged verify 的 acceptance 会随 batch 下降,而 verify 行成本随 batch 上升**。也就是说,merged verify 的收益曲线是"两头挤压"的,不是单调的。

### 3.5 对你们的直接结论

你们的 `n_pf == 0` 门(`cb-server-v2-design.md` 缺陷 1)造成的问题不是"没省带宽",而是:

> **任何一个 slot 在 prefill,所有 decoding slot 的投机全部停摆。**

1K token 的 prefill 在 500–750 tok/s 下要 **1.3–2 秒**,这 1.3–2 秒里所有 decode 流退回 plain decode(31 tok/s → 每流 ~10)。这才是 serve 流量 49.9 vs bench 96.6 的主因之一。

所以正确的修法是 **"prefill 不得阻塞 verify"**(时间片/优先级),而不是 **"prefill 与 verify 同一 forward"**(行合并)。前者有 vLLM(decode 优先)+ mlx-lm(分 pass)+ SGLang(混批默认关)三重背书,后者只有 Sarathi 的"容量"背书,且在你们的成本模型下收益为负(verify 行 15ms/行,prefill 行也在抢同一条 DRAM)。

---

## 4. Apple Silicon 上值得抄的 2025–2026 工作

### 4.1 oMLX:真正的产品化形态是"KV 分层 + 前缀缓存 + 第二台机器做 prefill"

oMLX(`jundot/omlx`,Apache-2.0)是目前 Apple Silicon 上工程完整度最高的 serving 栈:

- continuous batching 直接复用 **mlx-lm `BatchGenerator`**;
- **hot RAM + cold SSD 两层 KV cache**,上下文变化后仍可复用;
- **prefix cache / prompt-cache affinity**;
- **Prefill Accelerator**:把长 prompt 的前几层放到另一台 Mac 上跑,模型、cache、decode 留在本机——**明确支持 Inkling 2**;
- 针对 Claude Code 的 **SSE keep-alive**,防止长 prefill 期间客户端超时。

来源:[oMLX README](https://github.com/jundot/omlx)

这给出的产品判断是:**Apple Silicon 上的 TTFT 问题,2026 年的主流解法是"前缀复用 + 把 prefill 挪走",不是"把 prefill 塞进 decode 批"。**

### 4.2 vllm-mlx:把 vLLM 的调度语义搬到 MLX

它提供 `--continuous-batching`、paged cache(宣称 10+ 并发省 80%+ 内存)、MTP drafter,但 MTP 的使用条件非常保守:

> "The MLLM MTP verifier is used only when the active batch has **one request**, `temperature=0`, `top_p=1`, ... Requests outside that envelope fall back to the normal scheduler path."

来源:[vllm-mlx guide](https://github.com/waybarrios/vllm-mlx/blob/main/docs/guides/continuous-batching.md)

也就是说,连最激进的 Apple Silicon vLLM 移植,**多模态 MTP 验证也只在 batch=1 时启用**,其余情况退回普通调度。这和 3.4 的测量完全一致,也说明你们"8 槽 merged verify 默认开"是走在文献前面的——风险自负,必须自己测。

### 4.3 没有人在 Apple Silicon 上做"prefill+decode 同行"

mlx-lm 的 `_next`(4.1 引用)是 decode pass → prompt pass 两段;oMLX 继承它;vllm-mlx 继承它。**"merged verify during prefill" 在 Apple Silicon 生态里没有生产实现可抄。**

---

## 5. 对 cb-server v2 设计的修正建议

先给判决表,再展开。

| 计划特性 | 文献背书 | 本地证据 | 建议 |
|---|---|---|---|
| **PassComposer** | 有(vLLM decode 优先 / mlx-lm 分 pass) | cut1 只是 if-chain 重命名,无行合并;mock 34→39 PASS | **保留,但重定义 KPI**:唯一目标是"prefill 不阻塞 verify",不是"统一 row budget" |
| **merged verify during prefill** | 弱(Sarathi 背书容量,不背书同批省带宽) | 已在 `INK_VERIFY_MERGE_PREFILL` 后面,GPU A/B 未做 | **降级为 P2 实验**,先做非阻塞,再决定是否同批 |
| **copy-prop** | 条件性(nano 真实流量 22.8 tok/s 是反例) | 真实流量 bigram 重复 41.8%;gate 已有 | **保留 gate,不投入**;当 opportunistic 特性,不当主线 |
| **KV snapshot(SNAP)** | 无 | 已被 2026-11-29 分析推翻:rollback/pin 已够;conv state 14MB/position/slot | **删除**(preemption 时再议) |

### 5.1 PassComposer:方向对,但现在的 cut 顺序不产生收益

cut 1 的报告自己写了:**"no row merge across pass kinds (position-exclusivity unchanged)"**。也就是说它把 `if/else` 改成了 `PassStatus` 枚举,**调度决策的位置变了,决策本身没变**。这种重构的收益应该 ≈ 0(除了可读性),你们却把它排在 cut 1。

真正该先做的是 cut 3 的**语义**("drop the `n_pf==0` exclusion"),但 cut 3 的实现报告又说:那个 exclusion **早就在 `INK_SPEC_BATCH_PREFILL` / `INK_VERIFY_MERGE_PREFILL` 后面被去掉了**,cut 3 实际做的是 row-budget 共享。**三个文档对"cut 3 是什么"有三种说法**,这是当前最该修的设计债。

建议把 PassComposer 的验收改成三个可证伪的指标:

1. **prefill 期间 decode 的 ITL 不退化超过 10%**(对比无 prefill 的同一 slot);
2. **prefill 的 TTFT 不退化超过 10%**(对比独占 GPU 的同一 prompt);
3. **8 槽聚合吞吐 ≥ 单槽的 2.0×**(当前 bench 2.63×,serve 1.3–1.6×;2.0× 是两者之间的现实目标)。

达不到 3,说明问题不在调度器,在 expert scatter 或 acceptance,继续改 PassComposer 是浪费。

### 5.2 merged verify during prefill:先证伪"同批更便宜"

你们的成本模型已经给了答案的一半:

- verify 行边际 **~15ms/行**(M≥4,M1 Max);
- prefill 在 500–750 tok/s,即 **1.3–2.0ms/token**;
- 也就是说,**一行 prefill 比一行 verify 便宜一个数量级**。

把 prefill 行塞进 verify pass,**省下的是 prefill 自己那一行 trunk 读(1.3–2ms),付出的是 verify 窗口被拉长、acceptance 可能下降**。一行 verify 的边际成本是 prefill 行的 8–10 倍,所以"搭车"省下来的那点权重流,和它拖长 verify 窗口的代价不在一个量级。在 8 槽下这个交易大概率是负的。

可证伪的实验设计(建议直接做,不要再讨论):

- A 臂:`n_pf>0` 时 verify 暂停(现状);
- B 臂:verify 与 prefill 分 pass,但**同一 step 内背靠背**(非阻塞,不合并);
- C 臂:verify + prefill 同一 `forward_batch`(`INK_VERIFY_MERGE_PREFILL`);
- 指标:8 槽聚合 tok/s、decode p99 ITL、prefill TTFT、acceptance、byte-exact。

预期:A 最差(现状),B 最好,C 在中间或更差。**如果 B 已经拿到 90% 的收益,C 就不值得做。**

### 5.3 copy-prop:保留,但别把它当"更大收益点"

两个反例已经够了:

- nanoattention 的 n-gram history drafting 在真实五轮 agent 流量上只有 **22.83 tok/s**,而重复代码上是 166.83;
- 你们自己的结论:"history drafting is workload-luck"。

41.8% 的 bigram 重复率是**触发率**,不是**接受长度**。copy-prop 的正确姿势是:命中就替换 draft(你们已经这么设计),不命中就立刻回退到 DSpark,并且**永远不占 verify 宽度**。它是免费彩票,不是引擎特性。

### 5.4 KV snapshot:删掉

`cb-server-v2-design.md` 的 2026-11-29 更新已经自己推翻了:SNAP 只对 preemption 有用,而 conv state 是 **14MB/position/slot**(48 visits × (3×1024 KV + 3×2304 hidden) floats),64 位置一个快照就是 900MB/slot。你们现在的 rollback 只在 chain 长度内(≤16),不需要快照。

**这一项应该从 v2 范围里移除**,等真的做 preemption 再按"实测每位置成本"重新设计。

### 5.5 你们漏掉的更大收益点(按 ROI 排序)

**1)acceptance length,不是 batching。**
nanoattention 的 2.58× 全部来自 mean_step 4.63;vLLM 文档说投机是"medium-to-low QPS, memory-bound"的优化;SpecDecode-Bench 说 verify 占 42–95% 时间。你们自己的 EMAK 数据更直接:

> 固定 k=7 让代码变快但 prose 退化(25.78 → 22.90 tok/s);按 acceptance EMA 自适应 k 后,prose 26.15、code 28.61,退化消失。

这是**已经在手、只差默认打开**的收益。优先级应该高于任何调度器工作。

**2)prefix cache / KV 分层,直接打 TTFT。**
你们的 agent 流量有共享 system prompt;现在"per-slot lineage only,两个请求共享 system prompt 在不同 slot 上要重新 prefill"。[vLLM APC](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html) 和 oMLX 的 hot/cold KV 都证明这是 TTFT 的最大单点。cut 4 已经实现,应该**立刻上生产并测 hit rate**,而不是排在 cut 3 后面。

**3)减少每 token 字节数,不是换 kernel。**
先做一个必要的自我修正:nanoattention 的 prefill 是 1,219–1,530 tok/s(M3 Ultra),带宽归一到 M1 Max 是 **595–747**,和你们的 500–750 基本重合。**prefill 也已经同效率**,所以"SLC tile 打包"不是可抄的增量,它只是让 M3 Ultra 跑满了自己的带宽。

prefill 的真正杠杆是**减少字节**,不是换布局。你们 wave33 已经点到:unembed 是 **358MB/token**,是第二大字节流,32K vocab shortlist 的理论收益超过 SF4 trunk 整体。这条和 decode 共享收益,比任何调度都硬。

**4)host round-trip,不是 GPU 算力。**
nanoattention 的"accept 在 GPU、每周期单 wait"是单序列 152 的工程底座。你们 wave33 已经把它列为可移植项(P2)。在 8 槽下,host 每步要做 8 次 argmax + 8 次 commit,这部分开销会随槽数线性增长——**这可能是 serve 49.9 vs bench 96.6 的另一半原因**,值得用 TPROF 先量一次。

**5)重新评估 8 槽默认值。**
bench 上 8 槽 96.6,serve 上 4 槽 49.9。如果 8 槽在真实流量下只能拿到 2.0× 而不是 2.63×,那 **4 槽 + 更低 ITL + 更少 KV** 可能是更好的默认。vllm-mlx 的数据也显示 3B 级模型 5 并发只有 1.51×——**槽数不是免费的**。

### 5.6 建议的执行顺序

```
P0  numerics gate: 修 near-tie argmax flip(prob<0.4),否则所有 A/B 不可信
P1  acceptance: EMAK 默认开 + 按内容类型分档;测 mean_step 与 tok/s
P2  prefix cache: cut 4 上生产,测 agent 流量的 TTFT 与 hit rate
P3  non-blocking prefill: 时间片/优先级,让 n_pf>0 时 verify 不停摆(不合并行)
P4  merged prefill 实验: A/B/C 三臂,只在 P3 收益不足时做
P5  每 token 字节数:unembed 32K shortlist / LSA(先测 KLD 与 top-1)
P6  KV snapshot / preemption: 移出 v2,单独立项
```

一句话总结:**cb-server v2 现在的三个特性里,PassComposer 是"对但没用",merged verify 是"有风险且收益存疑",copy-prop 是"彩票";真正能把聚合吞吐抬过 60–70、并把 TTFT 砍下来的,是 acceptance、prefix cache 和 prefill 不被阻塞。**

---

## 附:关键来源清单

1. nanoattention 仓库(commit `56a44b9`,2026-12-03):<https://github.com/justrach/nanoattention>
   - `docs/MEGAKERNEL.md`(单序列限制、decode 1 row、knob 表、dispatch 数)
   - `docs/SPECULATIVE.md`(166.83/139.41 tok/s、22.83 真实流量、验证边界)
   - `benchmarks/inkling-eval-v034-idle.json`(152.21 / mean_step 4.629 / accept 0.759)
2. vLLM optimization docs(chunked prefill 的 ITL/TTFT 取舍):<https://docs.vllm.ai/en/latest/configuration/optimization/>
3. vLLM speculative decoding docs(medium-to-low QPS / memory-bound):<https://docs.vllm.ai/en/latest/features/speculative_decoding/>
4. Sarathi-Serve,SOSP'24:<https://arxiv.org/abs/2403.02310>
5. SGLang server arguments(`enable-mixed-chunk` 默认 False、chunked prefill 默认 4096):<https://docs.sglang.ai/advanced_features/server_arguments.html>
6. SpecDecode-Bench,MLSys 2026(verify 42–95%、batch 侵蚀投机收益;经二手解读页转引,原文未开放获取):<https://papers.lqhl.me/papers/SpecDecode-Bench-MLSys26>
7. vllm-mlx continuous batching(M4 Max 5 并发 1.51–3.39×):<https://github.com/waybarrios/vllm-mlx/blob/main/docs/guides/continuous-batching.md>
8. mlx-lm `BatchGenerator`(decode 先、prompt 后、early return):<https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py>
9. oMLX(continuous batching、tiered KV、Prefill Accelerator):<https://github.com/jundot/omlx>
10. MoE-Inference-Bench(batch/专家数/FFN 维度的吞吐矩阵):<https://arxiv.org/abs/2508.17467>
11. 本地证据:`strata-fork/docs/inkling-optimization/{cb-server-v2-design.md,passcomposer-cut1.md,passcomposer-cut3.md,SKILL.md}`
