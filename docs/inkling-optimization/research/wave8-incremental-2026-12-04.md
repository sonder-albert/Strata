# Wave 8 净增量扫荡 — 2026-12-03 之后(2026-12-04 凌晨)

检索日期:2026-12-04 03:40–04:15 CST。性质:只读研究,未改代码、未跑 GPU、未动队列/screen。
范围纪律:wave6/7/8-2026-12-03 + wave56-survey + wave7-floodgates-tala-molt 已入库的一切不重复;
只收 **12-03 之后的净增量** + 少量经核实确属**漏网**的条目(单独标注,与"新增"区分)。
方法:arXiv API(submittedDate 排序 + 日期区间语法,先 sanity 验证区间语法有效再采信零结果)、
GitHub API(认证通道,commit/PR/README 原文)、HuggingFace API(本轮可达)、web 搜索 2 次(预算内)。
arXiv `/new` 列表计数与 wave8 完全吻合(cs.CL 48+32+69、cs.LG 132+115+151),确认 12-03 期无漏扫。

---

## 0. 一句话总结

**论文侧零净增量(12-02 投稿截止后 arXiv 无一篇新索引);
社区侧一个大净增量——InkSplash/paperniuk Apple7/8 移植线把我们 M1 Max 的硬件天花板从
"31-42 tok/s(strata)"改写为"67-71 tok/s 已实测"(+ DFlash2,6 prompt 几何均值),
连同它公开的"测过并放弃"清单,是本轮最有价值的输入。**

---

## A. arXiv 论文:零净增量(负结果,如实报告)

- API 三族关键词检索(looped/recurrent-depth、speculative+looped、loop+inference)按
  submittedDate 排序,最新条目仍停在 12-02 批次(LoopD 2612.03418 / BiLoopFormer / Shallow-Training /
  Recurloop / DLA / Cadence / Far-Not-Just-Long)——**全部已入库**。
- 日期区间检索 `submittedDate:[202612030000 TO 202612060000]` 三族查询均为 0 命中;
  语法有效性经对照区间(12-01~12-03,返回 Cadence/LoopD 等 9 篇)验证,**零命中是真实空窗而非查询故障**。
- 机理上这是预期内的:arXiv 每日列表的投稿截止是前一日 14:00 ET,12-04 期列表(对应 12-03 投稿)
  在 12-04 09:00 CST 才放出,本报告完成于 04:15 CST——**覆盖缺口:12-04 期 arXiv 列表未扫**,
  下一 wave 第一件事就是补扫(cs.CL+cs.LG `/new` 全量 + 关键词复核)。

判决:论文潮在 12-02 达峰后 confirmed 暂缓,与 wave8"本轮波次已收官"的判断一致。

---

## B. 头条净增量:InkSplash/paperniuk Apple7/8 移植线 — 我们的硬件轴上的新标杆 ★★★

**属性:严格说不全是"12-03 后新增"(inksplash-m1 最后 push 12-02T18:49Z,撞线前数小时),
但 wave6/7/8/56 全部报告零命中(grep verified),属重大漏网,按"净增量补入"处理。**

### B1. wtfsayo/inksplash-m1 — M1 Max 67-71 tok/s,DFlash2,同芯片同模型 ★★★(本轮最重要)
- 来源:https://github.com/wtfsayo/inksplash-m1(★4,bench/inkling/README.md 全文已读)+
  上游移植 https://github.com/paperniuk/splash(★298,Apple7/8 专用 Metal kernel,12-02 merge 1.7.5-m1)
- 硬件:**Mac Studio M1 Max 32 核 GPU 32GB**——与我们目标档位完全一致(不是 M3/M5 外推)。
- 数字(单请求,netprojects MLX-4bit 权重 + incoai DFlash2 draft,runtime 自适应 verify 行数):
  - decode 六 prompt 几何均值 **67.1 tok/s(DFlash2)/ 60.8(DSpark)**,三次重复 67.1/68.0/71.2;
    分 prompt:rewrite 101.3(7.5 tok/cycle)、code 76.2(4.65)、math 77.1(4.44)、
    tool-call 71.4、7.2K 文档摘要 50.1、**T=1.0 开放聊天只有 42.9(2.10/cycle)**;
  - coding agent(pi 1.6.0,8 任务):DFlash2 8/8 通过、**81.5 tok/s**;DSpark 8/8、79 tok/s;
  - prompt 处理 59 tok→288 tok/s、7.2K tok→587 tok/s;
  - 长上下文(DSpark):64K 53.7→142s prefill、128K 36.1、256K 32.5 tok/s;
  - 正确性:22-token prompt 对 MLX-VLM **top-1 21/21 一致、mean KL 0.0012**;长 greedy ~97% token 一致(近 tie)。
- **58ms verify cycle 的成本解剖(6 行 verify,DSpark,2K ctx)**:
  expert 投影 26.4ms(gate/up 17.7 + down 8.7,~300GB/s over used experts)、
  dense 投影 7.2、attention 5.0、BF16 投影(主要 draft)3.2、输出头 2.2、draft scan 2.0、
  **conv+depth-mix+norms+routing 小 kernel 合计 12.1ms(21%!)。
- **"测过并放弃"清单(全部实测,逐条可对照我们的 backlog)**:
  1. verify 行数固定化输给 runtime policy(policy 15.9ms/tok vs 固定 6 行 16.0、8 行 18.4)——
     **行数自适应政策被独立复现为正确方向**;
  2. fused attention head 按 verify pass 计价:64K 下 code -10%、recall -8.5% ——负收益;
  3. decode attention 把 K/V 经 threadgroup memory 中转:3.57→5.34ms ——**更慢**(M1 代不适用);
  4. attention split 64→256:3% 以内,平;
  5. **draft BF16 投影量化到 4/8 bit:接受 token 变少,真实 A/B -0.8% 持平——与 nanoattention/MTPLX
     "draft 量化是纯利润"的结论冲突!**(见下"冲突登记");
  6. depth mixing 单 threadgroup/行或与下一 norm 融合:慢 1.0-1.3ms/cycle;
  7. 更宽 MoE/dense column tile(8 行):平或更慢。
- 判决:**ADOPT(立即,双用途)**。
  1. **作为对照标杆**:同芯片(SQ-10 9.75GB vs 其 MLX-4bit ~13GB 权重,位宽不同但 DRAM 轴同族)
     31-42 vs 67-71 tok/s 的差距必须做一次归因分解——差在 kernel(expert 投影他们 300GB/s,
     我们 verify gather 什么水平?)、差在 verify 行数政策、还是差在权重位宽。
     这是当前唯一同硬件同模型、方法学严谨(三跑几何均值+per-prompt+token/cycle 分解)的对照组。
  2. **作为负结果清单**:其"测过放弃"表与我们 backlog 多条重叠——threadgroup KV staging、
     固定行数、wide tile 的死刑可以直接收下,省掉重复实验。
  3. paperniuk/splash 的 Apple7/8 专用 kernel(precise RoPE 仅 Apple7/8、PQ2_0 decode 提速、
     GGUF repack switch)**证明 M1 代 GPU 需要与 Apple9+ 不同的算术路径**——strata 若一直按
     M3+ 假设写 kernel,这可能是 31-42 vs 67-71 差距的最大单一来源假设,优先验证。
- 最小实验设计:**不做新训练**。第一步入库级对照——同一台 M1 Max、同一 prompt 集(直接用其
  bench/inkling/decode_bench.sh 的 6 prompt)、strata SQ-10+DSpark 现状 vs inksplash 数字并排,
  逐 prompt 比 tok/s 与 token/cycle,半天工作量,产出"差距归因矩阵"(kernel/位宽/政策三轴)。
  预注册判读:若我们 token/cycle 相当但 tok/s 差 1.6×+,瓶颈在 cycle time(kernel/位宽);
  若 token/cycle 差,瓶颈在 draft 质量/verify 政策。
- 注意边界:其 T=1.0 开放聊天只有 42.9 tok/s(接受率 2.10/cycle)——**67-71 是混合负载几何均值,
  采样高温负载的真实增益要打六折**;引用数字时必须带负载口径。

### B2. 冲突登记:draft 量化到底伤不伤接受率?
- nanoattention(默认 dflash_quant q8,6/6 parity)与 MTPLX(draft-only 量化头)说"纯利润";
  inksplash-m1 实测"4/8-bit draft 量化 → 接受 token 变少,真实 A/B -0.8% 持平"。
- 判决:**TEST(我方仲裁)**。这不是文献噪声,是"draft 分布偏移 × verify 政策"的交互变量:
  行数自适应的引擎里,draft 轻微失准不只降接受率,还改变 runtime 选行——二阶效应。
  我们 DFlash2 重训配方里若考虑 draft 侧低比特化,必须先做 acceptance×rows 联合 A/B,
  不接受单侧 parity 证据。成本:零(推理侧开关实验),但排在 cb-server 之后。

---

## C. HuggingFace 生态增量(HF API 本轮可达,wave8 的缺口补上)

### C1. kiteteam/Inkling-2-Mini-q2ia6-MLX — GGML 超低比特专家进 MLX 生态,9.18GB ★★
- 来源:https://huggingface.co/kiteteam/Inkling-2-Mini-q2ia6-MLX(created/modified 12-03,README 已读)
- 要点:面向 **16GB Mac** 的 loop-aware 混合精度:gate_up 专家 GGML IQ2_XXS(256-weight block
  Hessian-GPTQ)、down_proj 分层 3bit/Q2_0/NVFP4 原生、attention+sconv 保 6bit、lm_head 6bit;
  **9.18GB(比 BF16 少 10.41GB)**,64K context + 4-bit DFlash2 drafting 装进 16GB Mac 的 11.6GB
  GPU 预算;质量 **KLD 0.0722、top-1 89.0%**,181-case agent eval 68.8% pass。
  注意:**IQ2_XXS/Q2_0 解码 kernel 在 Kite 应用的 `MLXLMCommon/GGML` 里,kiteteam 无公开 GitHub 仓
  (API 验证不存在)——kernel 不是开源件,标准 mlx-lm 加载不了这个格式**(q2a6 姊妹版可以但质量更差)。
- 判决:**TEST(格式设计)/ REJECT(kernel 不可得)**。增量价值有两点:
  1. **loop-aware 量化位宽分配表是公开的**(README 完整列出逐层位宽):looped core 出口层
     (layer 17)down_proj 保 NVFP4、外圈 down_proj 可压 Q2_0——**"3-visit 层的出口投影最敏感"
     这个分配先验与我们 SQ-10 的位宽表可直接对照**,若一致则互证,若不一致值得复查;
  2. KLD 0.0722 @ 2-bit 专家证明 sub-4-bit 混合精度的质量地板比想象低——但 oMLX 已把
     verify-gather 跑到 2-bit(wave8 #1),正确性闸门先例存在。
  最小实验:零成本对照——把其逐层位宽表与 SQ-10 transcode 表并排 diff,30 分钟;
  若要在我们引擎复现 IQ2_XXS 格式,需要先解决 kernel(成本另计,不推荐当前做)。

### C2. harness-hub/Inkling-2-Mini-codex-adapted + netprojects LayerFit 合并量化家族 ★
- 来源:https://huggingface.co/harness-hub/Inkling-2-Mini-codex-adapted(TRL GRPO LoRA)+
  netprojects/Inkling-2-Mini-codex-adapted-LayerFit-MLX-{2,2.5,3,4}bit(12-03 发布)
- 要点:面向 Codex CLI 的 RL LoRA——**SWE-bench Pro 74.0% vs base 66.0%,输出 token 数 -33~44%**;
  LayerFit 版把 LoRA merge 进 96 个 BF16 attention 张量再重量化,文本版 2-bit 可跑通工具调用 smoke。
- 判决:**记录在案(训练侧)/ TEST(合并量化工艺)**。对推理速度无直接杠杆
  (token 数减少是 agent 效率不是 tok/s);但"LoRA 先 merge 进 BF16 再 requantize"的工艺
  对我们 ctrlgate/sidecar 权重未来发布有直接参考价值——避免双层量化误差叠加的正确姿势。
  另注意:它与 wave8-B2 的 pi-adapted 是两个独立的 RL 适配——**Inkling agentic RL 适配
  已进入多发期,我们 ctrlgate 训练的外部对照组越来越丰富**。

### C3. AMD Loom/Strix Halo 性能包 — 非目标硬件,但对照表方法论可借 ★
- 来源:loom-fun/unsloth-Inkling-2-Mini-loom(HF,12-03,22K 字符 README 已读)+ 独立印证
  (llamaperf.com 快照、awesome-local-inference-recipes)
- 数字:Strix Halo(Ryzen AI Max+ 395,Radeon 8060S)loom vs llama.cpp ROCm:
  decode 2k 57.3 vs 37.2(+54%)、32k 52.6 vs 28.5、code prompt 102.8 vs 37.2;
  prefill 2k 2502 vs 564(+344%);draft 接受率 70%。
- 判决:**REJECT(硬件)/ 记录(方法论)**。AMD 统一内存带宽(~256GB/s)与 M1 Max(~400GB/s)
  不同档,数字不可外推;但其**"同引擎同权重 vs llama.cpp 逐行对照 + draft 深度各取最优 + ±3%
  噪声带判平"的对照协议**是我们做 B1 归因矩阵时可直接抄的严谨模板。

### C4. 其他 12-03 HF artifacts(快速判决)
- parth-thakre/Inkling-2-Mini-DFlash2-EXL3-8.0bpw:DFlash2 draft 的 EXL3 量化独立 artifact——
  **standalone drafter 分发模式再添一例**(wave56-B4 模式确认),无需行动。
- aashr-n/looped-lens-inkling2-mini / amrsobhy/inkling2-mini-looped-tuned-lens:
  per-pass tuned-lens 可解释性 artifact(Looped Lens 系)——对 ctrlgate 诊断有潜在价值
  (各 pass 读出分布的现成探针),但 README 不可达(空仓库?),**WATCH 降级为记录**。
- abliterated/uncensored/hermes/mimic-human 微调与 GGUF 转换群:质量/审查方向,与推理速度无关,REJECT 从略。
- GLM-5.4:HF 无新 artifact(最新仍是 11-30 的 jm2787 复刻),**负结果**。

---

## D. GitHub 生态增量(12-03T00Z 之后,认证 API 核实)

### D1. llama.cpp upstream #33507 — CUDA 向量化 Inkling depth_mix(float4)★
- 来源:https://github.com/ggml-org/llama.cpp(commit 12-03T06:35)
- 判决:**记录/互证**。CUDA 侧优化不可移植到 Metal,但**上游已把 Inkling 特定 kernel 优化
  作为常驻工作负载**——#32695(open looped arch,仍 open、一周无进展)的窗口判断维持 wave8 结论:
  我们 PR 切入点不等上游。depth_mix 被上游单独向量化也侧面确认它是值得专门优化的热点
  (对照 inksplash 成本解剖:conv+depth-mix+norms 小 kernel 合计 21% cycle time,方向一致)。

### D2. hillclimb iter-053→055(12-03 内)——方法论不变,证据等级不变
- iter-053 Wave 8 live H100(CFS 53.58→55.52)、iter-054 9,180-eval 5-arm falsification +
  Omni-13D-v1、iter-055 12,852-eval 7-arm + LieSOd-Triad-v1 shared-pivot R=16。
- 判决:**WATCH 维持,数字不采信**(同 wave8:单作者 write-once JSON,无第三方复现)。
  增量信息:迭代节奏在加速(一天三 iter)且转向"公开证伪协议"(falsification arms)——
  方法论在向可验证化演进,若 iter-055 的 12,852-eval 数据公开可复算,证据等级可上调半档;
  下周复查一次,仍无第三方复现就按 wave8 决议降为纯记录。

### D3. strata8gb(RT﻿X 3070 Ti 8GB 移植)活跃 —— 生态信号,无零件
- 12-03 当天 10+ commits:per-expert staging ring、all-layers self-test、roadmap 全闭环。
  "one-row-a-warp kernel 更慢已放弃"与我们 wide-tile 负结果(inksplash 同款)同族。
- 判决:**记录**。DFlash2 Q4 pack 外部流通确认;kernel 无 M1 可移植件。

### D4. 负结果清单(12-03 后零活动,确认)
- jundot/omlx:12-03T15:06 后无新 commit(0.8.5rc2 已发布,wave8 三个 perf PR 已在库);
- nanoattention、megakernel-zoo、mlx-lm、TrevorS/llama.cpp-inkling2、awesome-inkling、
  kjaanson/inkling-server、lithos-metal、vllm-rlt、whucs21Mzy/loopahead、hustvl/MoLT:零新 commit;
- Squidling:12-03 三个 commit 全是 release workflow + vision/Modality Bus(转向视觉确认,wave8 判决维持);
- TensorFold CMP-170HX:1 commit(benchmark 图表),无新机制。

### D5. 新仓扫描(12-03 创建,25 个 inkling 相关)快速判决
- lEWFkRAD/kiln(★1):Rust+CUDA SM120 从零引擎,Split-State Paged CoW KV +
  **Cross-Loop ResidualQuant INT2 KV 压缩**+ MoE expert overlay 热替换。设计文档级野心
  (Blackwell 专用),README 有完整 crate 架构但**无实测数字**——WATCH 降级为记录;
  其 cross-loop KV residual 量化思路与 LoopDelta-TQ 同族,若出数字再评。
- ben-ng/lmstudio-inksplash:LM Studio shim 让 InkSplash 在 LM Studio 内运行——
  **B1 引擎生态开始扩散的信号**,无独立技术内容。
- wthrajat/plan-then-stop:DPO LoRA 修 tool-call 失败(15.6%→0.5%),预注册+290-case 评测——
  方法学严谨(罕见),但属质量/对齐方向非推理速度,记录在案(训练侧可借其预注册协议模板)。
- edisonchan/Inkling-2-Mini-NVFP4-RTX-Spark、PlusTen-AI/Inkling-2-Small-TP2、
  Solar2004/inkling-models、shi3z/dualB60selfimproveInkling2:Windows-ARM/双 Spark/4GB 移植,
  非目标硬件或无内容,REJECT 从略。

---

## E. GLM-5.4 专项:部署生态增量,推理优化零新增

- arXiv:12-03 后零新投稿(负结果确认,区间查询验证)。
- **部署增量(web 检索,12-02~03)**:Mistral Cloud 将 GLM-5.4 作为 open-weight partner model
  上线 API;DigitalOcean 等同步跟进。**含义:looped 架构已进入主流 serving 云的常驻目录**——
  对我们是生态位证据(loop 模型的 serving 优化需求会持续存在,投入不浪费),无机制输入。
- 无新量化/bench/post-train 配方命中(负结果)。

---

## F. 汇总判决表(仅本轮净增量)

| # | 条目 | 判决 | 一句话理由 |
|---|------|------|-----------|
| B1 | InkSplash/paperniuk M1 Max 67-71 tok/s | **ADOPT(对照标杆+负结果清单)** | 同芯片同模型唯一严谨对照;31-42 vs 67-71 的归因矩阵是当前最高 ROI 的半天实验 |
| B2 | draft 量化伤接受率(冲突证据) | TEST(我方仲裁) | nanoattention/MTPLX 说纯利润、inksplash 实测持平偏负;二阶效应必须联合 A/B |
| C1 | kiteteam q2ia6 loop-aware 位宽表 | TEST(格式对照) | 逐层位宽分配与 SQ-10 互证/复查;kernel 闭源不可得 |
| C2 | codex-adapted + LayerFit merge-requantize | TEST(工艺)/记录 | LoRA 先 merge 再重量化是未来 sidecar 发布的正确姿势 |
| C3 | Loom/Strix Halo 对照协议 | 记录(方法论) | 同引擎对照+噪声带判平的协议模板,归零硬件差异后借用 |
| D1 | llama.cpp #33507 depth_mix 向量化 | 互证 | depth_mix/小 kernel 是热点获上游独立确认(inksplash 21% 佐证) |
| D2 | hillclimb iter-053~055 | WATCH 维持 | 证伪协议化是好迹象,仍无第三方复现 |
| D5-kiln | cross-loop ResidualQuant INT2 KV | 记录 | 设计同族于 LoopDelta-TQ,无数字不评 |
| — | arXiv 论文 / GLM-5.4 机制 / oMLX 后续 | 零净增量 | 负结果确认 |

## G. 行动建议(按 ROI 排序)

1. **最高优先级新增:B1 归因矩阵(半天,不占 GPU 训练队列)**。
   同机(M1 Max)同 prompt 集跑 strata SQ-10 现状 vs inksplash 公开数字,三轴分解
   (kernel 路径/权重位宽/verify 政策)。**若 Apple7/8 需要不同算术路径(paperniuk 证据)
   是主因,这是 1.6× 量级的免费杠杆,超过当前 backlog 上任何单项**。
   预注册判读规则见 B1 末节。
2. **零成本对照(30 分钟)**:kiteteam q2ia6 位宽表 vs SQ-10 逐层 diff;inksplash
   "测过放弃"七条 vs 我们 backlog 查重(threadgroup KV staging、wide tile、固定行数
   若还在我们计划里,直接划掉)。
3. **下一 wave 第一件事**:补扫 12-04 期 arXiv `/new`(09:00 CST 后放出),
   本报告的覆盖缺口即在该处。
4. 维持不动:hillclimb 观察降级倒计时、llama.cpp PR 切入点不等上游、
   LoopDelta-TQ 归档、LoopCD 封存。

## 覆盖缺口(诚实声明)

- **12-04 期 arXiv 列表未扫**(放出时间 09:00 CST,本报告完成于 04:15 CST)——这是结构上
  无法避免的窗口,不是执行遗漏;12-03T14:00 ET 后投稿的论文全部落在其中。
- **X/Twitter 无检索通道**:社区讨论仅靠 GitHub/HF/web 间接覆盖;InkSplash 这种低曝光高价值
  项目(★4)正是 X 通道缺失会漏掉的类型——本轮能捕到它是因为 lmstudio-inksplash 新仓间接指路,
  有运气成分。建议下一 wave 把 awesome-local-inference-recipes 的 speed 表纳入固定扫描入口
  (本轮已验证其维护质量:带硬件/协议/来源分级)。
- kiteteam/Kite 应用闭源:GGML kernel 细节不可得,q2ia6 复现路径断在 kernel 层。
- hillclimb 全部数字仍是单作者自证,本轮未做独立复算。

## 检索执行记录(可复核)

- arXiv API:关键词检索 3 族 × submittedDate desc、日期区间 3 组(+ 语法 sanity 对照组 1 次),
  全部原始响应本地验证;`/new` 列表 cs.CL/cs.LG 计数与 wave8 核对一致。
- GitHub API(认证):13 个在库仓 commits-since-12-03 + llama.cpp PR 状态 + 新仓搜索
  (inkling created:>=2026-12-03,25 命中)+ inksplash/paperniuk/kiteteam 专项。
- HuggingFace API:search Inkling-2-Mini by lastModified(30 条)+ 6 个 artifact README 原文。
- web 搜索 2/10 预算:Loom Strix Halo 印证(命中 llamaperf/awesome-recipes)、GLM-5.4 动态
  (命中 Mistral Cloud 部署)。未用额度 8 次——净增量窗口太小,继续撒网边际收益低于噪声。
- 证据性质:[官方证据]=README/release/API 原文;[作者声称]=自报数字未第三方复现
  (inksplash 全部速度数字属此类——但方法学披露完整,可复现脚本公开,证据等级高于 hillclimb)。
