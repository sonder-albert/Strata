# wave84 扫描(2026-12-07 下午):CED-LoRA / RLAT / FlashPin + HF 社区增量

> 数据源:HF hub API(inkling 搜索 lastModified 序,已核验)、arXiv 列表页(web,已核验)。
> 去重:LoopCache(2611.24301)/LoopAhead-Foresight(2611.40037)已在库(wave55/survey-wave6),
> LOON/LoopD/Recurloop 见 wave83。禁用幻觉纪律同前。

## 一、决策级

### CED-LoRA(ISEEKYAN/Inkling-2-Mini-CED-LoRA + EXL3-3.3bpw,HF 12-07)—— KV 压缩架构手术的社区完整落地版

**这是 TALA/depthkv 方向的第三方实证对照,且已附带完整评测链**。四阶段纯架构改造,
全部用 **~45M token 解耦两相位 LoRA 自蒸馏**(零预训练、ce_weight=0 纯 KL)挂在冻结基座上:

1. **Absorbed NoPE-MLA(2048d→1536d)**:Inkling 全局层是纯 NoPE ⇒ `q_abs = q @ W_up_K`
   矩阵吸收**精确成立、零 k_rope cache**;per-head 能量均衡联合 SVD(跨共享 loop pass 联合,
   L11 管 V11/23/35)保 99.14-99.55% 方差,KV 1.33×,decode 从 GQA 3:1 升到 **MQA 24:1(8× KV 复用)**。
2. **Looped-CED(48v→36v,8→4 共享 KV)**:**冷前缀砍掉 pass-3**——从 pass-2(V29)直接跳进
   epilogue,c_11/c_17 丢弃,全局 KV 减半;**这就是 pass-reduction 在 prefill 侧的已验证形态**:
   MoE FLOPs -27.1%、SWA -25%、全局 O(n²) attention -37.5%,冷 prefill TTFT 实测加速
   1.36×(32K)→1.52×(256K),1M 趋近 1.60×。
3. **Tiered Cold/Hot KV(W_replay=2048)**:压缩只施加在冷前缀 [0..L-2048),热区(decode 工作尾)
   全保真跑全 48 visits,写精确 8-source FP8 latents;[Cold 4-src || Hot 8-src] 拼接。
   **相位 A(23M)全冻结后相位 B(22M)只训冷适配器** ⇒ 668 短任务零漂移(85.74% vs 85.10%)、
   V0..4 bit-exact 兼容官方 DFlash2(2.64× 长 decode 加速保持)、**RULER 100% 到 1M**、
   LongBench-v2 全量 54.08% vs 基线 55.07%(Long 100-128K 段 42.6% vs 38.9% 反超)。
4. **Compact Cold KV(1536→1024,+46MiB)**:块正交 SVD 冷头同 checkpoint 打包,
   运行时 `VLLM_INKLING_COLD_DIM` 切换,1M NVFP4 KV 2.25GiB(**4.00× vs NVFP4 基线 / 14.2× vs BF16**);
   r≤768 过退化悬崖,故双档打包。

**对本项目的含义**:
- **depthkv v7 判决的外部参照系变了**:CED 证明"per-pass 差异化 KV 处理(冷区砍 pass)+ MLA 吸收"
  组合在 ~45M token LoRA 预算内可达 RULER-1M 无损级——这正是我们 TALA 立项门(depthkv v7 判决 +
  CB 容量需求)里的关键未知"训练成本是否可控"的**第三方正面证据**。TALA 适配的预估成本
  应下修到同一量级(45M token 级 LoRA,而非全量微调)。
- **架构关系**:CED 的 cold/hot 分层与 TALA 的 Base/Stage 分解、LoomKV 的 per-head 码字压缩
  三者**正交可叠加**:CED 管"哪些 pass 存 KV"(深度轴),TALA 管"KV 怎么分解"(表征轴),
  LoomKV 管"存的 bits 怎么压"(量化轴)。组合上限 2.67×(CED)× 12×(TALA 声称)× 0.71×(LoomKV)
  互不冲突——当然叠加非乘法独立,需实验。
- **风险对照**:CED 的 hot zone 只有 2048,长链 agent 轨迹(我们 CB server 主场景)中
  工作集常超 2K——tiered 参数需按我们的轨迹分布重定;其 SWA window 1024 与 hot 2048 的
  交互未见分析。
- **可直接借鉴的工程**:能量均衡联合 SVD 跨共享 pass 的做法(L11 一份 SVD 管三个 visit)
  是 looped 模型特有的正确姿势——普通 MLA 移植按层独立做会break pass 间共享。
- 登记:draft-alignment 不受影响(DFlash2 兼容性被显式保持,V0..4 bit-exact 是教科书式做法)。

### RLAT(2512.10177,12-05,JSM 2025)—— looped 模型 GRPO 的向量化 reward 归因

arXiv 已核验:Sequential Monte Carlo + GRPO,把 loop 迭代当 hidden augmentation,
**teacher 信号只引一次、在所有 loop depth 向量化传播**——looped transformer 的 RLVR
样本效率瓶颈(loop 深度 × rollout 成本)的直接解法。8 块 H200 上 +17 个百分点。
**与 NeMo RL inkling 分支(用户已跟踪的 GRPO-on-Inkling 29%→65% AIME)互补**:
NeMo 解决的是分布式工程(FSDP2+EP8),RLAT 解决的是 loop 深度的信用分配算法。
远期训练规划的输入文档;不抢占当前推理主线。**登记,训练台账远期**。

### FlashPin-26B(kevinexus,GGUF 20.9k 下载)—— 专家冷热分层的端侧参照

1-pass top-4 蒸馏(注意:非 Mini、有质量折损)在 iPhone 15 Pro CPU-only 跑 22 tok/s:
**热专家 pin 内存、冷专家 flash 流式**。对 M1 Max 统一内存无直接对应(我们没有 flash/ram 分层),
但**专家访问的冷热偏斜度实测数据**(其仓库 eval 日志)是 expert-dedup/专家流量优化的
外部分布证据;v3 路由开关对 BFCL 的影响(60.5% vs 78.9%)是"路由质量即质量"的警示。
登记,infra 参照,不立项。

## 二、登记级(HF 12-07 增量,非决策)

- nbKPS/Inkling-2-Mini-Lean-GGUF:又一个瘦身量化,无新方法,监测下载量。
- Kiyo1130/Inkling2-mini-unlock-PHOTON:unlock 家族新变体,unbound/noloop 族谱延续,基座选择判决(stockbase_verdict)时一并扫描其配方。
- algr-net/Inkling-2-Mini-dspark-long-algr:**官方 algr 长窗口校准 draft 已发**——draft-alignment
  阶段的第一评估对象(与原计划一致,无需行动)。
- Episte/flintglass/evijit 等 SFT/DPO 变体群:社区后训练活跃,轨迹数据采集的潜在来源(其 SFT
  数据配方若公开可复用),待训练阶段评估。

## 三、台账动作

1. TALA 适配立项门文档(tala-deepread.md)增补:CED-LoRA 作为训练成本可控性外部证据 + 三轴正交叠加图;
2. depthkv v7 verdict 解读时对照 CED 的 cold-pass 削减数据(同族不同机制);
3. RLAT 入训练远期台账(NeMo RL 行旁);
4. CED 的 SVD 联合吸收做法写入 depthkv/MLA 适配的工程纪律(loop-pass 共享层必须联合 SVD)。


## 四、CED-LoRA 全文挖矿补充(2026-12-07 下午,hf-mirror 全文核对)

超出早晨 TL;DR 的关键数字:

- **压缩悬崖定位精确**:`4×1024` 是甜点(1M KV 2.25GiB);`4×768` 过崖(Strat-126 LB2 54.76%→42.86%)。
  这给出 TALA/depthkv 适配的秩搜索先验:不要低于 ~1024。
- **2-bit QAT 冷 KV 试过且判负**:RULER 能保 100% 但 LB2-CoT 掉到 52-53%——NVFP4 下不再继续量化。
- **24v 冷 prefill 变体存在**:pass-1-only(2.13-2.40× prefill)比 36v(1.36-1.52×)更激进,
  作为可选档——这是 pass-reduction 在 prefill 侧的完整光谱(48v/36v/24v),正是我们 depthkv 的
  姐妹机制已验证版。
- **长 decode 的 KV 压缩收益非线性**:B=1 decode+DFlash2 在 8-32K 长上下文 204→539 tok/s(2.64×),
  而短上下文 code 基本持平(433→422)——收益全部来自带宽释放,印证"容量/流量优化是主线"。
- **训练配方细节**:Phase A 23M tokens 磨 hot MLA+pass/MoE LoRA;Phase B 22M tokens **100% 冻结 Phase A**
  只训冷前缀适配器;数据为 10-124K on-policy CoT(many-shot ICL/书籍/多文档 QA)+ 64K repo/多跳任务;
  ce_weight=0 纯 KL。**Visits 0..4 bit-exact 冻结**保持 DFlash2 兼容的做法确认了 draft-锚定纪律。
- **评测口径警示**:CED 对照的 official base 数字(math500 85%、LCB-v6 65%、AIME24 80%)与我们内部
  canonical 口径(math500 94.4%、lcb 24%)不可比——prompt 模板/effort/预算不同。
  跨项目对比只能用 delta,不能用绝对值。
- 训练-free 推荐搭配:长上下文服务时配 NoPE Quest + c_mean 稀疏 decode(token 轴稀疏)——
  与 DSA 同族,是我们 SWA→DSA(已死:转换方向)之外的"服务侧 token 稀疏"活路证据。
