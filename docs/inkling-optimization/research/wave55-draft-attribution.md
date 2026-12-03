# wave55 · DFlash2 官方权重在 SQ-10/tap 管线近零接受的归因审计

日期:2026-12-03
范围:官方 incoai DFlash2 权重在 nanoattention+NVFP4 上 mean_step 4.64、在我们的 SQ-10/tap 管线接受率近零——这一对照的精确归因。不重复 wave53(口径校正、OPD 死刑、P0-P4 路线)与 wave54(Floodgates 判决)的任何结论;本报告只做 wave53 P0/P1 未覆盖的**机制级归因分解**,给出可区分假设与最小判别实验。
方法:本地快照精读(incoai 官方 sglang 兼容补丁全文、DFlash2 官方 config.json、nanoattention pipeline 解剖、strata ink_serve/ink_metal_runner、oMLX 集成文档)+ 2 次外部检索(oMLX 文档、DMTP 摘要)。总检索/代码阅读 12 次,未超额。
证据分级:**[实测]**=本机或本地快照可复核;**[原文]**=官方代码/模型卡原文;**[厂方]**=厂商自报;**[摘要级]**=只核到摘要;**[推断]**=本文分析。

---

## 0. 三句话结论

1. **近零接受的首嫌不是 SQ-10 量化,而是 capture 语义与管线形态的系统性错位。** 官方兼容性补丁的原文规定:Inkling 的 capture ids 必须"**end at the final-norm layer visit**",特征是"**native post-residual visit features and final norm**"——即 visit-48 那一维是**过了 final norm 之后**的 hidden,而我们的 `b_taps4` 注释只写 "capture visits [5, 23, 41, 48]"、未区分 pre/post-norm `[原文]`。post-norm 与 pre-norm 残差流之间是一次非线性逐行变换,RMSNorm 前的深层残差幅值通常大一到两个数量级——**任何一个 tap 错位都足以把官方权重打死,与量化无关** `[推断]`。
2. **nanoattention 的 4.64 给了我们一个免费的对照锚:它是 hidden-injection 管线,draft 不消费 token 序列,correction 天然免费、永不 repair;而我们的管线是 dsp_ctx token-replay 形态,verify 后要靠一次 repair forward 修污染位** `[实测]`。官方 DFlash2 权重是为 hidden-injection 语义训练的;若在 SQ-10 管线里被按 token 序列 replay 的方式摄入,即使 capture 全对,块扩散的 mask-token 条件结构也无法被正确重建。
3. **最锋利的判别实验不需要 draft 侧跑通:取 nanoattention 已验证轨迹中的高质量 draft token 块(或离线重放其轨迹),把同一批 draft token 喂进我们引擎的 verify batch,测 trunk 侧接受率。** trunk 侧高 → 病灶 100% 在 draft/capture 路径;trunk 侧也低 → verify 语义(位置对齐/状态污染)本身坏,任何 draft 都救不了。这是 wave53 P0 的"官方权重摄入测试"无法分离的维度——P0 把 capture、projection、selector、verify 四段绑在一起测。

---

## 1. 决定性新材料:incoai 官方补丁定义了 capture 与 selector 的精确语义

`incoai/Inkling-2-Mini-DFlash2` 仓库自带的 `sglang_inkling_dflash2.py`(本地快照 wave34-sources,944MB 权重同目录)不是示例代码,是**官方引擎兼容层**,其中五条硬性规定直接构成我们管线的合规检查表 `[原文]`:

| # | 官方语义(补丁原文) | 我们管线的对应点 | 状态 |
|---|---|---|---|
| C1 | capture ids "must be sorted, unique, **and end at the final-norm layer visit**";特征是 "**native post-residual visit features and final norm**" | `ink_metal_runner.h:74` 注释 "capture visits [5, 23, 41, 48]";`b_taps4` 来源未在头文件区分 pre/post-norm | **未证实合规——首嫌** |
| C2 | `capture_final_norm` 是独立 config 字段,id == num_layer_visits(48)只有在 capture_final_norm=true 时合法 | 我们的 visit-48 抓的是什么(残差 pre-norm / post-norm / coda 输出)需 kernel 级确认 | 未证实 |
| C3 | `selector_softcap_mode` 训练值为 **"after_correction"**;softcap 在加 correction **之后**施加,且 selector 输出再做一次 `cap·tanh(scores/cap)` 形式的 post-softcap | 官方 config.json 明示 `"selector_softcap_mode": "after_correction"` `[原文]`;我们的 selector 复刻若按 before_correction 或直接省略,路径选择会系统性错 | 未证实 |
| C4 | "201024 is padded storage only"——候选投影必须裁剪到 target logits processor 用的**真实词表**(Inkling 实际词表 < 201024);不裁剪则 padding 行进入 top-16 候选 | 我们的 unembed 行数/候选投影若未裁剪,padding token 可进入候选路径,pos1 直接被 verify 拒绝 | 未证实 |
| C5 | capture 后经 `fc` 投影(**oMLX 文档明确 "projects new captures (fc + norm)"**)写入 draft context ring——draft 的 KV 是 **trunk hidden 的压缩序列**,token id 只在嵌入 anchor 时用一次 | 我们 dsp_ctx 是 token-replay:draft 状态靠重放 token 序列重建,repair forward 修污染位(ink_serve.h:1068-1090) | **架构形态不匹配** `[实测]` |

**这五条中任何一条不合规,都足以独立解释"近零接受";而且它们全部与 SQ-10 量化无关。** 这是本报告相对 wave53 的核心增量:wave53 把 P0 设计成"摄入后跑分"的二值门,但补丁原文证明,在跑分之前就有五个可静态核对的合规点,任一失败则 P0 必败且不提供归因。

## 2. nanoattention 参考实现的解剖学差异(为什么它能到 4.64)

`nanoattention-pipeline-anatomy.md`(refs @ f90a5e8)`[实测]`:

1. **draft 不消费 token 序列。** verify forward 的 capture 行本身就是 correction 后的正确 trunk state(causal attention 保证前 kept 行全部正确);"correction 信息在 verify 行内天然免费存在"。partial accept 后 trunk 侧 rewind 是纯逻辑指针回退,"positions >= 0 are rewritten before any read"——**从不重算任何东西**。
2. **没有 repair forward 这个概念。** 我们的 ink_serve.h:1068-1090 注释自述:verify batch 在被拒绝位置捕获了**错误 token 的 tap 特征**,需要一次额外的 capture-taps repair step 把正确 token 喂进去修复——"repair forward 是 token-replay drafter 架构的税,hidden-injection drafter 不交这个税"。
3. **CPU 侧交叉校验:** nanoattention 在 host 醒来后用同样逻辑重算 acceptance 并与 pipe_state 比对,不对就 `PipelineStateMismatch` 报错——**正确性锚在 CPU,GPU 侧决策只是性能投机**。我们的管线没有等价的交叉校验声明。
4. **性能参照:** v0.3.3 idle 报告 mean_step 4.63–4.64、6/6 parity,逐任务 3.87(code_4k)到 6.88(json_extract)——证明 NVFP4 trunk + 官方权重 + hidden-injection 语义三者在 Apple Silicon 上是闭合的 `[实测]`。

**推论:两条管线在"draft 上下文是什么"这一最根本的问题上就不是同一个架构。** 把官方权重搬进 token-replay 管线,不是一个"对齐参数"的问题,而是语义层级的不匹配。这直接修订 wave53 §6.2-P0 的可行性假设:P0 不能是"摄入现有管线跑分",必须先回答 C1-C5。

## 3. SQ-10 量化作为因子的精确边界

- nanoattention 的 trunk 是**原始 NVFP4 checkpoint**;我们的是 SQ-10。两者量化方案不同,所以 4.64 不能反证"SQ-10 无害"——它只反证"NVFP4 无害" `[推断]`。
- survey-wave40 已记录外部先例:grantoverton EXL3 管线"量化 target + 现成 drafter"组合出现 **acceptance 崩溃**,其解法是在量化后 trunk 的 hidden tap 上**重训** drafter(r3)+ L_cal 置信度校准 `[官方证据,经 survey-wave40]`。这证明"量化导致的 capture 分布漂移"是真实存在、且社区用重训而非免训练对齐来解决的二阶因子。
- 但 wave40 同条目的崩溃发生在 **2.4bit EXL3** 这种极端量化上;SQ-10 的 trunk 质量(q42 baseline GSM8K strict 76.0%/number 97.3%)远好于那个量级 `[实测]`。量化因子的先验强度:**存在但不足以独立解释"近零"**——near-zero 是语义级失败的签名,不是分布漂移的签名。分布漂移的形态是接受率掉一档(如 4.6→2.x),不是归零。

## 4. 假设矩阵:五个可区分假设 × 最小判别实验 × 预期观测

记号:pos1 = 离线 gold-context 第一位命中率;T-accept = 实验 E1 的 trunk 侧接受率;cos48 = 我们 tap 第 4 维与 HF 参考 post-norm hidden 的余弦。

### H1 — capture 语义错位(visit-48 pre/post-norm、或 visit 索引 off-by-one)

- **机制:** 见 C1/C2。RMSNorm 是非线性逐行变换,pre-norm 残差与 post-norm hidden 无可逆线性关系;capture 任何一维错位,fc 投影输入即系统性错误。
- **最小判别实验(E-S,静态,零 GPU):** 在 `ink_metal_runner.h`/kernel 源码中定位 visit-48 的 capture 写入点,确认写入的是 `b_h_out`(残差)还是 `b_h_norm`(post-norm)。再对 `{5,23,41}` 做同样确认(post-residual vs post-attn vs post-mlp)。
- **预期观测:** 错位 → 写入点是残差缓冲;合规 → 写入点显式在 final_norm kernel 之后。**若 H1 成立,pos1 近零且与量化方案无关;HF 精度 capture 也一样死——这正是 `dflash2_hf_capture_eval.py` 设计要测的分支。**

### H2 — 管线形态错配(hidden-injection 权重按 token-replay 摄入)

- **机制:** 官方权重的 mask-token 条件块扩散结构要求 draft context 是 fc+norm 投影后的 hidden 序列;token-replay 管线无法提供等价输入分布。
- **最小判别实验(E-P):** 用官方 config 的 `mask_token_id=200056` 构造 `[anchor, mask×7]` 输入,以正确 capture(经 HF 或修复后管线)跑一遍官方权重的纯 draft forward(HF/transformers,CPU 即可,draft 只有 5 层 944MB bf16),检查 (a) 输出 logits 是否合理集中(熵远低于均匀分布),(b) 去掉 capture 注入后输出是否退化为均匀/重复——若 (a) 正常,权重本身与摄入无误,病灶锁定在管线的 context 喂法。
- **预期观测:** H2 成立 → draft forward 单测正常、端到端近零;两者皆死 → 转向 H4(摄入损坏)。

### H3 — 量化 capture 分布漂移(SQ-10 vs NVFP4/HF)

- **机制:** SQ-10 trunk 的 hidden 与训练时 HF 精度 hidden 存在系统性偏移,官方 fc+norm 无鲁棒性。
- **最小判别实验(E-Q):** 同一批 prompt、同一位置,分别在 SQ-10 引擎(INK_TAPDUMP)与 HF 精度参考(`dflash2_hf_capture_eval.py` 的 hook 路径,云上跑)capture,对齐后计算四维 tap 各自的 cos 与 rel-L2。
- **预期观测矩阵:**

  | cos(tap) | 解释 | 行动 |
  |---|---|---|
  | ≥0.99 | 量化无感,H3 排除 | 专注 H1/H2 |
  | 0.9–0.99 | 二阶漂移,可解释掉档不解释归零 | 先修 H1/H2,复测后决定是否在 SQ-10 tap 上重训 |
  | <0.9 | 强漂移 | wave40/grantoverton 先例适用:量化后重训是既定路线 |

### H4 — 权重摄入/转换损坏(NVFP4 或 MXFP8 读取、scale、转置、丢层)

- **机制:** 944MB 权重进我们引擎的 repack 路径若 scale 误用或张量映射错位,draft forward 输出直接是垃圾。
- **最小判别实验(E-W):** CPU 纯数值——同一组固定 capture 特征(可先用随机正态代替,只需要一致性),分别过 (a) transformers/sglang 语义下的官方 forward 与 (b) 我们 repack 后的 forward,逐层比对激活 cos。
- **预期观测:** H4 成立 → 第一层输出就分叉(cos<0.9);若逐层一致,则摄入链无罪,归因收敛到 H1/H2/H3。**此实验同时是 E-P 的免费副产品。**

### H5 — verify 侧语义污染(位置对齐/状态污染/接受逻辑)

- **机制:** ink_serve.h 自述被拒绝位置的 tap 特征来自错误 token,repair forward 只修 dsp_ctx;若 trunk 的 KV/ShortConv 回滚有残留污染,任何质量的 draft 都会在 verify 时被错杀。
- **最小判别实验(E1,最锋利,不需要 draft 侧跑通):** 取 nanoattention 已验证轨迹中的 draft token 块(或离线用官方权重在 HF 精度下生成的高质量块),teacher-force 喂进我们引擎的 verify batch,逐行比较 trunk argmax 与 draft token——**这是纯 trunk 行为测量,draft 管线完全不参与**。
- **预期观测矩阵(与 H1-H4 的联合判决):**

  | T-accept | draft 单测(E-P) | 判决 |
  |---|---|---|
  | 高(≥0.7 pos1 等效) | 正常 | 病灶在 capture/feeding 路径(H1/H3),verify 与权重无罪 |
  | 高 | 死 | H4 摄入损坏或 H2 形态错配 |
  | 低 | 任意 | **H5:verify 语义本身坏,所有 draft 工作全部暂停,先修 trunk 回滚/对齐** |

### 综合先验排序 `[推断]`

**H1 > H2 > H5 > H4 > H3。** 理由:H1 有官方原文的明确语义规定且我们代码注释不含 norm 区分;H2 是两架构形态的结构性事实;H5 有 ink_serve.h 自述的污染位问题但已有 repair 机制(repair 本身的正确性待验);H4 会被 E-P/E-W 快速排除或确认;H3 的先验最弱,因为归零不是分布漂移的签名。

## 5. E1 之外的最小静态检查清单(全部零 GPU,合计半天)

1. **capture 写入点:** 在 metal runner 中定位 `b_taps4` 四次写入的源缓冲与 visit 编号映射,对照 C1/C2。
2. **词表裁剪:** 查候选投影/unembed 用的行数是 201024 还是真实词表(C4)。
3. **softcap 顺序:** 若我们已复刻 selector 路径打分,核对 `selector_softcap_mode=after_correction`(C3)——错序对 scores 的影响是系统性压缩 correction 前的强信号。
4. **repair forward 覆盖性:** ink_serve.h:1076 的条件是 `accepted >= 1 && accepted <= nd`;**accepted == 0 时(全部拒绝)是否也需要 repair?** 该位置的 tap 同样来自被拒 token。若近零接受恰好在 accepted==0 高频发生的场景自我维持,这就是一个正反馈死锁:错得越多越不修,越不修越错 `[推断,高优先级核实]`。

## 6. DMTP 增量(2611.37561,摘要级,不重复 wave42 判决)

摘要原文确认:DMTP 的核心是 "**MTP proposes the first token and injects its hidden state into DFlash via a lightweight residual**",块内其余位置由 DFlash 并行生成;收益来源是 (a) 继承 MTP 的首位精度,(b) 把块内其余位置**整体前移一步**使预测更容易;报告长上下文场景较 DFlash2 提升 accepted length 最高 35.64%、吞吐较 DFlash 提升 17.10%–23.75% `[摘要级]`。

对本归因任务的价值:**DMTP 恰好证明"首位 token 的信号源"在 DFlash2 架构里是外生的、可替换的。** 这与 H1/H2 的修复路线兼容——一旦 capture 语义修复,我们的原生 dspark(MTP 式)首 token 注入是现成的增强位,不需要额外训练基础设施。wave42 的立项门(首拒率统计)判决不变。

## 7. 与 wave53/54 的边界声明

- 不重复:口径校正(2.37×)、OPD 死刑、P0-P4 路线、Floodgates R=2 死刑与可迁移四件套。
- 本报告的修订关系:wave53 P0("官方权重摄入跑分")在本报告证据下**不是第一步**——C1-C5 静态合规检查与 E1 trunk 侧分离测试必须先做,否则 P0 失败时无法归因、P0 通过时无法复现原因。P1 的 tap provenance 审计由本报告细化为五条官方原文对照项。
- wave54 的 deep-cache 证据("接受率大头在读哪层 KV")与 H1 同向加强:读错**变换后的状态**与读错层是同族错误。

## 8. 来源

| 用途 | 来源 | 级别 |
|---|---|---|
| capture 语义、final-norm 要求、softcap 顺序、词表裁剪(C1-C5) | `incoai/Inkling-2-Mini-DFlash2` 仓库 `sglang_inkling_dflash2.py`(本地快照 wave34-sources) | 原文 |
| 官方权重结构、mask_token_id、selector 配置 | `~/dageno-modelbench/dflash2-analysis/config.json` | 原文 |
| nanoattention hidden-injection 解剖、repair-free、交叉校验 | `research/nanoattention-pipeline-anatomy.md`(refs @ f90a5e8) | 实测 |
| 4.64 mean_step 逐任务分解 | `refs/nanoattention/benchmarks/inkling-eval-v034-idle.md` | 实测 |
| fc+norm 投影、per-row context ring、DFlash2 selector Metal kernels | oMLX `docs/experimental/dflash_mlx_integration.md` | 原文 |
| dsp_ctx repair forward 与污染位自述 | `docs/inkling-optimization/patches/ink_serve.h:1066-1090` | 实测 |
| DMTP 机制与增益 | https://arxiv.org/abs/2611.37561 | 摘要级 |
| 量化 trunk + 现成 drafter 崩溃先例与重训解法 | survey-wave40(grantoverton EXL3 条目) | 官方证据经转述 |

## 9. 执行顺序建议(全部不依赖 GPU 排队)

1. 第 5.1–5.4 静态检查(半天,零成本)——可能直接命中 H1 或第 4 条死锁。
2. E-W/E-P 合并的 CPU 数值单测(1 天,draft 仅 944MB,无需大模型加载)。
3. E1 trunk 侧分离测试(半天,需构造 draft token 注入 verify 的 harness,无训练)。
4. E-Q 量化漂移 A/B(依赖 HF capture,云上 1 天)——只在 H1/H2/H5 修复后接受率仍掉档时才需要前置。

**止损线:若静态检查发现 capture 写入点正确、词表已裁剪、softcap 顺序合规,而 E-P 正常、E1 高接受——则归因收敛到 SQ-10 量化漂移(H3),直接走 wave40 先例的"量化后 tap 上重训"路线,不再做免训练对齐尝试。**


---

## Leader 静态复核补记(2026-12-04 00:25,不修改原报告正文)

两条最高优先级嫌疑已用当前 `inkling-metal-opt` 代码复核:

1. **C1/C2 capture final-norm 嫌疑不成立。** `engine/src/inkling2/metal/ink_metal_runner.h` 明确在第 6 步把 `b_h_norm` 拷进 `b_taps4` 第 4 维,注释写 `visit 48 = h_norm`;而 `{5,23,41}` 是 visit-start 的 `b_cur`。因此“visit-48 抓成 pre-norm 残差”在这个 Metal runner 上不是事实。{5,23,41} 是否对应官方定义的 post-residual visit features 仍需单独核对,但 final-norm 这一条应从首嫌降级。
2. **accepted==0 repair deadlock 不成立。** verify 循环里首个 target correction token 本身就会 `++accepted`;全 draft 拒绝时 accepted 通常为 1,而不是 0。因此 repair 条件 `accepted >= 1` 能覆盖“全拒”情形。死锁机制除非能构造 accepted==0 且未 done 的真实路径,否则不得作为根因候选。

仍保留的有效增量:两条管线的 hidden-injection vs token-replay 形态差异、E1 trunk-side 分离测试、E-W/E-P CPU 数值单测、词表裁剪/softcap 静态检查。后续 draft 工作必须先按这些判别实验拆解,而不是直接重训。


### 追加复核(2026-12-04 00:55)— visit-start 捕获语义 verdict:合规,H1 关闭

对照 HF transformers 官方 `modeling_inkling2_loop.py` 与 incoai 补丁文本后,
**{5,23,41} 在 visit 起点拷贝 `b_cur` 是正确语义,不是 off-by-one**:

- 官方补丁要求 capture ids 按序唯一且**必须以 final-norm 编号结尾**(num_layer_visits=48)。
  48 之后不存在更多层,所以编号体系的含义是“进入该编号的 visit 时的 hidden”,而不是“该编号层的输出”。
- 按此含义:tap5 = 进入 visit5 的 hidden = prelude 最后一层输出;tap41 = 进入 visit41 的 hidden =
  最后一个 loop core 层(visit40)的输出,即 loop 末态进 coda 前;tap48 = final norm 后。这与训练侧
  capture_adapter 的“native post-residual visit features and final norm”一致。
- 反向证据:若 id 指“该层输出”,41 这个值就无法表示最后一个 loop core 层的输出(那应是 40),
  官方权重却明确用 {5,23,41,48}。
- 旁证:我们自训 dspark 在同一 capture 管线上离线 pos1≈0.42——capture 若错一整层,该数值很难成立。

**H1(capture 语义错位)关闭。** 剩余候选按先验排序:H2(管线形态 hidden-injection vs token-replay)>
H5(verify/回滚语义)> H4(摄入/转换损坏)> H3(量化漂移)。下一步 E-P/E-W:CPU 上对官方 draft 做
纯数值 forward 单测(draft 仅 944MB bf16,不需要 GPU),先排除或确认 H4,再决定 E1 的构造方式。
