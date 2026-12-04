# D-cut 在线 verify 深度控制器 — 实现与离线重放报告（2026-12-04）

规格：`strata-fork/docs/inkling-optimization/dcut-port-spec.md`（预注册 2026-12-01）。
引擎侧实现报告（GPU kernel + host 状态机 + mock 测试）已存在于
`~/dageno-modelbench/dcut-port-report.md`（2026-12-03，commit `9eddc2fb4` 入库）。
**本报告覆盖本轮交付：`tools/dcut_replay.py` 离线重放门 + 遗留验证项收口。**
按指示本轮不 commit；工作区 diff = `tools/dcut_replay.py` 一个文件。

## 组件状态总览

| 组件 | 状态 | 证据 |
|---|---|---|
| 1. margin kernel（方案 A） | ✅ 已入库 `9eddc2fb4` | `dspark_meff_argmax2_q8` + `dspark_margin2_reduce`，~121 行 metal；默认路径 bitwise 不变（off 时 dispatch 经典 Top-1 pair） |
| 2. DCutState host 状态机 | ✅ 已入库 `9eddc2fb4` | ink_serve.h +190 行，逐项对齐 nanoattention dflash2.zig:177-274 |
| 3. 重放脚本 | ✅ 本轮交付 | `tools/dcut_replay.py`（467 行），合成自测 4/4 过 |
| EMAK 互斥 | ✅ 已实现 | ink_serve.h:1693-1695，`dcut_active` 非零时 `emak_cfg.on` 强制 false，注释明示 q37 信号冲突；mock 测试 `test_emak_cedes_when_dcut_enabled` 通过 |
| 退化输入夹子 | ✅ 已实现 | `select` 深度 clamp 进 `[1, max_len]`（`max_len<=1` 直通）；`observe` 对 `verify_r∉[1,8]` 早退；confs clamp `[1e-6,1]`；γ clamp `[0.25,4]` |
| env 门控 | ⚠️ 与任务文本有一处差异 | 任务文本提 `INK_DCUT_MARGIN=1`；实现按 spec §2 将 margin 路径直接挂在 `INK_SPEC_DCUT` 上（spec 原文："Only dispatched when the host enables INK_SPEC_DCUT"）——无独立 margin 门。差异为任务文本与 spec 之间，实现服从 spec |
| merged/batched 路径 | 按规格不做 | 仅 solo 链生效；merged 路径固定深度 |

## run_graph 计时假设验证结论（spec §4）

**假设成立，无需 split 计时改造。** 证据链：

- `dspark_draft`（链 drafting）的 GPU 图在 `ink_metal_runner.h:4550`
  `last_draft_gpu_ms = cx->run_graph(ds) * 1e3` —— draft forward 自己一次独立
  run_graph 调用，返回值为该图 GPU 时间。
- verify forward 走 `forward_batch`/`forward_batch_cand`/`forward_batch_argmax`，
  各自在 `ink_metal_runner.h:3983` 等处 `last_gpu_ms = cx->run_graph(ds) * 1e3` ——
  verify 也是独立 run_graph 调用，host 经 `backend.last_forward_gpu_ms()`
  （ink_metal_backend.mm:958）取回。
- ink_serve.h:2416-2418：`vgpu = last_forward_gpu_ms()`，优先 GPU 时间、回退 wall。
  draft/verify 从未编码进同一 command buffer（draft 图与 verify 图之间隔着 host 侧
  batch 重组与 snapshot_slot），所以两次 run_graph 的返回值天然分段。
- 残留 caveat（移植报告偏差 #3）：wall-time 回退路径含 accept-loop 的 host 采样，
  略高估 verify 成本——方向保守（高估深度成本→偏浅），不构成正确性问题。

## mock 回归与构建（本轮复核）

- `engine/build/inkling-mock` ninja：零错误零警告。
- `python3 engine/src/inkling2/test_shared_prefix.py engine/build/inkling-mock/src/inkling2/ink_prefix_mock`：**82/82 PASS**（含 DCutAdaptiveDepth 5 测试：bitwise on/off 一致、witness 门控、margin/const 两腿深度分布非平凡、EMAK 退役）。
- `engine/build/inkling-mac` ninja：no work to do（树内代码与 12-03 入库后无引擎侧 diff；本轮唯一新文件是 python 工具）。现役 serve 进程未受影响。
- 本轮未触碰任何 GPU 进程/权重（遵守今晚 eval 独占约束）。

## tools/dcut_replay.py — 设计要点与自测

**镜像保真**：`DCutState` 类逐行移植引擎语义——EMA alpha 0.25、双向 0.15ms
单调 clamp、首测 ratio 外推、γ 仅在链内拒绝窗口校准、select/fixed_tp/observe
的 clamp 与早退全部一致。重放与引擎唯一不可消除的差异：决策用 **trunk margin
代理 draft margin**（因果方向警告照 canonical-evidence；实测代理判别力 0.79，
draft margin 预期更强——重放低估而非高估收益）。

### 合成自测（4/4 过，`--synth`）

| 用例 | 断言 | 结果 |
|---|---|---|
| (a) oracle（线性成本，planted r*≈2-3） | modal 深度 ≤3 | PASS（modal=3，{3:381/400}） |
| (b) bimodal（easy/hard 各半） | 改善 >+10% 且 easy 均深 > hard 均深 | PASS（+44.7%，3.08 vs 3.00） |
| (c) flat margin 无信号 | 不崩盘（>-15%）、γ 在 clamp 内 | PASS（+4.2%，γ=2.26） |
| (d) 成本敏感性 | flat 成本均深 > linear 成本均深 | PASS（4.84 vs 3.09） |

用例设计过程中的两个**语义发现**（对引擎同样成立，见下文"重放发现"）：
flat 成本下深永远最优（效用在深度上单调不减），成本表形状是先验锁定的。

## 真实数据重放（research/dcut/verrow.jsonl，899 chains / 514 vf）

### 判决矩阵（vs fixed-7，t_draft=8ms）

| 成本模型 / 置信度腿 | 改善 | 门 |
|---|---|---|
| ratio / margin | **−3.1%** | FAIL |
| ratio / const | −15.4% | FAIL |
| fit / margin | +53.5% | PASS |
| fit / const | +25.4% | PASS |
| flat100 / margin | −1.8% | FAIL |
| flat100 / const | −0.0% | FAIL |
| linear15 / margin | +21.4% | PASS |
| linear15 / const | +5.0% | FAIL |

**预注册门 verdict：当前数据不能判进也不能判死——门的结果完全由成本表形状
决定，而成本表形状正是测量缺口。** 三个决定性观察：

1. **margin 腿在所有四个成本模型下一致优于 const 腿**（+56pp/−/−/ +16pp 逐模型
   对比）——per-chain 置信度的分辨力价值在每种成本假设下成立，这是与成本表无关的
   稳健结论，支持方案 A（margin kernel）不白做。
2. **vf 实测成本数据回答不了 solo-chain 成本曲线**：vf 行是 merged-verify 批量
   forward（rows 8-10，nspec 2-4），线性拟合 ms = −58.6 + 24.2·rows（R²=0.65）
   外推到 solo 深度 1-2 为负成本——非物理。rows 8-10 的中位数 134-175ms 显示
   边际行成本（134→175ms 加 2 行）远低于 24ms/row 拟合斜率，两证据互相矛盾，
   说明混合流量拟合被构成混杂。**需要专用 solo-chain 深度扫描**（深度 1..7 各
   几十次干净测量）才能定成本表形状——这是 GPU 空档后的第一优先测量。
3. **数据截断审查**：899 chains 中 772 条深度仅 2（production cap=2 期采集），
   深度 ≥4 的链只有 13 条。fixed-7 对照腿在这个数据集上实际是 fixed-2 占主导
   ——**两个腿都被 censoring 压向浅端， verdict 矩阵的绝对数值不可直接外推到
   nd=7 生产流量**。昨晚 neartie 采集腿（`/tmp/neartie_verrow.jsonl`）截至本报告
   未落盘；深链数据到位后重跑本脚本是判决门生效的前提。

### 重放过程中发现的两个引擎级语义问题（建议入 wave 清单）

A. **先验锁定（prior lock-in）**：成本表 EMA 只更新实测深度，未测深度永远保持
   default_verify_ratios 外推形状。若先验形状使浅深度占优，控制器从不探测深深度，
   深深度成本就永远不被校准——exploit-only 无探索机制。nanoattention 原版同病
   （照搬语义），但在浅 cap 流量下会固化浅深度。建议：低频率探索周期（如每 256
   cycle 强制一次 max 深度）或首测用最深可行深度锚定。**改动小，影响大，需要
   leader 决策因为它偏离 Zeno 锚定的原语义。**
B. **γ 全局耦合削弱 per-chain 分辨力**：γ 是全局标量，在 hard chain 拒绝窗口上
   走高后会同时压扁 easy chain 的 surv 曲线——合成 bimodal 用例中 easy/hard
   均深仅 3.08/3.00（分辨力弱）。这与设计意图（per-chain c_k 分辨）部分抵消。
   zig 原样如此，先记录不改动。

## 待 GPU 项清单（按优先级）

1. **solo-chain verify 成本扫描**（判决门解锁的前提）：nd=1..7 各 ≥30 次干净
   测量，定成本表形状——决定 ratio/fit/linear 哪个模型接近现实，从而决定门。
2. **深链 verrow 采集**：`/tmp/neartie_verrow.jsonl` 腿落盘后重跑
   `dcut_replay.py`（nd=7 流量，消除 censoring 偏置）。
3. **Top-2 kernel 真机数值验证**：INK_SPEC_DCUT=1 vs off 同 prompt 对 token 流
   （top1 逐位等价设计论证在，未实测）。
4. **引擎 A/B**（判决门过排后）：acc-weighted cost per token，跳过冷启动段
   （成本表 EMA 收敛需几十 cycle）。
5. auto-disable streak N=3 在真机噪声下校准。

## 剩余风险

- margin→acceptance sigmoid 拟合自 trunk margin，draft-side 分布迁移未校
  （γ 在线校准吸收，但冷启动几十个 cycle 深度选择可能偏保守/激进）。
- fit 成本模型下 verify table EMA 终值（11.7/13.9/25.3ms...）与输入表
  （0.5/13.9/38.1...）显著漂移——EMA 只在实测深度收敛，佐证发现 A。
- 本重放的 fixed-7 对照在浅数据上偏强（实际多为 fixed-2），真实 fixed-7
  生产流量下 D-cut 相对优势预期**增大**（更深 = 更多浪费可回收）——
  也就是说当前 −3.1%（ratio/margin）是固定深度腿被高估后的下界读数，
  不是 D-cut 的终判。

## costscan 设计（2026-12-04 收尾任务，`tools/dcut_costscan.py` + dropfile `39-dcut-costscan.json`）

**定位**：判决门解锁的唯一前提——solo-chain verify 成本表 nd=1..7 干净测量。
不重造轮子：复用 `INK_PASSLOG`（`ink_metal_runner.h:4058`，每个 forward_batch
落一行 `seq,M,is_tree,compute_logits,gpu_ms`，gpu_ms 是整图 GPU 时间
`run_graph` 返回值，`mtl_rt.mm:530`）——正是引擎 `dcut.observe` 生产环境喂进
成本表的同一计时通道（`backend.last_forward_gpu_ms()`），测量即生产语义。

### 关键设计决策与依据

1. **深度强制**：`INK_SPEC_ND=r`（`ink_serve.h:2245`，solo 链 chain_cap 的唯一
   env 控制；`INK_DRAFT_LEN` 不存在——参数名核实结论）。每深度一个独立进程，
   `verify_row_cap` 默认 16 对 depth≤7 非约束（`ink_serve.h:2256`）。
2. **solo 保证**：`--parallel 1` + 串行提交（等 DONE 再发下一个），`n_active==1`
   全程成立（`ink_serve.h:2090`），每个 spec step 都走 solo 链。
3. **链路径可达性是 scan 的死穴，两种 flavor 分开扫**：
   - `logits`（默认腿）：`temperature=0.6` → `greedy()` false → beam-tree/ngram/
     copy 三个 greedy-gated 旁路（`ink_serve.h:2101/2144`）全部不触发，每个
     spec step 落到链 draft + **全 logits** verify——这正是 gsm8k-eval 生产
     流量（temp 0.6）实际支付的 verify 形态，预注册 A/B 腿跑的就是它。
   - `amax` 腿：`temperature=0` + `STRATA_INK_SPEC=block`（文档化的测量开关，
     `ink_serve.h:848`——greedy 走线性块 drafting 而非 beam tree）+
     `INK_NGRAM_MOD=0`（默认 ON 的 ngram 抢占关闭，`ink_serve.h:839`）→
     链路径 + **融合 unembed+argmax** verify，生产 greedy serving 的成本。
   不扫 greedy 默认（beam tree）形态：树步没有链深度概念，与本测量无关。
4. **过滤与污染排除**：只收 `M == depth+1 AND compute_logits == 1` 的 pass。
   draft forward 不经 `forward_batch`（自有 `run_graph`，`ink_metal_runner.h:4550`）
   天然不在日志里；end-of-generation clamp 循环 M<depth+1 被过滤器排除（每个
   深度独立进程，不会串桶）；prompt 30-90 token > max M=8，coalesced prefill
   末块 M≈plen 永远进不了过滤窗——prefill 零污染是构造性的，不靠统计豁免。
   `m_hist` 全 M 分布审计随 JSON 输出，可复核。
5. **测量卫生**：每深度前 5 个过滤样本作 warmup 丢弃（每深度独立进程，各自
   支付管线编译）；全程一个 `gpu_lock` 临界区（修正初版 per-depth 释放的
   缺陷——释放间隙会让别的腿插入污染成本面）；同二进制同模型；
   median/p10/p90 + n 全报，单调性违反**标注不静默**（行数多成本低 = 测量或
   调度发现，Clamp 会藏掉证据）。
6. **产出契约**：`verify_ms_by_depth` 数组直接是 `dcut_replay.py --costs` 的
   输入格式；`t_draft` 不在本测量范围（draft forward 无 passlog），重放继续做
   参数扫描——已核实这不影响判决门逻辑：r* 由 verify 边际成本驱动，t_draft
   是加性常数只平移效率绝对值。

### 自动链闭合

`dcut_replay.py` 本轮扩展：`--costs v1,v2,...` 或 `--cost-model scan`（读
`DCUT_SCAN_JSON`，默认 `/tmp/dcut_costscan_logits.json`）直接消费 scan 输出。
数据到位后的完整链：`39-dcut-costscan.json` 两腿 → 取 `verify_ms_by_depth` →
`dcut_replay.py verrow.jsonl --costs <表>` → 判决矩阵。csv 腿已在 verrow 数据
上验证管线通畅（比例表输入，输出与 ratio 腿一致 −3.2%）。

### 验证证据（本轮，无 GPU）

- `py_compile` 两文件通过；argparse `--help` 正常。
- env 名逐项核对引擎源码：`INK_SPEC_ND`(ink_serve.h:2245)、`INK_PASSLOG`
  (ink_metal_runner.h:4058)、`INK_SPEC_DCUT`(ink_serve.h:1837)、`INK_NGRAM_MOD`
  (ink_serve.h:839)、`STRATA_INK_SPEC=block`(ink_serve.h:848)、`INK_SPEC_EMAK`
  (ink_serve.h:1693)。`INK_DRAFT_LEN` 确认不存在。
- GEN 协议 k=v 解析核对（ink_serve.h:523-560，`temperature`/`seed` 受支持）；
  greedy() 门控核对（tree/ngram 旁路全在 `rq.s.greedy()` 条件下）。
- mock 回归不受影响（本轮零引擎改动）。
- synth suite 4/4 复跑通过；csv 成本腿真实数据冒烟通过。

### 剩余风险

- logits flavor 的 verify 含 per-row D2H（logits_buf），深度越深 D2H 越大——
  这正是生产真实成本，不是缺陷；但若未来 verify 改 cand/amax-only，本表需重扫。
- 8 个 prompt 的 acceptance 剖面是 gsm8k 风格推理文本；verify 成本与内容无关
  （行数定成本），代表性风险低。
- GPU 成本估算每腿 10-25 分钟（7 进程 × (1+8 请求) × 30-80 循环 × 40-150ms），
  dropfile 注释已写明。
