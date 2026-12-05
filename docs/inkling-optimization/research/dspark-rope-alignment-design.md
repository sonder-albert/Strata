# DSpark rope 对齐设计 — P0 probe 双臂/三臂改造方案

日期：2026-12-04
归属：dspark-tap-provenance-audit.md §3.3 的后续执行设计；P0 分流器(dflash2-official-probe-setup.md)的前置修正。
约束：本文档只做设计，不改引擎代码、不 rebuild、不改 probe 脚本本体、不跑 GPU。

---

## 0. 三句话结论

1. **rope 错位不是 bug 对 bug，而是两套各自自洽的编号约定**：我方(训练 harness + Metal/CUDA/CPU 全部 backend)draft block 的 8 行 rope 位置是 `[apos .. apos+7]`(anchor 输入行按输入 token 位置编号);vendor(fill-in 布局)是 `[apos+1 .. apos+8]`。**官方 mtp 权重只在 vendor 约定下有效，我方蒸馏权重只在我方约定下有效**——未经对齐交叉使用，两边都是分布外运行。
2. **推荐方案 (b)：实验开关 `INK_DSPARK_ROPE_PLUS1`，默认关(现状逐 bit 不变),P0 时为官方权重腿打开**。永久对齐(方案 a)方向正确——官方权重零适配摄入、与 vllm/社区生态兼容——但切换等于废弃现有蒸馏权重，而审计 §2.1 的 anchor-row 数据 bug 本来就强制重训，rope 对齐应当**搭那次重训的车**一起切，不该在 P0 分流结果出来前先行不可逆切换。
3. **P0 正确形态是三臂**：`O1 = official+rope+1`(判别主臂)、`D0 = distilled+现状`(基线)、`D1 = distilled+rope+1`(rope 灵敏度对照)。D1 是不可省的：它把"rope 是否真是机制级敏感变量"从假设变成测量——若 D1≈D0,rope 混淆名义存在实则无害，O1 低分可以更硬地归罪引擎；若 D1 大幅崩塌，则证明错位足以致命，任何"官方权重在我方现状下低分"的读数都不能用于给引擎定罪。

## 1. 语义仲裁(代码级，三处对照)

| 面 | vendor(upstream main) | 我方 Metal | 我方训练 harness | 判定 |
|---|---|---|---|---|
| draft block q/k rope 位置 | `query_pos = last_valid_pos + 1 + query_off`(fill-in 与 anchor-first **共用**同一位置序列,DSpark N=7 行 = `[apos+1..apos+7]`;`_prepare_dflash_inputs_kernel` L895,`SAMPLE_FROM_ANCHOR` 只改采样布局不改位置序列,L933-940 已核) `[原文]` | `ang = float(apos + b) * freq`,8 行 = `[apos..apos+7]`(ink_metal_dspark.metal:183) `[原文]` | `pos_blk = anchor_pos + arange(BLK)` 同 apos 系(dspark_distill.py:129) `[原文]` | **系统性差 +1** |
| ctx keys rope | 提交 token 的真实绝对位置 | 同(pos_buf 绝对位置,dspark_ctx_kv_store L101) | 同 | **一致，不动** |
| ctx 窗口/注意力索引 | — | `c0 = apos - swa_win + 1`、`n_ctx` 计数(ink_metal_dspark.metal:217-218) | 同构 | **语义独立于 rope，不动** |

细节确认：`apos` = anchor token(最后已提交 token)的绝对位置(serve 调用 `dspark_draft(slot, rq.next_tok, rq.cur_pos, …)`,ink_serve.h:2260);draft block 第 b 行预测的 token 位于 `apos+1+b`。ctx KV 在写入 cache 前已按真实位置 rope 完毕，跨约定完全一致——**改动面只覆盖 draft block 内 8 行的 q/k rope，一处都不碰 ctx 路径**。

vendor 语义的内部逻辑:fill-in 布局中 off=0 行输入 bonus token(位置 apos+1 的真实 token),按输入位置编号自然得 apos+1;anchor-first(DSpark)继承同一序列——**位置按'输出侧'统一编号,与输入行内容解耦**。我方 row0 输入 anchor embedding(位置 apos),按输入 token 位置编号得 apos——**两套约定各自自洽,这就是为什么蒸馏链内部测不出这个问题,而官方权重交叉摄入必死**。

## 2. 最小引擎改动方案

### 改动清单(env 开关版，总计 ~20 行含注释)

**Metal(唯一执行平台，必需）**:
- `ink_metal_runner.h` 三处 rope dispatch 对——L4387/4391(block8)、L4705/4709(tree)、L5081/5085(beam)——把 `mtl::Arg::V(anchor_pos)` 改为 `mtl::Arg::V(anchor_pos + dsp_rope_bias)`;
- `dsp_rope_bias` 在 runner init 读一次:`static const int bias = getenv("INK_DSPARK_ROPE_PLUS1") ? 1 : 0`(模块级静态，零运行时开销);
- **kernel 零改动**(`dspark_qk_norm_rope` 只收一个 apos 标量，host 侧加偏置等价);
- 同函数调用链上的 attention dispatch(L4399/4717/5093)**保持原值**——它们的 apos 是窗口索引语义不是 rope。

**CPU(完整性，2 行）**:`ink_cpu_backend.cpp` L1105/1106 `anchor_pos + i` → `anchor_pos + bias + i`。

**CUDA/HIP/SYCL(完整性，各 ~2-4 行）**：位置 meta 填充处(`ink_dspark.cuh` L1656/L1704 `apos + i`)加同一 bias;Metal 不在这些路径上,P0 不验证它们，但语义开关必须全 backend 一致否则 mock 测试矩阵会裂。

**验证不变量**:env 未设置时 `bias=0`，所有路径逐 bit 等于现状——mock test_shared_prefix 82/82 不得掉分，这条是合入门槛。

### 方案 (a) 永久对齐的附加成本(不推荐现在做)

永久切 vendor 语义 = 现有蒸馏权重全部作废(它们按 apos 训练)+ 训练 harness 同步改 + 重训。审计 §2.1 已判训练数据必须重构(anchor-row off-by-one),重训本就不可避免——**正确顺序是：P0 分流 → 若引擎无罪，重训时搭车切换 rope 约定；若引擎有罪，先修引擎再谈训练**。现在永久切换会把" rope 对齐"和"引擎是否健康"两个变量永久焊死，分流器从此无法分离它们。

## 3. P0 三臂设计

| 臂 | 权重 | rope 模式 | 回答的问题 |
|---|---|---|---|
| **O1** | 官方 mtp.safetensors | `INK_DSPARK_ROPE_PLUS1=1` | **判别主臂**：官方权重在原生语义下的 mean_step——≥3.2 引擎无罪；<2.6 引擎有罪 |
| **D0** | 蒸馏 mtp_ft.safetensors | 现状(env off) | 基线：蒸馏权重在原生语义下的表现(应复现 ~2.1 量级) |
| **D1** | 蒸馏 mtp_ft.safetensors | `INK_DSPARK_ROPE_PLUS1=1` | **rope 灵敏度对照**：同权重唯一变量是 rope。D1≪D0 ⇒ 错位致命(rope 是真实机制);D1≈D0 ⇒ theta=1e6 下 +1 相移无害，混淆变量名义存在 |
| (可选 O0) | 官方 | 现状 | 直接量化"官方在错位下的伤害";信息上可被 D1 替代，时间紧可省 |

判读矩阵：

| O1 | D0 | D1 | 结论 |
|---|---|---|---|
| ≥3.2 | ~2.1 | 任意 | **ENGINE-CLEAN**：引擎 tap/verify 无罪，蒸馏链(数据构造/训练)是主因 → 重训路线，搭车切 rope |
| <2.6 | ~2.1 | ≪D0 | **ENGINE-FAULTY 候选但需复核**:rope 敏感已证实，O1 已排除 rope 变量后仍崩 → 引擎 tap/verify 路径升 P0 排查 |
| <2.6 | ~2.1 | ≈D0 | 强 **ENGINE-FAULTY**:rope 连扰动都不构成，官方权重在低扰动+正确语义下仍崩，引擎问题坐实 |
| ≥3.2 且 D0 也 ≥3.2 | — | — | 与历史测量矛盾，先怀疑 probe vacuity(查 stderr 见证行) |

冻结门(mean_step 阈值 3.2/2.6,pos1 阈值 0.75)与 dflash2-official-probe-setup.md §1 一致，不因 rope 改造移动。

## 4. probe 脚本需要的改动(diff，不入库，等引擎开关落地)

`tools/dflash2_official_probe.py` 的现状结构已经支持逐腿 env 之外的唯一缺口：腿定义需要从单一 dspark 路径扩展为 `(dspark_path, env_overlay)` 二元组。待引擎 `INK_DSPARK_ROPE_PLUS1` 落地后应用如下 diff:

```diff
@@ leg_specs 定义
     leg_specs = {
-        'distilled': DSPARK_DISTILLED,
-        'official': DSPARK_OFFICIAL,
-        'embedded': None,
+        # (dspark_path, env_overlay): rope 臂通过 INK_DSPARK_ROPE_PLUS1 切换
+        'D0': (DSPARK_DISTILLED, {}),
+        'D1': (DSPARK_DISTILLED, {'INK_DSPARK_ROPE_PLUS1': '1'}),
+        'O1': (DSPARK_OFFICIAL,  {'INK_DSPARK_ROPE_PLUS1': '1'}),
+        'O0': (DSPARK_OFFICIAL,  {}),   # 可选第四臂
     }
@@ serve_leg() env 构造
     env['INK_SPEC_ND'] = '7'
+    env.update(env_overlay)   # per-leg rope 开关等
@@ 默认 --legs
-    ap.add_argument('--legs', default='distilled,official', ...)
+    ap.add_argument('--legs', default='D0,D1,O1', ...)
@@ verdict 判读
-    off = result['legs'].get('official', ...)  # 单臂逻辑
+    # 按 §3 判读矩阵:O1 主臂定分流，D1-D0 差定 rope 灵敏度写入 verdict 前缀
```

改动量 ~25 行，纯 python,probe 本体逻辑(chain 重建/byte-identity/vacuity 门)零改动。

## 5. 执行顺序(全部等 GPU 空档+引擎开关落地)

1. **引擎侧(非本任务，需 leader 派单）**：按 §2 实施 `INK_DSPARK_ROPE_PLUS1`(Metal 必需，CPU/CUDA 完整性),mock 82/82 回归，编译验证。预估 Metal-only 半小时，全 backend 一小时。
2. **probe 脚本应用 §4 diff**(~25 行，任何人可做的机械改)。
3. **点火**:`gpurun --no-lock` 三臂 `D0,D1,O1`,cap 90min。
4. 判读按 §3 矩阵；若 D1≈D0 且时间紧张，后续 SQ10-vs-bf16 对照(P1.5)可以复用同一开关框架。

## 6. 证据边界

- vendor `query_pos` 语义引自 upstream main `dflash/speculator.py` 行内代码(+89x 行注释上下文),DSpark 变体(anchor-as-first-prediction)共享同一 prepare-inputs 位置逻辑 `[原文]`;Inkling2 的 `Inkling2DSparkSpeculator` 不重写位置语义(speculator_config.py 只加 SM12 dtype 约束)`[原文]`。
- "官方 mtp 按 apos+1 训练"是**传递性推断**：官方权重在 vllm 上 acceptance 3.58 `[实测,PR#69028]`,vllm 位置语义是 apos+1 系，故官方权重至少在 apos+1 语义下健康；反向(它是否在 apos 语义下也健康)未知——这正是 D1/O1 对比要测的。
- 改动行数估计基于静态阅读，未编译验证；实际以引擎实施者为准。
- rope theta 取的是 `c.dspark_rope_theta`(manifest mtp_config);若官方与蒸馏在该值上不同，本设计全部失效——已核：sq10.strata manifest mtp_config 直读与官方 mtp_config 一致(审计 §3.2),不构成变量。
