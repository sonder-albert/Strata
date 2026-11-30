# Vocab Shortlist — Engine 实施报告

日期: 2026-12-01 | 状态: 编译+mock 验证完成,GPU 验证腿待排 | 分支: inkling-metal-opt(本地 commit)
前置: vocab-shortlist-design.md(语义契约)+ vocab-shortlist-repack-report.md(产物 sq10-vsl24k.strata)

## 1. 实现决策(每条对应契约条款)

### 1.1 id 空间架构:后端边界之外全部是 original id

**核心决策:裁剪空间(crop space)只在两处存在——GPU 上的 logits/argmax 计算,和
serve 主机侧 full-row logits 缓冲。其余一切(token id 的每一次跨边界传输)都是原始
token id。**

- `forward_batch_argmax` / `forward_batch_cand` 在 backend 内部把 crop index 映射成
  original id 再返回(metal `runner_.vsl.map`,一次查表)。serve 的 verify 比较
  `tok == draft_ids[i]`、停止符判定、hist、gen_ids、协议 T 行全部零改动。
- full-row logits(copyout 到主机的 `logits_buf`)保持 **crop 空间**——penalties 需要
  整行时不可能展开成全 vocab(这正是契约要求的 reverse-map 场景,见 1.3)。
- `V`(serve)= crop 宽度 `vsl.n()`;所有 logits 行宽计算自动正确。输入侧
  (embed 查表、tokenize、prompt id 校验、KV)一律不动,prompt 里的表外 token 合法。

理由:spec decode 正确性依赖 verify 前向是真实模型分布。verify 输入 token 必须是
original id(embed 行按 original id 索引)。任何 crop id 泄漏进 verify 输入都是
正确性错误而非接受率损失——所以转换点全部放在产生处,不接受"偶尔泄漏"的设计。

### 1.2 env gate 与显式报错(契约:不静默退化)

`ink_vsl.h::ink_vsl_resolve` 三个硬错误,serve 与 metal backend 共用同一解析器:

| 组合 | 行为 |
|---|---|
| `INK_VOCAB_SHORTLIST` 未开 + manifest 内嵌 shortlist | **FATAL**:该文件 unembed 已裁剪,默认全量路径会越界读,不存在 bit-identical 可能 |
| `INK_VOCAB_SHORTLIST=1` + manifest 无 shortlist | **FATAL**:无可激活对象,拒绝猜测 |
| `INK_VOCAB_SHORTLIST=1` + unembed 行数 ≠ shortlist count | **FATAL**(metal backend 以真实张量行数校验;serve 侧行数未知时由 backend init 把关) |
| 默认(env off + 无 shortlist) | 完全不激活,代码路径逐字节未变 |

另加后端能力门:`supports_vocab_shortlist()` 默认 false,metal 返回 true。
CPU backend 不实现裁剪行——env on + CPU backend 组合 FATAL,防止全宽行写进
crop 尺寸主机缓冲的堆破坏(这是审查中发现的真实陷阱,不是想象的防御)。

### 1.3 penalties reverse-map(契约原样实现)

`sample_logits` / `verify_draft_logits` 增加可选 `const InkVsl* vsl` 参数(默认 nullptr
= 默认路径逐语句不变):

- hist 计数仍按 original id 聚合;施加 penalty 时 `vsl->unmap(orig)` 反查 crop 行,
  **表外 = -1 = skip**(int32 数组,init 一次构建,大小 = max_id+1 ≈ 200058 项)。
- 采样返回的 crop index 在函数返回前 `vsl->map()` 转 original id——调用点零改动。
- `verify_draft_logits` 非 greedy 路径:draft token(original id)入口一次 unmap
  成 crop;表外 draft token 得 `draft_pos=-1` → p_draft=0 → **永远拒绝**,这正是
  契约"draft 表外提案永拒"语义的正确实现(分布上该 token 概率为 0)。

### 1.4 SCORE 协议:显式拒绝(选了成本低的分支)

shortlist 模式下 SCORE 收到 `SCORE_ERR <rid> shortlist_mode`。
**理由:裁剪后 full-vocab logits 在这个进程里物理上不存在**(unembed 只有 24782 行),
全量回退需要保留 341MB 原始 unembed 副本——违背了裁剪的全部意义。设计文档 D1 的
KLD gate 本来就用同一 teacher 两次前向测量,应在**全量权重引擎**上跑 SCORE,
shortlist 引擎的拒绝不影响 gate 测量有效性。已在解析后、排队前拒绝,协议形状合规。

### 1.5 copy-proposal 成员资格过滤(契约原样实现)

serve 侧 `copy_proposals` 输出后:vsl active 时截断到第一个表外 token
(`vsl.contains` 查表)。首 token 表外 → 不提案。表外提案必然永拒,截断是纯收益。
backend `copy_spec_step_greedy` 的 verify 比较在转换后(original 空间)进行,语义不变。

### 1.6 draft 侧:**共享 target unembed,已同步裁剪**(契约要求的先查清楚)

查证结果:DSpark/DFlash2 draft 的 unembed **就是** target 的
`model.llm.unembed.weight`——所有 draft logits 路径(`dspark_draft_block8`、
`dspark_draft_tree`、`dspark_draft_beam_tree`)都走
`push_trunk_linear(ds, "model.llm.unembed.weight", ...)`。裁剪自动生效,
draft 内部 argmax/topk 天然 crop 空间。配套的转换:

- **新增 kernel `ink_vsl_remap`**(ink_metal_dspark.metal):in-graph 把 draft chain
  产生的 crop id 就地改写为 original id。插入点:产生 argmax/topk 的 reduction 之后、
  下一步的 embed/markov 行查表之前(block8 chain meff+非meff两处、tree main-chain
  chain+top3、tree 分支 continuation、beam4 init+select)。非 shortlist 模式不编码
  任何 remap dispatch——默认图逐字节不变。
- beam-tree 的 pool 节点 tok(beam4_select 从未 remap 的 key 写入)在主机侧树抽取的
  唯一读取点转换一次。
- `markov_w1`/`M_eff`/`dsp_init` 全按 original id 索引输入侧——不动。
- dflash FD-probe 路径(INK_DFLASH_FD):verify argmax 转换后比较,提案本来就是 original。
- **接受率语义**:draft 永远提不出表外 token(crop 空间没有该行),永拒消失。
  draft 质量本身不变——草稿模型分布同样被裁剪,与 target 一致。

### 1.7 kernel 审计结果(任务要求:发现硬编码列报告而非硬改)

**未发现 vocab 大小硬编码。** 全部 unembed/argmax/topk kernel 行数/stride 均参数化
(`constant int& N/V`)。两处注释提及字面量但非常量:`ink_argmax_rows` 注释
"V = 200058"、`markov_w1` 注释尺寸——实际全走参数。`ink_unembed_topk_sk6_mm8`
的 tile 计数由 host 侧 `(vn+63)/64` 推出,bd_tk_part 暂存按 3136 tile 上限分配,
裁剪后只用 388 tile,容量向下兼容,无需改动。

## 2. 宽度替换清单(vn = crop 宽度或原 vocab_unpadded)

`ink_metal_runner.h` 30 处 `c.vocab_unpadded` → `vn`(全部是 unembed GEMM N、logits
行宽、argmax/topk stride、meff 构建)。`c.vocab_padded` 的输入侧用途(embed 查表
边界、markov 表 stride)**原样保留**。`ink_metal_backend.mm` 5 处 copyout/检查宽度
→ `runner_.vn`。`b_logits` 分配保持 `vocab_padded` 宽(容量过剩,行 stride 由
kernel 参数决定,无重叠);`bd_meff` 系列同样容量过剩。这是有意的保守选择:
省 GPU 内存不是本任务目标,宽度语义零歧义才是。

## 3. 改动文件清单

| 文件 | 改动 |
|---|---|
| `engine/src/inkling2/ink_vsl.h` | **新增**:InkVsl + ink_vsl_resolve 共享解析/校验 |
| `engine/src/inkling2/ink_manifest.h` | manifest `vocab_shortlist` 数组解析 |
| `engine/src/inkling2/ink_backend.h` | `supports_vocab_shortlist()` 能力门 |
| `engine/src/inkling2/ink_serve.h` | vsl 解析+V 宽度+penalties reverse-map+id 映射+SCORE 拒绝+copy-proposal 过滤+repair 路径 argmax 转换 |
| `engine/src/inkling2/metal/ink_metal_common.h` | metal 侧 manifest 解析(独立解析器)+GGUF 路径拷贝 |
| `engine/src/inkling2/metal/ink_metal_runner.h` | vn 宽度全替换+vsl 表上传+remap 插入(7 处)+beam pool 转换 |
| `engine/src/inkling2/metal/ink_metal_backend.mm` | argmax/cand 输出映射+spec/copy 步骤 ver_ids 转换+能力门 |
| `engine/src/inkling2/metal/ink_metal_dspark.metal` | 新增 `ink_vsl_remap` kernel |
| `engine/src/inkling2/ink_prefix_mock.cpp` | INK_TEST_VSL mock 裁剪模拟(crop 行+original id 边界契约) |
| `engine/src/inkling2/test_shared_prefix.py` | +8 个 VocabShortlist 测试(59→67) |

## 4. 编译/测试结果

- `engine/build/inkling-mac`: **ninja 干净**(strata-inkling + metal 静态库链接成功,
  embedded shaders 含新 kernel)。
- `engine/build/inkling-mock`: **ninja 干净**。
- mock 回归: **67/67 通过**(原 59 个不降 + 8 个新增):
  - `test_greedy_decode_ids_are_original_and_on_list` — 端到端 id 映射,逐 token
    对拍 reference 复发模型
  - `test_spec_stream_matches_plain_stream` — spec vs plain **逐字节一致** + 对拍 reference
  - `test_penalties_reverse_map_hits_the_on_list_row` — 证明 reverse-map 命中正确行
    (身份映射 bug 会被抓:crop row 6 vs 7)
  - `test_penalties_skip_off_list_history_without_corrupting_rows` — 表外 skip 不污染
  - `test_score_is_refused_in_shortlist_mode` — `SCORE_ERR vsl1 shortlist_mode`
  - `test_copy_prop_path_stream_matches_plain` — INK_COPY_PROP=1 流一致性
  - `test_gate_off_with_embedded_shortlist_is_a_hard_error` / `test_gate_on_without_shortlist_is_a_hard_error` — 两种非法组合 exit 1 + 显式 ERR
- 默认路径 bit-identical 证据:59 个旧测试无一改动全部通过(vsl inactive 时
  sample/verify 函数逐语句未变;runner 不编码 remap dispatch;宽度 vn == vocab_unpadded)。
- 手动 smoke:vsl 模式 boot 的 INFO 行 `vocab=40`(crop 宽)确认宽度贯通。

## 5. 未覆盖项(诚实边界)

1. **GPU 验证零覆盖**:本机 GPU 队列在跑 canonical bench(q36-51),铁律禁止任何
   strata-inkling 进程。所有 metal 侧改动只有编译+静态审计,无一次 GPU 执行。
2. **in-graph remap 的图内时序未验证**:block8/tree/beam 三族的 remap 插入点按
   mjoint/meff kernel 的消费顺序静态推导。若某处时序错,后果是 draft 质量塌(接受率降)
   而**不是**正确性错误(verify 输入/host 转换路径独立正确)——但必须在 GPU 腿上确认。
3. **CLI 诊断路径未完全转换**:`--bench`(ink_main.cpp logits 缓冲按全宽分配,copyout
   较短——行内容正确但属未审计语义)、`ink_metal_main.cpp` selfcheck/agree 探针的
   top1 id 是 crop index。serve 协议路径(生产路径)完全覆盖;诊断工具在 GPU 腿一并修。
4. **early-exit(INK_EE)**:argmax id 为 crop index,但 ee 决策只用 softmax prob
   (b_argmax_p),无语义影响;默认 off。
5. **copy-proposal 截断过滤无确定性 mock 测试**:mock 的塌缩分布产生不出"len-5 重复 +
   表外续延"的确定性序列(穷举 4000 次无果)。过滤逻辑 6 行、有流一致性测试兜底,
   但截断本身的定点验证留待 GPU 腿用真实流量。
6. **CPU/CUDA/HIP/SYCL backend 不支持**:能力门显式 FATAL。CUDA 若需要裁剪是独立任务。
7. **SCORE 在 shortlist 引擎不可用**(设计决策,见 1.4)——KLD gate 必须在全量引擎测。

## 6. GPU 验证腿需要的输入(后续队列任务)

1. **输入**:`~/dageno-modelbench/sq10-vsl24k.strata` + env `INK_VOCAB_SHORTLIST=1`,
   对照组 `sq10.strata` 无 env。
2. **验证项**(按优先级):
   a. **加载 smoke**:vsl 模式启动到 READY,stderr 打印 shortlist active 行。
   b. **decode 正确性**:同一 prompt 贪心输出 vs 全量引擎——预期**不** bit-identical
      (有损变更,表外 token 概率归零);验收标准是生成全部 ∈ shortlist + 终止正常 +
      无 off-list id 出现在 T 行。
   c. **spec decode 接受率**:dspark tree 链接受率不应崩塌(remap 正确则接受率 ≈
      全量水平;塌到 ~0 说明 in-graph remap 时序错)。
   d. **速度测量**:TPROF/TIMELINE 下 unembed 段 GPU 时间应从 ~358MB 权重读取降至
      ~44MB;期望 decode tok/s +15-25%(repack 报告修正口径 ~300MB/token-step)。
   e. **copy-proposal**:INK_COPY_PROP=1 + 真实长代码生成(高重复率),confirm
      drafts_accepted_copy 不劣化。
   f. **CLI 诊断修正**:--bench/selfcheck 的 crop index 显示问题(本报告 5.3)。
3. **禁止项**:不要在跑 canonical bench 的窗口内启动;KLD gate/多语言 bench 是
   设计文档 D 节的独立验证(在全量引擎上跑 SCORE)。
4. **铁律豁免登记提醒**:上线前必须在 SKILL.md 显式登记"第一个故意有损 decode 变更"
   (设计文档 D4)——engine 工作本身不含此登记。
