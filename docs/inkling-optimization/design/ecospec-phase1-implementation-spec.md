# EcoSpec Phase-1 实现规格（2026-12-13，Phase-0 FULL-SPEED 判决后动工令）

前置：ecospec-port-design.md（判决框架）+ Phase-0 实测（headroom 0.285 FULL-SPEED，
窗口曲线 ratio(1)=0.682→ratio(4)=0.397，同层跨 pass expert 重叠 4.83/8 sep-1）。
本文档冻结 Phase-1 的三个引擎/管线改动，按依赖序排列。所有改动都是 sidecar：
env 不设则零 dispatch 零 host 开销，逐位一致性按构造不变。

## 缺口澄清（Phase-0 收割中发现的两个结构事实）

1. **TKD1 捕获门 M==1 使 verify-row 标签不存在**。现有 /tmp/ubar_topk.bin 全是
   M=1 decode 步。而 EcoSpec 的标签必须是 **verify window 的 per-row 路由**——
   M>1 行才是成本发生的地方。buffer 布局本来就是 [visit][max_batch][top_k]
   （meta 的 row_stride 字段预埋了多行扩展），捕获门是唯一限制。
2. **chain/tree 两路的 latent 持久性不对称**。tree 主干 s=1..main_len 的 latent
   已经持久化在 bd_tree_states[0..7]（9×256 槽）；chain 路径 bd_latent 每步被
   mrnn 覆写，**步骤级 latent 在图结束后只剩最后一步**。分支延续（Phase B）的
   latent 进 scratch 槽 [8]，只有最后一个分支存活。这决定两路的捕获插入点不同。

## 改动 1：INK_TOPK_DUMP 多行扩展（verify-row 标签通道）

引擎：ink_metal_runner.h 捕获门 `M == 1 && n_active_slots == 1` 放宽为
`M <= 8 && n_active_slots == 1`（tree 仍排除）。记录格式版本 v2：
- header magic TKD2，hdr[6] 保留 row_stride，hdr[7] = 本步 M；
- 每 visit 写 M 行（不足 M 的行不写），分析器按 hdr[7] 切片；
- pos 记录 step.pos[0]（window 首行），行间 pos 关系由 verify 语义重建
  （row m 对应窗口第 m 个候选位置）——需要验证：partial-reject repair forward
  是单行 M=1，与门兼容自然记录。
- **反空转**：首轮捕获必须观察到 M 分布有 >1 的行（draft-on 下必然），
  否则门扩展未生效，整轮 vacuous。
风险核验点（**2026-12-13 已核验关闭**）：verify rows 的路由逐行独立——
p_router_topk8 grid=M 每行独立 topk，且 wave29 vacuity-audit fix 已在 M>1 分支
加了 b_topk_idx → b_topk_trace 的逐行拷贝（runner.h:3654，按 M·top_k 展平拷贝，
布局天然 [row][k] 逐行）。**改动 1 不需要 MoE/router 侧任何 kernel 工作，
只剩捕获门放宽 + TKD2 格式写入，工程量回到 ~80 行。**

## 改动 2：INK_DRAFT_LATENT_DUMP=<file>（draft-time 特征通道）

环境变量新增。两路分开：

**chain 路径**（dspark_draft_block8）：
- 新增 buffer `bd_latent_steps = cx->alloc(8ul * 256ul * sizeof(float))`（惰性，
  仅 env 设置时分配）；
- chain 循环内 mrnn dispatch 之后插一条 `p_copy_f32`：
  bd_latent → bd_latent_steps + s·256·4。纯加法 dispatch，~1μs，
  不进数值路径（sidecar 纪律）。
- 图后 host 写 JSONL/binary：与 INK_DRAFT_TOP8_DUMP 相同 join keys
  (slot, apos, i, plen)，每行 256 fp32 latent + keys。格式二进制
  （256×4B + 16B key header）——JSONL 对 1KB/step 的数据太贵。
- 步 i 的语义：预测 draft token chain[i+1]（verify 行 i，pos=apos+i）之前的
  drafter 状态——与 top8dump 的 i 口径逐一对齐。

**tree 路径**（dspark_draft_tree）：
- 主干 s=1..main_len 的 latent 免费：bd_tree_states[(s-1)·256] 即是，
  host 侧直接读，零新 dispatch。
- 分支延续 latent（scratch 槽）不捕获第一版：EcoSpec Phase-3 路线 A 的
  重打分只需要主干+分支首层节点的成本估计，主干覆盖主链、分支首层由
  主干 latent + top3 候选 join 近似。若路线 A 实测显示分支深节点成本预测
  是瓶颈再补（写入时复制到另一 scratch 区，同理 ~1μs/步）。
- join keys 同 chain。

**分布偏移防线（design doc 已冻结，此处重申为验收门）**：训练必须用
draft-time latent，禁止任何 verify-time hidden 混入特征侧。离线 join 管线
的第一件事是写 vacuity 测试：同 (slot,pos) 的 latent 必须与 verify 前向的
hidden 统计可分（若不可分说明 join 错位，数据作废）。

## 改动 3：离线 join + predictor 训练管线（tools/ecospec_predictor/）

- `build_dataset.py`：三流 join——latent 流（改动2）× 标签流（改动1 的 TKD2）
  × top8 候选流（已有 INK_DRAFT_TOP8_DUMP，训练重打分目标时需要）。
  标签构造：对每个 verify window（首 pos 对齐链 anchor），聚合 window 内
  distinct (layer, expert) 集合，逐行输出 marginal-new-experts 序列
  （行 m 的 marginal = row m 引入的、rows 0..m-1 未覆盖的新 expert 数）——
  这是 predictor 的直接学习目标的中间量；per-visit 多标签二值向量是
  辅助目标（设计档 recall@8 ≥ 0.7 验收门用）。
- `train_predictor.py`：2×1024 MLP，输入 256 维 latent，输出 48 visits ×
  128 experts 多标签（共享 trunk + per-visit head 太宽则先砍到
  core-12×3pass 的 union 直预测，48 头共享）。训练地点：M1 Max 缝隙或
  魔搭（不占 eval GPU 队列——design doc 原话）。
- 验收门（design doc 原样）：held-out per-visit recall@8 ≥ 0.7；union 预测
  Jaccard ≥ 0.6。不达标降级 chain-only heuristic。

## 顺序与工作量

1. ~~读 ink_batch.h 确认 M>1 行路由逐行性~~（已核验关闭，见上）。
2. 改动 1 + 改动 2 引擎实现 + mock 回归（同一批编译，~130 行总计）。
3. batch-1 捕获协议重跑（ubar_expand_chain 同款 30-40min GPU）产出
   TKD2 + latent + top8 三流对齐数据。
4. 离线 join + vacuity 测试 + predictor 训练。
5. λ 标定（用 Phase-0 字节/ms 换算 + verrow 成本表 a=31.9+12.8·rows）。

依赖注意：改动 2 的 tree 路径零引擎成本可以先单独落地——但训练数据
必须等改动 1 的标签流，两改动同批合理。
