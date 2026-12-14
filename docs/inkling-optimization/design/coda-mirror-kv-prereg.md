# 预注册：coda-mirror-KV 探针（2026-12-14，LoopExit 吸收臂·本地 GPU）

> 依据：research/loopexit-deepread.md 第 3 条行动。LoopExit 消融证明 Coda-Prelude
> mirrored KV 配对在训练后不仅无损反而 perplexity 微优，且配对方式鲁棒
> （mirrored ≈ deepest-uniform）。Inkling 结构恰好对称：Prelude 层 0-5（6 层）、
> Core 层 6-17（12 层 ×3 pass）、Coda 层 18-23（6 层）——镜像配对自然成立：
> coda 层 18+i ↔ prelude 层 5-i（i=0..5）。
> 本文档在任何实现前冻结协议，防搬门。

## 1. 假设（可证伪）

H1：coda 层 18+i 的 attention 改为读 prelude 层 5-i 的 KV（自己不写不存 KV）后，
    gsm8k/math500 质量保留率 ≥ 99%（相对 sq10 基线同 harness）。
H2：KV 内存占用下降 ~8-12%（coda 6/24 层免存，loop core 是大头不变）——
    这是容量收益不是速度收益，batch 并发上限为主要受益者。
**H1 失败即 REJECT 结案**；H2 不需要实测门槛（结构推论，测量仅作记录）。

## 2. 关键否定性预检验（点火前必做，GPU-free）

LoopExit 的 coda 不存 KV 是**训练后**形态。training-free 改接线有两个已识别死因，
必须先静态核查再决定是否点火：
1. **attn_res / cross-pass 接线干扰**：Inkling 有 attn_res 机制（n_layers_per_attn_res_block=6），
   coda 层的 attn_res 查询可能依赖自身层 KV 的存在；若镜像删除 coda KV 导致 attn_res
   断路，H1 结构性必死。核查：hf_modeling 源码中 coda 层 attn_res 的输入来源。
2. **SWA 层分布**：sliding_window_size=1024 且部分层是 SWA——若 coda 层本身是 SWA，
   其 KV 本就局部，镜像收益缩水；若配对的 prelude 层是 SWA 而 coda 是 full-attn，
   窗口语义错配（coda 读到的 KV 只有 1024 窗），长上下文下 H1 必死。
   核查：hf config/源码中 SWA 层列表与 coda/prelude 的交集。
**任一核查命中结构性死因 → 探针取消，归档记录，不烧 GPU。**

## 3. 实验臂

| 臂 | 内容 |
|---|---|
| A 基线 | sq10.strata 现役（gsm8k/math500 指纹在库） |
| B coda-mirror | coda 18+i 读 prelude 5-i KV，自身 KV 不存不写；其余不动 |
| C coda-mirror-uniform | coda 全部读 prelude 层 5（deepest-uniform 对照——LoopExit 证据显示与 mirrored 近持平，若 B 死 C 活则配对对齐是敏感点） |

实现路径：ink_metal_runner 层 KV 接线重定向（coda 层 attention 的 KV 指针替换），
不涉及权重修改；INK_CODA_MIRROR=1/2 env 门控（1=mirrored, 2=uniform）。
**逐位一致性不要求**（接线改变输出自然变），验收走 bench 质量口径。

## 4. 验收门

- gsm8k n150 strict+lenient 双口径 + math500 n500，B/A 质量保留率：
  两件均 ≥0.99 → ADOPT 候选（进 CB server KV 预算设计）；任一 <0.97 → REJECT；
  中间带 → MARGINAL 第二轮确认。
- 反空转：B 臂必须验证接线真的生效——用 INK_TRAJ_LOG 或 probe 前向确认
  coda 层 attention 的 KV 读取地址与 prelude 层一致（非"env 没生效"的空跑）。

## 5. 排期

sq10-loopbridge 组（3 腿）+ sq10-base-plain 组（10 腿）之后，gpu_queue 候选池第三。
预检验（§2）即刻可做（GPU-free 源码审查），结果先行归档。


## 预检验结果（2026-12-14，§2 两项全 PASS——探针结构可行，准予排队）

**核查 1（SWA 分布）**：layer_types 缺省规则 = 层 i 满足 (i+1)%6==0 为 hybrid（full attention），
其余为 hybrid_sliding（SWA 1024 窗）。配对矩阵：

| coda 层 | 类型 | prelude 镜像 | 类型 | 窗口语义 |
|---|---|---|---|---|
| 18 | SWA | 5 | SWA | 一致 |
| 19 | SWA | 4 | SWA | 一致 |
| 20 | SWA | 3 | SWA | 一致 |
| 21 | SWA | 2 | SWA | 一致 |
| 22 | SWA | 1 | SWA | 一致 |
| 23 | full | 0 | SWA | **错配（唯一例外）** |

层 23 是唯一 full-attention coda 层而镜像层 0 是 SWA——处理方案：臂 B/C 中层 23
**不参与镜像**（保留自身 KV），只镜像 18-22 五层。KV 节省从 6/24 降为 5/24（~8%），
假设 H2 预期相应下调。若全镜像变体（含 23）后续有价值，作为独立臂另行评估。

**核查 2（attn_res 干扰）**：hf_modeling 源码确认 Inkling2LoopBlockAttentionResidual
是**深度块间 hidden state 混合**（attention_input/mlp_input 处注入），
输入是隐藏状态不是 KV——coda 层删除自身 KV 不影响 attn_res 通路。无结构性死因。

结论：探针结构可行，排队入 gpu_queue 候选池（sq10 两组之后）。
实现注意：metal runner 侧 SWA 层与 full 层的 KV 接线路径不同，
INK_CODA_MIRROR 只需拦截层 18-22 的 KV 写/读重定向到层 5/4/3/2/1。
