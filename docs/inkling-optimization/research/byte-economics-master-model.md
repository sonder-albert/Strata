# Inkling-2-Mini on M1 Max：byte-economics 主模型（2026-12-13 综合判决）

把 12-08 kernel 探针系列、12-13 EcoSpec/速度扫描两条线的实测统一成一个
决策模型。**每 token 的 DRAM 字节流是硬约束；一切优化按其对字节流或
有效带宽的作用排序。**

## 1. 主方程

```
tok/s = BW_eff / bytes_per_token
现状  = ~65GB/s 有效(加权) / 2077MB  ≈ 30ms/token ≈ 33 tok/s (实测 30.3-30.7 吻合)
```

字节流分解（sq10 实测 manifest）：
| 组成 | MB/token | 占比 | 可压缩性 |
|---|---|---|---|
| loop trunk attn+ctrl(Q8_ROW) | 1365 | 66% | int4/nvfp4 → 2×,但减配禁区 |
| MoE 活跃 expert(sk2/3+SF4) | ~420 | 20% | 已 2-3bit,无空间 |
| unembed(S6) | 358 | 17% | 每 forward 一次,M 行摊薄 |
| outer trunk | 354 | 17% | 混合 |

（占比超 100% 因 unembed/outer 与 loop trunk 有口径重叠,以绝对值为准。）

## 2. 已封死的出路（全部有实测或判决档案,勿重开）

- kernel 带宽重写：生产形状达成 52-103% roofline,最多 1.2-1.4× 渐进,非杠杆。
- mpp-dir 小窗迁移：REJECT(leg 96,-13.4%)。
- MoE expert dedup：架构冻结（distinct 高是因为 token 驱动路由 q33）。
- INK_MOE_MMA 计算侧：0.84× 阴性结案。
- EcoSpec cost-aware 候选选择：draft-time 特征不存在（低于随机基线,三臂终审）。
- batch-1 nd 调深：全线单调恶化（22.5-28.5 vs nodraft 30.3）。
- pass 削减/Yoco/DSA/latentmoe/跨 pass KV 共享等架构魔改捷径：全死刑。

## 3. 活着的路（按期望收益排序）

1. **trunk 量化到 int4/nvfp4（唯一结构级杠杆,1.5-2× 端到端潜力）**
   - loop trunk 1365→~680MB/token,且 232MB/pass 进 SLC 射程,
     pass2/3 缓存命中正反馈（双重收益）。
   - **减配铁律冲突 → 必须走"量化+质量验证"路线**：sq10 本身已是量化,
     再降 bit 的质量门只能实测主流 bench(math500/gpqa/bfcl/lcb/ruler4k
     指纹在库,基线 bfcl 79.17/gpqa 49.75)。GGUF Q4 系社区版可作对照锚。
   - 前置：nvfp4 Metal PR（等用户点头）或 int4 自研 pack 路径。
2. **CB server / merged-verify（parallel 摊薄）**
   - verify per-row 14ms 中 trunk 流是共享字节,M 行摊薄;parallel>1 的
     batch 才是 amortize 正主。spec_decode 在 batch-1 亏 4.6% 的判决
     不适用于 batch 场景,反向加强 CB server 立项。
   - survival-score 槽位分配(LoopSeer 吸收项)是这方向的组件。
3. **小矩阵形状与 launch 开销的渐进改良（1.2-1.4× 上界）**
   - wk/wv 52% 达成率、数百 dispatch 的编码开销;收益真实但有限,
   在 1/2 之后排队。
4. **verify per-row 固定开销分解（理解性工作,服务 2/3）**
   - 14ms/row 中 expert 字节仅 5-8%;KV ~1-2ms;其余是 dispatch 链
     串行与 attention 行开销——分解后才能知道 CB server 的收益曲线形状。

## 4. 对主目标的诚实判断

**30 tok/s → 45-60 tok/s 的唯一现实路径是 trunk 量化+质量验证**;
其余一切（投机几何、draft 精进、kernel 重写）在这个字节流硬约束下
都是 ±10-20% 量级。这就是为什么 nvfp4 PR 和量化质量门是最高优先级——
不是因为它时髦,而是因为它是唯一够大的数。
