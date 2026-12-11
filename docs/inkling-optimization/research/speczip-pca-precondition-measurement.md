# SpecZip 前置测量:Inkling 3-pass hidden 方差谱(2026-12-07,wave87 行动项)

**测量动机**:wave87 SpecZip 登记的开放风险——"pass 维的 PCA 结构未知(跨 pass hidden 近正交,
persistence 0.055 已实测——每 pass 可能要独立 PCA 基,反而扩大 cache;先用一层 3 pass 的样本
量测方差谱再定方案)"。本文档关闭该未知量。**零 GPU,全部在既有 distill_windows.npz 上测量。**

## 数据与协议

- 数据:`distill-windows-out/distill_windows.npz` 的 `taps.npy`,shape (3000, 77, 4, 2304) fp32——
  3000 个 windows × 77 位 × **4 个 taps(dspark taps 配置 = visits 5/23/41/48)** × hidden 2304。
  visits 映射(engine ink_metal_common.h):5=trunk 末层(pass-0 深度),23/41=pass-1/pass-2 的
  core layer 5,48=序列末尾。采样:前 200 个 windows(~15,400 位置/条件),均值中心化后 eigvalsh。
- 注意:这 4 个 taps 混合了**深度维和 pass 维**,不是同一层跨 3 pass——比 wave87 设想的
  "一层 3 pass"更苛刻的检验(跨深度结构差异只会抬高表观分歧,压低共享 PCA 的收益)。

## 测量结果(原始数字)

| 条件 | r50 | r90 | r99 | cumvar@32%dim | top1 share |
|---|---|---|---|---|---|
| tap0 (visit 5) | 111 | 850 | 1778 | 0.875 | 0.045 |
| tap1 (visit 23) | 113 | 942 | 1884 | 0.855 | 0.053 |
| tap2 (visit 41) | 64 | 750 | 1753 | 0.898 | 0.065 |
| tap3 (visit 48) | 45 | 754 | 1781 | 0.897 | 0.111 |
| **joint(4 taps 拼接,9216 维)** | — | **820 (8.9%)** | 1518 | 1.000 @ 32% | — |

跨 tap 余弦(中心化后,2000 采样位置):tap2-tap3 最高(mean 0.314,p90 0.453——同 pass-2
内部),其余 pair mean 0.11-0.20,p90 0.19-0.30。

## 判决

1. **pass 分裂的恐惧不成立**:joint PCA(混合深度+pass)90% 方差只需 8.9% 维度
   (~11× 压缩),单 tap 90% 需要 32-41%(2.4-3.1×)。**联合基远优于 per-tap 独立基**——
   跨 tap 方差高度共享主成分,哪怕 tap 间余弦只有 0.1-0.3。SpecZip 的单一 PCA 基 +
   reverse water-filling 在 Inkling hidden 上按原样适用,不需要 per-pass 基膨胀。
2. **99% 方差集中在远小于 32% 的维度的论文前提在 Inkling 上更强**:cumvar@32% ≈ 1.000
   (joint),单 tap 也有 0.855-0.898。论文在普通模型上观察到 99%/32%,我们联合流上
   是 100%/32%——bit allocation 的头部集中度比论文假设更有利。
3. tap3(序列末 visit 48)top1 share 0.111 明显高于其他(0.045-0.065)——末端 hidden 有
   更强的主导方向(与深度注意力汇聚一致),bit allocation 时末端 tap 值得多分配。
4. **对 cache 体积的直接含义**:BF16 cache 9216 维/位置 在 11× 压缩下从 ~34-55TB 量级
   降到 ~3-5TB;同体积下 reverse water-filling 保更多成分。draft-alignment 蒸馏管线
   (tarat122/SpecZip 族)的成本瓶颈量级判断确认可行。

## 注意事项

- 样本量是 200/3000 windows 的子采样,谱形状稳定(r50/r90 跨 tap 一致),但正式发布
  前应在全量 3000 windows 上复算确认 top 成分无漂移(成本 ~40min CPU,随时可做)。
- 测量的是 dspark taps(5/23/41/48),不是全部 48 visits;蒸馏管线若用全部 pass 出口,
  谱只会更共享(同层跨 pass 的 cos 比跨深度更高——tap2/tap3 已示)。
- 原始数据:/tmp/speczip_pca_probe.json /tmp/speczip_crosspass_probe.json /tmp/speczip_joint_pca.json。

**行动**:wave87 SpecZip 的"trigger:draft-alignment 训练实验立项时第一批就做"的前置
未知量已关闭——立项时直接按单一 PCA 基 + RWF 设计,无需 per-pass 基预案。
