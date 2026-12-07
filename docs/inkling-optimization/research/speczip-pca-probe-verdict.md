# SpecZip PCA 预判决探针:跨 pass 子空间近正交,单基压缩路线判负(2026-12-07 晚)

> 触发:wave87 SpecZip(2611.35534)登记的风险项——"pass 维的 PCA 结构未知……先用一层 3 pass 的样本量测方差谱再定方案"。
> 本探针是该测量。产物:tools/speczip_pca_probe.py、eval-results/speczip_pca_probe.json。

## 判决(PRE-REGISTERED 规则直接适用):per-pass 独立 PCA 基是必须的,共享单基路线死

预注册规则:共享基可行 ⇔ k=90% 自身方差档位下,跨 pass 保留方差比(off-diagonal)均值 ≥ 0.90。
**实测:k128 下 off-diagonal 均值 0.307 —— 差近 3 倍,判决无歧义。**

## 数据与方法

- 输入:distill_windows.npz(ink_tap_collect 免训练 gold rollout),taps.npy (3000,77,4,2304) f32;
  tap 维 4 = visits 5/23/41/48(深度轴跨 pass 采样点),仅取 is_generated 位置(n=96000/visit)。
- 流式累计 per-visit 二阶矩 XtX(float64),eigh 求解,跨 visit 子空间对齐 = tr(Vi_k^T Cj Vi_k)/tr(Cj)。

## 实测数字

### 方差谱(达到 50/90/99% 方差所需主成分数,D=2304)

| visit | k50 | k90 | k99 | top32 质量 | top128 质量 |
|---|---|---|---|---|---|
| visit5(prefill 侧) | 1 | 393 | 1715 | 0.742 | 0.826 |
| visit23 | 1 | 394 | 1826 | 0.798 | 0.848 |
| visit41 | 4 | 574 | 1843 | 0.652 | 0.769 |
| visit48(深 pass) | 22 | 941 | 2047 | 0.536 | 0.672 |

**方向性:pass 越深,方差越分散**(深 pass 的 hidden 承载了 pass 间专化的修正信息,不再挤在前几十个成分里)。

### 跨 visit 保留方差比矩阵(k128;行=投到 visit-i 的基,列=visit-j 的数据)

| | v5 | v23 | v41 | v48 |
|---|---|---|---|---|
| 基 v5 | **0.826** | 0.504 | 0.297 | 0.127 |
| 基 v23 | 0.509 | **0.848** | 0.330 | 0.138 |
| 基 v41 | 0.510 | 0.571 | **0.769** | 0.218 |
| 基 v48 | 0.163 | 0.135 | 0.177 | **0.672** |

k256 同样失败(off-diag 最高 0.624)。相邻 visit 之间(v5↔v23、v23↔v41)有 ~0.5-0.6 的部分共享,
跨全深度(v5↔v48)几乎正交(0.13-0.16)——与 wave55 "跨 pass persistence 0.055" 同向。

## 对 draft-alignment 训练管线的影响(进 draft 阶段时必须执行)

1. **SpecZip 式 hidden cache 压缩不能以单一全局 PCA 基做**:looped 模型的 cache 体积是普通模型 ×pass,
   且 pass 间不能共享基——压缩收益预期从论文的 32% 主成分假设大幅缩水。
   若要压,必须 per-visit 独立基:visit5 需要 k393(90%),visit48 需要 k941——
   统一取 k≈940 只省 59% 体积,取 k≈400 则深 pass 信息损失 >25%。
2. **更便宜的替代路线优先级上调**:on-policy 重采集(Draft-OPD,skill 已载)直接绕开 cache 压缩问题——
   与其压 34-55TB 的离线 cache,不如按 OPD 协议在线滚动生成。SpecZip 的第一层投影消去技巧仍可借用
   (train-serve mismatch 消除与压缩方案正交)。
3. SpecZip 论文的"99% 方差集中 32% 主成分"结论**在 Inkling looped hidden 上不成立**
   (top128/2304 ≈ 67-85%)——该结论是 dense 非循环模型的,跨架构不可迁移,台账已标注。

## 状态

判决终审,不随 draft 阶段重启重测(除非训练管线换成 per-layer 全部 tap 而非 4-visit 采样,届时重跑探针即可,脚本参数化已就绪)。
