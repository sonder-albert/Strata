# 三判决同日落定:copy-prop / batch-invariance / ubar-dedup fork(2026-12-07 23:10)

## 1. batch-invariance 探针(94 腿,预注册判决规则命中第二分支)

| 臂 | 4 prompt 逐位一致 | 关键发散 |
|---|---|---|
| draft ON | 2/4 | essay@116, repeat@2 |
| draft OFF(对照) | **1/4** | repeat@2, math@125, code@171 |

**预注册判决执行**:draft-off 对照也发散 ⇒ 纯调度/数值起源证实,
**验收口径正式切换为 per-request 对串行基线逐位一致**;跨调度 batch-invariance
在本引擎声明结构性不可达(verify 行组成随调度变、MoE kernel 派发随 M 变)。
含义:① vmerge 的 RED 证据(bpdiag-v2)需要重新以 per-request 口径复核——
draft-on 的 essay/repeat 发散可能部分是同一噪声;② 所有未来 A/B 的 byte-identity gate
必须固定并行度形态比较,跨形态比较无意义。
repeat@2 两臂同现:周期文本的 logits 持续近 tied,是数值翻转的易感地形,非腐败证据。

## 2. copy-prop 单槽速度判决(93 腿):REJECT default-on

B(copy on)实测 copy_paths=88、offered 645、accepted 452(70%)——激活非空。
但:tok/s 34.7 vs A 42.2(**慢 18%**)、总接受率 69.4% vs 83.9%、混合流量 4/8 发散。
机制:copy 链与 ngram/draft 在单槽内**互相挤占 spec 窗口**——copy 接受 452 个的代价是
ngram 接受从 1392 跌到 550(净损失 942 个便宜 token),且 copy 链 verify 同样耗深度 pass。
注意发散按 batchinvar 新口径**不构成腐败证据**(同形态内 parallel-1 vs parallel-1,
发散应另查——但 copy 改写 spec 窗口组成本身就改变数值路径,同口径下也预期发散)。
**判决**:copy-prop 不 default-on;保留 env 门。剩余价值域=高重复编辑负载的定向场景
(86d 周期文本 100% 接受),发布材料中定位为 workload-specific 开关而非通用优化。

## 3. ubar dedup fork 判决(wave91 spec 执行完毕)

vf 成本曲线:ms = 31.9 + 12.84·rows(R²=0.89,b 95% 区间 10.7-15.1)——
**每 verify 行边际成本 12.8ms,固定成本 31.9ms/forward**。
ū(n)(同 pass 相邻 token 专家重叠):n=2 中位 0.94 → n=9 中位 0.57。
按 spec 判决矩阵(引擎带 r∈0.32-0.75):
- n≤3:REREAD-TUNE(ū>0.75 区)——小窗口 dedup 必亏;
- n=4-9:CONDITIONAL——ū 0.58-0.74 落在引擎带宽比区间腹心,
  只有实测 Metal dedup kernel 有效带宽才能定。
**方向含义**:Inkling 相邻 token 的专家路由重叠低(路由熵高),dedup 收益空间窄;
verify kernel 投资方向**转向 per-slot re-read 调优**(tile 组织/带宽利用)而非 dedup 架构。
EcoSpec 的含义反向:重叠低 ⇒ cost-aware selection 的收益上限大(与 wave90 立项方向一致)。
ecospec_phase0:294 steps INCONCLUSIVE——数据量不足,可作为 draft 阶段的前导测量重跑,不阻塞。

## 行动汇总

- serving-exactness 口径切换已入 skill(batch-invariance 不可达 + per-request 新规)。
- copy-prop REJECT default-on 进 negative-results。
- verify kernel 投资方向判决:REREAD-TUNE 优先,dedup 架构冻结除非 Metal kernel 带宽实测翻盘。
