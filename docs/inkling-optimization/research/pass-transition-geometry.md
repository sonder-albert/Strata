# Pass 间几何测量——LoopDrive varloop 前提证伪(2026-12-05)

数据:tapdump gsm8k(n=152047 行)/math500(n=177483 行)tagged harvest,全位置统计。
工具:`tools/pass_cosine_probe.py`。输出:`/tmp/pass_cosine_probe.json`。
层语义:layer0/1/2 = pass1/2/3 同构位置 tap(v5/v23/v41),layer3 = ln_f 后最终 hidden。

## 结果(两域几乎逐位一致)

| 量 | gsm8k | math500 | 解读 |
|---|---|---|---|
| cos(pass1,pass2) | 0.350±0.056 | 0.346±0.053 | 跨 pass 表示**大角度旋转** |
| cos(pass2,pass3) | 0.409±0.063 | 0.407±0.066 | 同上,pass2→3 稍温和 |
| cos(pass3,final) | 0.304±0.101 | 0.296±0.099 | ln_f 后进一步远离 |
| δ12 = ‖h2−h1‖/‖h1‖ | 0.969 | 0.972 | pass2 的更新幅度 ≈ 整个 h1 的模长 |
| δ23 = ‖h3−h2‖/‖h2‖ | 1.024 | 1.025 | **pass3 更新幅度不减反增** |

## 判决:Inkling 的 pass 不是同一函数的迭代细化——LoopDrive 式 varloop/选择性 pass 前提证伪

LoopDrive 的经验法则:"loop 收益取决于该计算是否为同一函数的迭代细化"。若 Inkling 是迭代细化,应看到 δ23 << δ12(越往后更新越小、表示收敛)。实测 δ23 > δ12 且 cosine 全部 ~0.3-0.4——**每个 pass 做功能上不同的工作,表示空间在 pass 间大角度迁移,不存在收敛轨迹**。

这与既有证据链完全同向、且从静态度量升级为定量刻度:
- LoopCD 死刑(跨 pass 外推产生噪声)
- fg-probe 门 B(h1=0.115,浅 pass 行为不能替代深 pass)
- floodgates 门 A 的 layer1<layer0 反常(pass1→2 重组是真实结构现象)

## 含义

1. **varloop/early-exit/选择性 pass 对 Inkling 死刑加固**:不存在"某些层/某些 token 可以少跑 pass"的免费午餐,因为 pass 间不是细化关系而是分工关系。FP-Solve 式训练修复是唯一活路(早已确立)。
2. **pass1→2 的大旋转解释了为什么浅层草稿必须从头训练**:草稿要预测的是"pass3 语境下的未来",而 pass1 表示与 pass3 表示夹角大到几乎正交——任何浅层读出器都必须重建深 pass 的语境,这正是 DSpark/MTP 类独立 drafter 存在的根本原因。
3. LoopDrive 条目从 wave64 的"可做 varloop 动机证据"降级为**已回答**:答案是否。wave64 §1.1 的最小验证实验不需要再跑。

## 衍生问题(不立项,仅记录)

pass 间大角度旋转是否意味着 ctrlgate/depthKV 的"跨 pass 消息通道"承载了比预期更重的对齐负担?depthkv 训练结果落地后值得对照其 gate/bias 的学习幅度复查。
