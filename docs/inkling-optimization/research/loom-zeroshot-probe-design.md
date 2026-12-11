# loom-zeroshot 探针臂设计(2026-12-07,wave75 判决落地后)

状态:**设计稿,未实现**。点火条件:GPU 空档(主流 bench 五件套 + CB 激活链完成后),先于 loom v6 Kaggle 判决(12-12 配额)——探针结论要在 v6 数据落地**之前**到手,因为它改变 v6 的归因解读,而不是依赖 v6 结果。

## 要回答的问题(双向值钱)

zero-shot 垂直路由——冻结权重、不加任何训练参数、手工扫描注入强度——在 Inkling-2-Mini 上能白拿多少?

- **zero-shot 赢(显著改善)**:loom v6 的 trained-router win(若出现)归因打折——增益的大头可能是"垂直信息流本身存在"而非路由学习;stage-2 重心转向校准变换结构而非 router 容量。
- **zero-shot 输(parity 或负)**:trained router 的价值被反证——v6 若 win,增益只能归于学习到的路由;若 v6 也 parity,机制死刑判决更强(双重证据)。
- 无论哪种,成本是一天 GPU 内的一次性探针,换来整条 loom 线的归因基线。

## 设计(wave75 证据约束内)

**只允许的形态**(每一条都有文献死因背书):
1. 注入**必须经 gate 路径**(Inkling 训练好的 LoopMessage gate 就是阻尼器;TF-Looped 附录 G:无阻尼循环 PPL 13→1054)——实现上意味着注入项加在 gate 输出侧或复用 gate 的 sigmoid 输出作缩放,**不做 bypass 对照臂**(等价于已证发散形态,浪费 GPU)。
2. 复用**局部性 ±2 层半径**(post-hoc KV 复用文献的成功半径;远层无先例);同 pass 内,不跨 pass(pass 轴 wave74 已封案)。
3. 结构变换候选三档(手工,不训练):
   a. **identity**(裸复用,作为文献证伪的复现对照——预期差,但它的失败幅度本身是信息);
   b. **per-layer scalar calibration**(每层一个手工标量 α,网格扫描 {0.05, 0.1, 0.2, 0.4}——MiniCache 式校准的最小形态);
   c. **direction-normalized**(源实体 RMSNorm 后注入——BellowsKV 方向插值的近似)。
4. 评测:gsm8k 子集 n=100 + loopstress n=24(与 ctrlgate 探针同协议,直接可比),greedy byte-identity 不要求(这是质量探针不是速度 A/B),ntok 中位数作为行为漂移指标。

## 实现路径(零训练,纯推理期)

serve 引擎加 `INK_ZSLOOM=<mode>,<alpha>` env 门:decode 时对每个 query head,从实体注册表(pass 内 ±2 层 attention 输出切片,stride 与 loom v6 定义一致)取最近邻实体(均匀采样或固定 middle-head——**无 router**,这是与 v6 的本质区别),按 mode 变换后以 α·gate_out 缩放注入 pre-o_proj。
- 实体注册表内存:≤864 实体 × 128 维 × fp16 ≈ 220KB/序列,微不足道。
- 实现位置:ink_serve.h 的 pass 内 attention 输出 hook 点(headattn v6 payload 的同一接缝,但推理侧);工作量预估 0.5-1 天含 mock 验证。
- mock 回归:INK_TEST_ZSLOOM 确定性实体(常量向量),注入后输出必须确定性偏移——证明注入链路真实接通(anti-vacuity:α=0 必须逐位等于基线)。

## 判决规则(预注册,数据落地前)

| 结果 | 归因 | 行动 |
|---|---|---|
| 任一变体 gsm8k ≥ base+2pp 且 loopstress 无回归 | 垂直信息流 zero-shot 存在 | v6 win 归因打折;stage-2 校准结构优先;写报告把 zero-shot 列为 strong baseline |
| 全部 parity(±2pp 内) | 信息流需要 learned router 才能提取 | v6 win(若出现)全额归路由;v6 parity 则机制死刑证据 ×2 |
| 全部负向 | 即使阻尼路径内,手工注入也是扰动 | zero-shot 线关闭;v6 判决不受影响但 stage-2 必含 warmup 配方 |

样本量纪律:n=100 gsm8k 的噪声带宽 ±3-4pp——±2pp 门内一律判 parity,禁止过度解读。

## 与其他线的接口

- 不占用 Kaggle/云端配额(纯本地推理)。
- 与 engram 探针(fp16 probe ablation 门)独立,可同批 GPU 空档顺序执行。
- 若 zero-shot 显著赢,ctrlgate-retune 的目标函数应把 zero-shot 强度作为超参先验。
