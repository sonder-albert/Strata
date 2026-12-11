# RUN15 VERDICT —— wrong-long 序整形:H2 FAIL,训练侧 termination 方向关闭

日期:2026-12-07 04:07(math500 落地)。判读按 run15-preregistration.md §2 判读树,无事后修饰。
状态:**终审**。

## 0. 一句话判词

**H2 FAIL —— wrong-long 研磨是分布深处行为,GRPO 组内序整形不足以压制;训练侧
termination 方向整体关闭,termination 问题移交推理期工程(cap/early-exit/draft 策略)。**
run15 不挑战 run10-step16 发布位,run14 配方是 termination 训练线的终点存档。

## 1. 门槛核算(全部按预注册门槛,无任何移动)

| # | 指标 | 门槛 | run15 实测 | run14 参照 | 判定 |
|---|---|---|---|---|---|
| H1 | math500 acc | ≥ 0.92 | **0.936** | 0.944 | PASS |
| H2 | math500 ntok 中位 | ≤ 200 | **333** | 274 | **FAIL** |
| H2b | math500 wrong-ntok 中位 | ≤ 600 | **1598**(n=32) | 1152 | FAIL(机制证据) |
| H2c | math500 correct-ntok 中位 | ≥ 200(反向保护) | 313 | 252 | PASS |
| H3 | math500 L5 acc | ≥ 0.78 | **0.851** | 0.858 | PASS |
| H4 | ifeval strict | ≥ 0.30 | **0.291**(154/541,cov 97.8%) | — | FAIL |
| H5 | gsm8k strict | ≥ 0.93 | **0.94** | — | PASS |
| H6 | loopstress | 0/24 | **1/24**(span32x3,loop_rate 4.17%) | — | FAIL |

coverage 1.000(math500 全 500 行 finished)。

判读树落点:**"H2 不过(研磨依旧)"分支**——不是 H2c 泄漏分支(H2c PASS,correct
侧思考长度未压缩反升 252→313),也不是 H1/H3 代价分支(能力指标全线噪声带内)。
整形面确实打在了它该打的地方,但**研磨本身没有动**:wrong-ntok 中位不但没降反而
从 1152 涨到 1598。这是最干净的失败形态——机制没有泄漏、能力没有代价,只是假设错了。

## 2. 关键数字(推理成本视角)

| 指标 | run15 | run14 | run10-step16(发布位) |
|---|---|---|---|
| acc | 0.936 | 0.944 | 0.944 |
| ntok 中位 | 333 | 274.5 | **217** |
| ntok 均值 | 491.6 | 393.4 | 333.1 |
| ntok p90 | 1083 | 870 | 741 |
| math500 总 token | 245,792 | 196,710 | 166,545 |
| 全跑墙钟 | 6439s | 5102s | 4321s |

run15 相比发布位 run10-step16:**acc 持平偏低,token 成本高 53%(中位)**——
即使不看 H2 FAIL,它也没有任何挑战发布位的资格。两层语义不适用(H4/H6 FAIL
没有需要否决的"挑战成功"),发布位维持 run10-step16。

## 3. 机制解读

wrong-long 研磨在 GRPO 组内序整形下不动,加上 §3 风险条款 3(研磨/思考边界模糊)
被证伪不是主因——H2b 反向移动 1152→1598 说明整形信号根本没有到达研磨行为本体。
合理的解释:研磨不是长度偏好问题,而是**错误轨迹内部的采样吸引子**——模型在
wrong 状态下进入重复推理模式后,局部步进分布自锁,组内 advantage 的标量信号
不足以改变逐 token 的采样路径。这与 raspy135 noloop(直接编辑 attention 矩阵)
和 Unbound v3(RL 奖励"干完活就闭嘴")形成对照:前者改了计算图本身,后者
奖励面比组内序整形宽得多。训练侧想要再战 termination,需要的不是更巧的 reward
而是另一类干预——这超出"序整形"这个方向的边界,按预注册关闭,不留尾巴。

## 4. 善后(按判读树)

1. termination 问题移交推理期工程:cap/early-exit/draft 策略是合法方向
   (cb-server v2 的 merged verify、d-cut 探测链均属此类,不涉及训练)。
2. run14-hardpool-step16 存档为 termination 训练线终点(acc 0.944/ntok 274/
   L5 0.858 是训练侧能交付的最好形态,但发布位仍是 run10-step16)。
3. 训练算力预算释放:Kaggle/魔搭/百度/Tinker 通道全部向 loom v6/v7 主线和
   engram 倾斜,termination 训练不再排队占卡。
4. 本实验的教训进 SKILL.md:错误轨迹研磨是采样吸引子不是长度偏好;组内序整形
   对深分布行为无效;H2c 反向保护线设计有效(PASS 排除了泄漏假说,让 H2 FAIL
   的判读无歧义)。

## 5. 证据位置

- 原始数据:/tmp/math500_run15-wronglong-step16.json(500/500)、gsm8k/ifeval/
  loopstress 同名前缀;orchestrator state 四腿 verdict=ok
- 判读脚本:/tmp/run15_verdict.py(与 docs/.../verdicts/run15_verdict.py 同源)
- 预注册:run15-preregistration.md(门槛未动)
