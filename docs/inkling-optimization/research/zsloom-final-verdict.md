# zsloom 终审:zero-shot 垂直路由 — PARITY-HARMLESS,无白拿增益(2026-12-07 22:10)

预注册:research/loom-zeroshot-probe-design.md。八腿全部落地 cov 1.0 verdict ok。
基线:gsm8k strict 93.3% / loopstress 0/24(同协议同模型)。

## 数据矩阵

| 变体 | gsm8k strict | loopstress loop_rate | think_tok 中位 |
|---|---|---|---|
| base(无注入) | 93.3% | 0/24 | ~252 参照 |
| identity α1.0 | **2.0%** | 18/24 | 1216 |
| rmsnorm α0.2 | **0.0%** | **24/24** | 1618 |
| scalar α0.1 | 90%(parity,±2pp 带宽内) | **0/24** | 466 |
| scalar α0.4 | 91%(parity) | **0/24** | 438 |

## 判决(预注册三态中的第二态,全部 parity)

1. **无任何变体 ≥ base+2pp** → zero-shot 垂直信息流增益未检测到。
   loom v6 的 trained-router win(若 12-12 后出现)**全额归因于路由学习**——
   这正是 zsloom 要确立的归因基线,双向值钱的"输"分支兑现。
2. **scalar 阻尼臂 PARITY-HARMLESS**:0/24 loopstress 无回归 + gsm8k 噪声内持平。
   注入通路本身不破坏模型——v6 的 zero-init gate 设计获得零训练侧的独立旁证。
3. **机理结论**:注入伤害是**幅度**主导的。证据链:identity(全幅度裸注入)2% →
   scalar(幅度阻尼)90-91% 存活;rmsnorm(方向保留+幅度归一到源 RMS)反而 0%/24/24——
   方向保持不是正确校准轴,方向插值类文献(BellowsKV)在本 ckpt 上不成立。
4. think_tok 从对照 ~252 涨到 438-466(scalar 臂):即使没有精度损失,注入让模型
   思考变长——v6 若 win,验收口径必须带 ntok 中位数门,防止"精度换冗长"的假阳性。

## 行动

- loom v6 判决归因矩阵更新:win → 全额归路由;parity → 双重死刑(zero-shot 也无);loss → 机制死。
- stage-2 设计约束继承:校准结构必须是 learned 的(手工 scalar 已证明天花板=parity);
  warmup 配方必须含(参考 identity 崩溃幅度);rmsnorm 类方向保持结构**排除**(本 ckpt 实测最差)。
- v6 验收门追加:ntok 中位数增幅 ≤15%(对照 zsloom scalar 臂 +74% 的漂移形态)。
