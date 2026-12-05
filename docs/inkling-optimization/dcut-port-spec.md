# D-cut 在线 verify 深度移植规格（pre-implementation, 2026-12-01）

依赖状态：q53 真实成本表校准（GPU 队列中）是本规格实现的输入门。
公式源：nanoattention dflash2.zig:177-274（行号锚定，Zeno 解剖验证）。
离线预校准（canonical-evidence.md）：r*=3@线性成本假设，非单调 acceptance
证明 per-chain 置信度输入有分辨力——必须完整移植，不做简化版。

## 移植组件

### 1. DCutState（host 侧，ink_serve.h）

```
struct DCutState {
  float verify_ms[8];      // per-depth cost table, EMA alpha=0.25, monotone-clamped
  float gamma;             // confidence calibration exponent, clamp [0.25, 4]
  bool initialized;        // first measurement extrapolates full table via default ratios
};
// default_verify_ratios (nanoattention): {0.598, 0.710, 0.780, 0.838, 0.887, 0.941, 0.974, 1.000}
```

选择：`r* = argmax_r U(r) / (t_draft + verify_ms[r])`，`U(r) = Σ_{k<r} surv[k]`，
`surv[k] = surv[k-1] · c_k^γ`。**γ 校准**：每 cycle 用当前 γ 前向模拟预测接受数，
对比实测，`γ ← γ·exp(0.08·err)`。成本表单调性约束：行数多成本不得更低
（前后双向 clamp 0.15ms 间隔——照搬，少一个约束都会退化，Zeno 警告）。

### 2. per-chain 置信度 c_k（kernel 改动，唯一新增 GPU 工作）

dspark 链式 drafting 当前只输出 token id。c_k 提取方案（按成本排序）：

- **方案 A（推荐，零新 kernel）**：dspark_meff_argmax_q8 已计算 argmax logit 值
  bv。扩展为同时写 top1-top2 margin（同一 reduction 内多追一个次优值，~10 行
  metal 改动）。margin 经离线拟合的 sigmoid 映射为 c_k。q53 的 verrow 数据
  （已含 margin！）就是这个映射的校准集——**校准数据已在手，无需新采集**。
- 方案 B：完整 softmax——V=200k 的归一化每步一次，成本不可接受。否决。
- 方案 C：c_k ≡ const（survival 表均值）。离线证据（p 非单调）说明损失分辨力，
  只作 fallback 对照腿。

### 3. 决策点接入

solo 链路径（ink_serve.h:1937-1951）：`spec_nd_rows` 当前由 EMAK/cap 决定。
D-cut 插入点：`nd = min(dcut_select(c[0..chain_cap]), cap-based-max)`。
注意与 EMAK 的关系：q37 已判 EMAK negative——D-cut 上线后 EMAK 应退役，
两者不可叠加（都调深度，信号冲突）。merge/batched 路径暂固定深度
（per-slot 决策在 merged batch 里形状必须统一，需形状静态化先行——
排在 nanoattention 复刻清单 #1/#4 之后）。

### 4. 计时输入（finishWaitSplit 式）

verify_ms 成本表需要每 cycle 的 verify 段 GPU 时间。当前 run_graph 返回
整段 GPU 时间——draft/verify 不分。最小实现：draft forward 与 verify forward
本来就是**两次独立 run_graph 调用**（dspark_draft_block8 vs forward_batch），
各自的返回值直接用，无需分段计时改造。验证此假设后再动工——若 draft/verify
在同一 run_graph 内才需要 nanoattention 式 split 计时。

### 5. 判决门（预注册）

- 离线模拟先行：用 q53 真实成本表 + margin→confidence 映射在 verrow 数据上
  重放，D-cut 选择的深度序列 vs 固定深度的成本效益必须 ≥10% 改善才进引擎
- 引擎 A/B：INK_SPEC_DCUT=1 env-gated；byte-identity 不受影响（只改深度不改
  语义——接受率变化是合法的），判决指标 = acceptance-weighted cost per token
- 失败回退：照抄 shouldDisableD2Gate 模式——D-cut 选择的深度连续 N cycle
  劣于固定深度则自动禁用并记日志

## 反 vacuity

witness：`[dcut] depth=%d gamma=%.2f cost=%.1f` 每 64 cycle 一条。
A/B 腿无 witness = invalid。模拟腿必须输出深度分布直方图（恒等于某深度 = 
实现没生效或输入无分辨力）。
