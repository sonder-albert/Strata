# Kaggle TPU v3-8 车道可行性评估(2026-12-07)

> 触发:GPU 周配额 30h 已透支(140639/108000s),实测 TPU 配额 72000s 完全未用。
> 问题:loom/depthkv/lla-probe/engram 训练 kernel 能否移植到 TPU 车道对冲 GPU 配额挤兑?

## 结论(verdict first)

**技术可行但移植成本高,不建议作为 12-12 之后的对冲主力;仅 lla-probe(零训练、纯前向)值得做 TPU 移植试点。**
TPU v3-8 每周 20h 免费额度是真实存在的增量算力,但我们 payload 的 CUDA 特异性集中在三个深层位置,
不是改 device 字符串能解决的。

## 事实(一手核验)

- Kaggle TPU = v3-8(8 核,96GB HBM 总量),周配额 20h,单次会话最长 9h,忙时排队(kaggle.com/docs/tpu)
- PyTorch 路径 = torch_xla(注意:PyTorch/XLA 项目 2026-11-15 归档停用,继任者 TorchTPU 面向 Cloud TPU;
  Kaggle  notebook 环境目前仍预装 torch_xla——这是一条**有保质期的车道**)
- TPU 无 CUDA;torch_xla 下 bf16 原生支持;XLA 图编译模型,动态形状/数据依赖控制流是性能杀手

## 移植成本清单(按 payload 审计)

1. **专家 JIT dequant(最重)**:train kernels 的 MoE 专家是 nvfp4/mxfp8 原生量化权重,每步按选中专家
   即时反量化。CUDA 上这是细粒度 kernel;XLA 下每步不同的专家选择模式导致重编译或退化。
   绕行方案:预处理阶段把全部专家一次性 dequant 到 bf16(19.5GB→52.8GB,超 HBM 一半但 v3-8 的
   96GB 装得下 bf16 全模型+adapter 优化器)——一次性成本高(单次会话 CPU dequant ~1h)但消除动态性。
2. **device/dtype 路径**:`torch.device('cuda')` 硬编码 ~5 处/kernel,`torch.cuda.memory_allocated`
   探针、bf16 autocast 语义差异——机械替换,1-2h。
3. **Muon/SparrowND 优化器**:纯 torch 张量运算,无 CUDA kernel,理论上直接可移植,但 Newton-Schulz
   迭代在 XLA 下编译行为需实测(矩阵幂次的 dtype 提升规则不同)。
4. **8 核数据并行语义**:torch_xla 默认 SPMD,单程序多数据;我们的 batch=1-4 adapter 训练不需要
   多核并行,可以只用 1 核(浪费 7/8 算力)或重写 mesh——**这是经济性杀手**:loom v6 单核有效
   吞吐可能只有 T4x2 的几分之一。

## 经济性核算

| 项 | GPU T4x2(现状) | TPU v3-8 单核 | TPU v3-8 8核 SPMD |
|---|---|---|---|
| 周配额 | 30h(已透支) | 20h(零使用) | 20h(零使用) |
| 有效吞吐(adapter 训练) | 基线 1.0 | ~0.3-0.5(单核+编译开销) | 需重写,未知 |
| 移植成本 | 0 | 1-2 天(lla-probe 半天) | 3-5 天 |
| 保质期 | 稳定 | torch_xla 2026-11 归档,车道有 sunset 风险 | 同左 |

## 建议

1. **不阻断 12-12 GPU 发射**——三 kernel 按原计划在 GPU 车道撞线。
2. **lla-probe 作为 TPU 试点**(零训练纯前向、无优化器、无专家 dequant 热路径——pass-margin
   probe 只需要 trunk forward):半天移植成本,验证 TPU 车道基本可用性。
3. loom/depthkv/engram 的 TPU 移植**暂缓**,除非 GPU 配额挤兑成为常态(连续两周无法排进)。
   届时优先做"专家一次性 bf16 化+单核跑通"而非 SPMD 重写。
4. 百度云 A800(20h 可用)+ 魔搭免费实例是比 TPU 移植更便宜的对冲——**先盘活已有 CUDA 车道**。
