# 预注册：trunk int4/nvfp4 量化质量门实验（2026-12-13）

> byte-economics 主模型结论的直接后续：trunk 量化是 30→45-60 tok/s 唯一结构级
> 路径,但减配铁律要求质量门先行。**本文档在任何实现动工前冻结实验协议,
> 防止事后搬门。**

## 1. 假设（可证伪）

H1: loop trunk 的 attn/ctrl 权重（Q8_ROW,1365MB/token 的 66%）从 8bit 降到
    ~4bit 后,主流 bench 五件套质量保留率 ≥ 99%（相对 sq10 基线,非绝对提升）。
H2: 端到端 decode tok/s 提升 ≥ 1.35×（字节流减半的理论上界 ~1.9×,
    SLC 缓存命中正反馈不预注册——若出现视为额外证据,不依赖）。
**H1 或 H2 任一失败即 REJECT**,不存在"质量亏一点但速度快很多"的折中分支——
减配铁律优先于速度。

## 2. 实验臂（全部同基座同 harness）

| 臂 | 内容 |
|---|---|
| A 基线 | sq10.strata 现役（指纹在库:bfcl 79.17/gpqa 49.75/lcb 24/ruler4k 87.39/math500 94.4）|
| B int4-trunk | loop trunk attn/ctrl 权重 8bit→int4(Q8_ROW→新 pack),其余不动 |
| C 社区锚 | 官方/社区 GGUF Q4_K_M（若有对应转换）——外部参照,非判决对象 |

臂 B 的量化方法冻结：**per-row group-64 scale 非对称量化**（与 SQ 系兼容的
pack 格式,具体内核格式属实现细节）;ctrl 路径与 attn 同法。token embedding
与 unembed 不动（S6/Q8 原样,不在 trunk loop 内）。**router/gate 权重不动**——
expert 选择对量化噪声最敏感,且字节占比小。

## 3. 验收门（全部预注册,不得事后修改）

质量门（bench 五件套,各腿 harvest 与 eval 编排器标准流程一致）:
- 每件质量保留率 = B/A ≥ 0.99;**任一件 < 0.97 → H1 失败 REJECT**;
  0.97-0.99 区间 → 判决为 MARGINAL,需第二轮确认跑才允许 adopt。
- mtbench judge 非阻塞沿用。
速度门:
- 同负载 specpath_speed_sweep nodraft 臂 tok/s,B/A ≥ 1.35。
- greedy byte-identity **不要求**（量化改变权重,输出自然变;这是质量门
  存在的理由）——但 per-request 内部一致性（同输入两次输出相同）必须成立,
  验证 kernel plane 无宽度依赖数值混杂。

## 4. 反空转与失败语义

- bench 腿必须走完主流五件套,不接受短 JSON 或单一 bench 外推。
- 若 B 臂质量 REJECT:记录归因（哪些层/pass 的量化敏感度最高,可用
  per-layer selective 量化作为后续——但那是**新实验**,本案结案）。
- 若速度门失败而质量过:说明 pack/dequant kernel 效率不足,案件转为
  kernel 工程问题,架构判决不变。

## 5. 工作量预估与依赖

1. int4 pack 格式 + Metal dequant GEMV kernel（trunk Q8 形状的 4bit 版）：
   引擎工作 2-3 天当量。nvfp4 Metal PR（dense GEMV 已绿）若先开成,
   其 kernel 基元可复用——**依赖用户点头开 PR,但不阻塞**（int4 pack
   是独立格式,不依赖 nvfp4 的 fp4 语义）。
2. 转换器：strata 权重 in-place repack 工具（sq10.strata → sq10t4.strata 实验件）。
3. bench 跑数：五件套 ~4-6h GPU(本地)或 Kaggle 配额周。
4. **点火顺序建议**：先做转换器+单测（GPU-free CPU 路径验证量化误差分布,
   若 per-layer 误差在某些层爆炸则提前预警 H1)→ kernel → smoke → bench。
