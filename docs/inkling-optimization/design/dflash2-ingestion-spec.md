# DFlash2 摄入路径规格(wave53-draftalign P0 前置,2026-12-03)

状态:DESIGN。目标:用最低成本回答"官方 DFlash2 权重在我们的 target 上能不能到 ≥4.2 tokens/step",
一票分辨"引擎/摄入路径" vs "训练数据"问题。

## 对象

incoai/Inkling-2-Mini-DFlash2(本地 ~/dageno-modelbench/dflash2-analysis/,apache-2.0):
- 81 个 BF16 tensor,944MB。5 层 sliding-window attention 骨干(2048 窗口,rope 10000,
  is_causal=false!)block_size=8,每位置保留 top-16 候选,selector_rank=256 追踪一条自洽路径
- 关键部件:
  1. two-tap dynamic conv(attention_conv/mlp_conv:base_kernel [2,2,2304] + kernel_projection
     [576,2304],conv_group_size=16)——防块尾衰减
  2. candidate_selector:hidden_projection [256,2304] + predecessor/successor_codebook
     [201024,256] ×2(!!vocab 级码本,两块共 103MB)
  3. fc [2304,9216](target 4 层 tap hidden 拼接 4×2304=9216 → 2304)
  4. target_layer_ids [5,23,41,48] 与我们的 tap visits 完全一致(已验证)
- 陷阱(wave8/oMLX):checkpoint config **缺 num_target_layers 时静默退化为无投机**——
  本地这份 config 有 num_target_layers=48,但移植时必须显式校验

## 三条摄入路径评估

### 路径 A:nanoattention 环境对照(最低成本,推荐先行)
- nanoattention 已有完整 MIT-licensed 实现(src/mega/dflash2.zig 1943 行 + dflash2.metal 2337 行),
  实测 mean_step 4.64(M3 Ultra,官方 NVFP4 target + 官方 DFlash2,6/6 parity)
- **做法:直接在我们 M1 Max 上跑 nanoattention + 官方权重**,对照他们的 4.64(带宽归一
  预期 ~2.3-3.0,因为我们带宽一半)。若达到 → target 量化与权重本身无害,
  问题锁定在我们 strata 引擎的 drafter 摄入/训练;若达不到 → 环境级问题
- 成本:零开发,只需下载权重已齐(19.5GB hf-orig + 944MB dflash2 都在本地)+ 跑通他们的 binary
- 局限:回答的是"权重好不好",不能回答"strata 摄入错在哪";但 wave53 的 P0 本来就是这个分辨
- **风险:nanoattention 在 M1 Max 从未验证过(他们开发于 M3 Ultra);compile 期 zig 版本坑**

### 路径 B:strata Metal 移植(控制最强,成本最高)
- 工程量:4300 行参照实现的语义移植,其中:
  - attention 骨干(SWA 2048 窗口,32 头/8 kv 头,RoPE)——我们已有全部 primitive,中工程量
  - two-tap dynamic conv——新 kernel(kernel_projection 动态生成卷积核),小但新
  - candidate_selector——码本内积 + top16 + 路径追踪,逻辑复杂但算力小
  - 与 verify 管线的 block-8 接口——**最大未知数**:我们的 merged-verify 是 DSpark 链式结构,
    DFlash2 是"一次前向出 8 位置候选 + selector 路径"的并行块,verify 语义相同(链式接受)
    但 draft 输入构造完全不同(mask token 块拼接 vs 自回归链)
- 估计:2-4 天 focused 工程 + A/B 验证,违 bitwise 风险集中在 verify 接口语义而非算术
- 价值:移植后 DFlash2 成为 strata 一等公民,draft 对齐阶段的所有后续训练(HSM+HSGD 等)
  直接受益;且 cb-server merged-verify 可同时吃 DSpark 链和 DFlash2 块

### 路径 C:sglang 对照(仅交叉验证用)
- 官方 sglang image 有 DFlash2 集成(本地 sglang_inkling_dflash2.py 是 patch 参考),
  但需要 CUDA 环境——M1 Max 不可行,A800 lane 打通后可用作云端对照
- 排在路径 A 之后,不是必需

## 推荐序列

1. **路径 A 先行**(GPU 空档 1-2 小时):M1 Max 跑 nanoattention+官方 DFlash2,得 mean_step 数字。
   同时记录 strata 现状(官方 mtp.safetensors 摄入的 mean_step ~2.088)作对照
2. 若路径 A 证实权重无害 → **路径 B 立项**(draft 对齐阶段的第一个 infra 项目,
   在 cb-server merged-verify 成型后动手,复用其 verify 路径)
3. 若路径 A 也异常 → 方向反转:问题在 target 量化或硬件路径,先查 SQ-10 vs bf16 pos1 差(P1 审计)

## 验收标准(P0 判决)
- 路径 A mean_step ≥ 3.5(M1 Max 带宽归一后的保守线)→ 权重无害,distill 链路重造立项(P2 数据管线)
- 路径 A mean_step < 2.5 → 环境级问题,转 P1 审计优先
- 中间区间(2.5-3.5)→ 带宽归一不确定,补测 M3 Ultra 数字或加大 n 重测
