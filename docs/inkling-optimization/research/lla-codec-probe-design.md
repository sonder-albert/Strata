# LLA codec-fitting probe 设计+预注册（2026-12-12 23:55，GPU-free 设计档）

## 上游依赖与定位

lla-spectrum-probe（12-12 收割）判决：
- **PREMISE HOLDS**:loop 轴 K/V 冗余 e1_mean=0.868（噪声底 2.2×）——压缩通道 OPEN。
- **谱结构**:V 的跨 pass 差分低秩（eff_rank_norm 0.20-0.24, top16 能量 58%）,K 分散（0.38-0.58)——codec 应 V-first。
- margin23 +0.696 NLL:pass-3 贡献实质为正，固定 3-pass 不动——压缩只能省显存/带宽，不能砍 pass。

本探针回答下一个问题：**在 forward-only、零训练的条件下，pass-2/3 的 K/V 相对 pass-1 的差分能压到什么程度，质量损失才开始显著？** 这是 depthkv/LLA 系所有训练方案的下界标定——如果 training-free codec 已经在某个压缩率下保持质量，训练方案必须打败这个免费基线才有存在价值（与 draft 阶段"训练型 drafter 必须赢过 training-free MTP+LoopSeer"同一纪律）。

## 探针设计（inference-only，无 backward，配额 ~1.5-2h）

**载体**:Kaggle T4,原生 ckpt streaming loader(depthkv_common.load_native_inkling 复用），
forward-only + KV 注入 patch。序列：gsm8k 风格推理文本 64 条 × seq1024（训推同分布，
复用 inkling-train-texts dataset 的自然：推理混合）。

**注入机制**： hook 进 loop pass 2/3 的 attention KV 装配点，把 pass-p (p≥2) 的 K/V 替换为
`codec_p(K_1, V_1, ΔK_p, ΔV_p)` 的重建输出，其余路径不动。pass-1 永不压缩（锚定）。

**codec 臂（V-first，按谱证据排序；K 的对应臂在 V 出结果后才投资）**:

| 臂 | codec | 压缩率（V) | 预期成本 |
|---|---|---|---|
| V0 | 无压缩对照（pass-through) | 1× | 基线 |
| V1 | ΔV_p 直接 int8 per-row 量化（base=pass1 V) | ~2× | 零训练 |
| V2 | ΔV_p int4 per-row groupwise(g=32) | ~4× | 零训练 |
| V3 | 秩16 低秩分解 ΔV_p≈U_p S V^T（校准截断 SVD,eff_rank 证据） | ~6-8×（维度依赖） | 校准 only |
| V4 | V2 × V3 复合：先低秩再 int4 量化残差 | ~12× | 校准 only |
| V5 | TALA-lite 参照：全 token-embedding 共享 base + per-pass 低维 stage（无训练版，直接投影） | 12×+ | 校准 only |

**判决指标（预注册，可证伪）**:
1. 主指标：注入后 greedy 生成与 V0 对照的 **token 一致率**（前 128 token,exact-match 比例）;
2. 副指标：NLL 偏移（teacher-forced,V0 为 0 基准）、首散点位置分布；
3. 判决门：
   - token 一致率 ≥95% 且 ΔNLL <0.02 → 该压缩率 **FREE-WIN**(training-free 可用，进引擎适配评估）;
   - 一致率 80-95% → TRAINABLE-ZONE（免费版有损但近，训练 codec 有存在价值）;
   - <80% → 该压缩率死亡，更激进臂不再点火（臂间有依赖序：V2 死则 V4/V5 不点）。
4. 反空转门：V0 pass-through 必须 100% 一致（验证 hook 注入机制本身无损），否则全轮 vacuous。

**成本会计**:forward-only,无 optimizer/无 backward。64 条 × 6 臂 × ~2min/条（T4 forward 实测外推锚：lla-probe 同类吞吐）≈ 12-13h？——**不行，超支**。重算：lla-probe 110min 做了全套谱分析含多 pass 前向，单条 seq1024 三 pass 前向实测量级是秒级不是分钟级。保守按 20s/条/臂：64×6×20s=128min ≈ 2.1h。进槽后前 3 条计时校验，若 >60s/条/臂立即缩到 32 条。

## 点火纪律

- **当前不点火**:depthkv v8 在 QUEUED（已 4h+),engram 待重推，双槽占用。
- 点火触发（满足其一）:① depthkv v8 终态收割后槽空且本周配额余量 ≥2.5h;
  ② 12-19 配额刷新后按第三顺位（passskip 之后）竞争；③ 魔搭/百度解锁（forward-only
  任务对 bf16-compile 敏感度低，T4 瓶颈主要是 H1 bf16 GEMM——stepattrib 探针结果会修正成本估计）。
- 与 depthkv v8 的关系：两者共享 loader/KV-hook 机制但回答不同问题（v8=depth 键偏置训练适配；
  本探针=pass 间冗余的 training-free 压缩下界）。v8 若步时崩塌，本探针成本估计同步重估。

## 已就位/缺口

- 已就位：loader(depthkv_common）、谱结构先验（V-first/秩16/top16 能量 58%）、判决门格式。
- 缺口：hook 注入点实现（attention KV 装配处的 pass-conditional 替换，需在 depthkv_common
  的 attention patch 层加一个 codec callback 槽）、校准集 SVD 的增量实现（避免全量 ΔV 物化）、
  kernel 骨架。**这些是下一个 GPU-free 工作项，本档先把判决规则冻结。**
