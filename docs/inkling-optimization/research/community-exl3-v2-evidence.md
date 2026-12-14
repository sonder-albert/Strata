# 社区证据：grant-ai EXL3 V2 量化配方验证 int4-trunk 死刑的路线含义（2026-12-14）

来源：github.com/grantoverton/Inkling-2-Mini-EXL3（README + docs/METHOD.md，V2 已发布 HF）。

## 关键事实

1. **2.67 bpw 只打在 experts 上**（9216 个 routed expert 矩阵，EXL3 mcg trellis +
   loop-visit-aware Hessian，K=2/K=3 混合按敏感度分配）。
2. **全部 145 个 dense attention 投影保持 exact 128×128 Block-FP8 (E4M3)**——
   即 attention trunk 不降 4bit，连 Q8 都不降，直接 FP8 保真。README 原话：
   "zero lossy dense Q8 fallback, zero BF16 dense expansion"。
3. 质量数字是 float64 teacher-forced KLD（Std6 0.0520、top-1 93.42%/top-5 99.52%），
   **不是 bench accuracy**——口径不同不能直接对比我们的五件套。
4. **KL healing（混合长度蒸馏修复）是 pipeline 的必要环节**：V1→V2 KLD -11.9%，
   即纯 PTQ 形态下损伤真实存在，靠训练修复压回去的。修复需要 GPU 训练容量。
5. 速度数字全是 M5 Ultra（64-core GPU）+ TensorFold Metal4 NAX + DFlash2 投机路径：
   code thinking-on 251.7 tok/s @n=1——**口径与 M1 Max batch-1 nodraft 完全不可比**。
6. DFlash2 r4 drafter 接受率 3.79-4.93 tok/rnd（NVFP4 QAT 后）——比官方原版更强，
   证明 drafter 可以与低位 trunk 共存， draft 对齐在低位量化基座上依然成立。

## 对我们路线的判决含义

- **int4-trunk 死刑与社区最强实践一致，不翻案**：连 EXL3 派都不碰 dense attention 的
  bit 宽度（FP8 是他们的底线）。我们 vanilla/GPTQ 双死在 attention 投影上是规律性事件，
  不是实现失误。**trunk attention 量化线不再重启**，除非 KL-healing 级训练容量到位
  且 per-layer selective 证据支持。
- **字节杠杆确认在 experts 而非 attention**：byte-economics 主模型结论被社区独立验证。
  我们 sq10 的 expert 压缩已是正确方向；进一步挤压空间存在（EXL3 2.67bpw + mcg trellis），
  但 trellis decode kernel 是另一项工程，且 EXL3 质量证据是 KLD 非 bench——**DEBT：
  EXL3 专家路径立项前必须先复现其 KLD 数字到我们五件套口径**。
- **KL healing 依赖训练容量**：与 bf16 GPU 缺口合流——一旦 Kaggle 12-19 配额或 A800 解锁，
  healing 类修复实验可以纳入 depthkv/engram 同队列评估。
- nvfp4 dense SF4 PR 定位不受影响（FP8/SF4 dense 与社区实践同档）。
