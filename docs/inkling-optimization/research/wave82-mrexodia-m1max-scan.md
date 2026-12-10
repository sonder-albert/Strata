# wave82 社区扫描:mrexodia/nanoattention M1 Max fork 工程日志精读(2026-12-10 台北)

> 来源:github.com/mrexodia/nanoattention feat/m1-max-apple7-opt,12-10 被 justrach/nanoattention
> 合并(PR #10)。对象模型 **Qwen4-35B-A3B Q4_g64 + DFlash2**(GDN/delta-net 家族,非 Inkling looped MoE)。
> 硬件:**与我们完全相同的 24-core M1 Max Apple7** —— 这是全社区第一份同硬件深度 kernel 工程日志。
> 全部数字为 Qwen4 口径,横向引用前必须做架构/流量归一,严禁直接对比。

## 1. 关键数字(Qwen4 口径,M1 Max 64GiB)

- raw M=1 decode: 35.2 → **78.2 tok/s**(dispatches/token 763→583),作者自报达到其模型字节流
  DRAM ceiling 的 ~89%(该模型 active 权重 ~1.9-2.1GB/token @ Q4);
- prefill 2K: 173.6 → **684 tok/s**(纯 FP32 GEMM,5.36 TFLOP/s = 硬件 MMA roof 的 82%);
- DFlash2 6-workload geomean **104.7 tok/s**(coding_2k 144.5,verbatim copy 176);
- KV/GDN cartridge 会话切换 TTFT ~75×(bit-exact 状态序列化,统一内存 page cache)。

## 2. 可迁移的硬件级事实(架构无关,直接适用于我们)

1. **Apple7 TG memory occupancy 悬崖**:>16KB→1 TG/core(延迟暴露);10-14KB→2;**≤9.2KB→3 TG/core**,
   "this single threshold unlocked our largest speedups"。我们的 sk23/expert kernel TG budget
   应逐个对照这个三档表——**C1 死刑判的是"降寄存器不抬 ceiling"(占用率已升但带宽不涨),
   与 TG-memory 分档是两个独立轴,TG 轴未被判死**。
2. **register spill 是 Apple7 头号单 kernel 杀手**(1.2-5.4×):16 个 simdgroup_float8x8 累加器必爆;
   动态索引局部数组(float rl[R]、ptrs[NT]、v_reg[R_MAX])阻止寄存器分配落栈。
   **审计项:我们的 verify/MoE kernel 是否有动态索引数组/累加器数组超 8 个 simdgroup tile。**
   (与我们 C1 文档"数组 8 宽"的写法直接相关——mm2r/mm1r 把数组缩到 2/1 宽 occupancy 升了
   但 ceiling 没升,可能正是因为瓶颈当时不在 spill 而在别处;他们的 r8 GEMV 也死于同因。)
3. **1024.0f dequant 偏移陷阱**:m1_dot8 把 (1024.0+nibble)*x 累加后减 1024·sum(x),
   灾难性抵消 FP32 尾数 10bit,跨 40 层复利,1% 的 router near-tie 边界翻转成 0.22-0.52 logit 尖刺。
   **已审计:我们 ink_metal_ops/codecs/dspark/mpp 四个 .metal 无此 pattern(grep 零命中)——免疫。**
4. **half 激活陷阱**:prefill 激活 cast half 即使用 FP32 累加器,10bit 尾数在 GDN 循环层+MoE
   topk 路由边界复利爆炸(pos0_abs 6.63,mean_KL 0.88 vs 纯 FP32 0.016)。
   **对 Inkling 的映射:我们是 48 次循环复用 trunk,任何循环体内的激活降精度会比普通
   transformer 复利更多次——激活精度纪律必须维持 FP32 端到端,这在既有判决里已是默认,
   此处为独立强证据,禁止任何"激活 fp16 省流量"提案。**
5. **Apple7 simdgroup_barrier(mem_threadgroup) 非法**(不同步 cross-simdgroup 标量 lane TG 写,
   非确定性 logit 腐蚀 max_abs 3-6)——**已审计:我们四个 .metal 文件零 simdgroup_barrier 调用,免疫。**
6. dispatch/token 预算:763→583 是他们 decode 2.2× 的主要手段之一——融合路线与我们已 settle
   的 megakernel 死刑不矛盾:他们是选择性融合同依赖链(sh_scalar+route、moe_down+shared、
   GDN conv+delta+norm_gate 3-way),不是全层巨 kernel。

## 3. DFlash2 服役调优(draft 矩阵直接输入)

- verify_max=8 无 dcut 时 coding_2k 159 tok/s 但真实 Pi 编码会话反退化(pi_game 87.8→74.5);
  **dflash_dcut 动态截断开启后 coding_2k 161 且 pi_game 91.4、geomean 94.8** —— 
  "宽度重标定/动态 cutoff"思想与 LoopSeer survival-score 全局槽位分配同构,
  是 draft 阶段 verify 宽度策略的第三份独立证据(前两份:LoopSeer、我们 11-27 本地成本模型)。
- 3-gram context-copy bypass 对 verbatim code copy 176 tok/s。
- per-request speculation give-up guard(低置信时放弃投机省 GPU)。

## 4. cartridge/KV 缓存工程(CB server 阶段直接输入)

统一内存下 f32 cartridge + page cache:4K 会话切换 0.30-0.34s vs 冷 6.8s;共享 system prompt
checkpoint 让新会话 Turn-1 即命中(reused 2484 token)。**与 LoomKV 的 tier 化思想同向但零压缩
(bit-exact f32),Apple 统一内存无 PCIe 税使得 host-persist 成本极低**——CB server 多会话
设计的参照实现,注意 bf16 cartridge 会截断 token-id bitcast 低 16bit(必须用 f32)的坑。

## 5. 死胡同登记(避免重复付费)

WY-chunked MMA GDN prefill(输 scalar-pipelined 8-SIMD);BN=32 fused gate_up(16 累加器爆寄存器);
splitK/pointer-array verify&lm_head;r8 GEMV 行复用(r4 已饱和带宽);byte-by-byte unaligned load
(packed_uchar4 硬件指令替代);FP16 prefill(激活精度,见上)。

## 6. 对 strata 的行动项(优先级排序,infra 线)

1. **(P0,零成本已做)1024 偏移与 simdgroup_barrier 免疫审计——均免疫,无需改动。**
2. **(P1)TG-memory 三档表对照审计**:decode/verify 链 top kernel 逐个核 TG budget 落档,
   >16KB 的全部 latency-exposed——这是 C1 死刑未覆盖的独立轴,纯静态分析零 GPU 成本。
3. **(P1)动态索引数组审计**:verify/MoE kernel 找 float rl[R]/ptrs[NT] 类 pattern(静态分析)。
4. (P2,draft 阶段)dcut 动态截断 + give-up guard 写入 verify 宽度策略设计文档。
5. (P2,CB server 阶段)cartridge f32 会话缓存参照设计(注意 token-id bitcast 坑)。
6. 禁止项重申:激活降 fp16 省流量任何提案直接拒——48-pass 循环复利证据在案。

## 7. 口径警示

Qwen4 是 dense+GDN 混合、35B-A3B、Q4_g64;Inkling 是 looped MoE 27B×48pass、sq10/sk2 codec。
两者的字节流构成、每 token active 参数量、循环结构完全不同。**78.2 tok/s 对我们没有任何
直接可比性**——唯一可比的是硬件 roofline(400GB/s 峰值/340-360 sustained vs 我们实测常数)
与 kernel 微观病因学(spill/TG 档/barrier/精度)。
