# I4G64A Metal kernel 实现规格（trunk int4 质量门 · 预注册第 ② 步）

2026-12-13 冻结。上游：design/trunk-int4-quality-gate-prereg.md（双门 H1≥99% 质量 / H2≥1.35× 速度，任一失败 REJECT 无折中）。
输入产物：`~/dageno-modelbench/sq10t4.strata`（已转换+POST-VERIFY PASS，132 张量，9726MB vs sq10 10039MB——trunk 侧 Q8 633MB→356MB）。

## 1. 格式契约（与 tools/squant/trunk_int4_convert.py 逐字节对应）

`I4G64A`，per-tensor shape (..., cols)，rows=prod(shape[:-1])，cols % 64 == 0：

```
plane0: zeros  fp16[rows * ng]   (ng = cols/64)   —— 量化时的 fp32 min 经 fp16 round-trip
plane1: scales fp16[rows * ng]   —— fp32 (max-min)/15 经 fp16 round-trip
plane2: payload uint8[rows * cols/2]  packed nibbles，byte j of row r 覆盖列 (2j, 2j+1)，lo nibble=col 2j
dequant: w[r,c] = q * scale[r,c/64] + zero[r,c/64]，q ∈ [0,15]
```

GPU/CPU 等价关键：量化器端 zero/scale 先转 fp16 再回 fp32 参与 q 计算（已在转换器 encode 路径落实——
即"写入什么就读出什么"，kernel 端 half→float 转换无损还原同一数值）。

## 2. 引擎接入面（改动清单）

1. `ink_metal_common.h`: `FMT_I4G64A = 105`，str映射 `"I4G64A"`，case 字符串。
2. manifest 解析/tensor 登记：bytes 公式 `rows*ng*4 + rows*cols/2`（converter 已写死 manifest，引擎按 manifest 读，无需推导）。
3. 三个 kernel 档（对齐 q8 三档的 M 分派）：
   - `ink_linear_i4g64a_mv1`（M=1，decode 主路径——H2 的成败几乎全在这个 kernel）
   - `ink_linear_i4g64a_mv`（M≤8 寄存器 GEMV，verify 窗/投机路径）
   - `ink_linear_i4g64a_mm`（M>8 矩阵路径，prefill——优先级最低，可先复用 q8 慢路径 dequant-to-temp？**否**：
     prefill 流量占比小但非零，初版 M>8 直接报 unimplemented 并 fallback 拒绝加载 rather than 静默慢——
     方案定为初版实现 mv1+mv 两档，M>8 情形在质量门 bench 不触发（batch-1 decode+verify M≤8），
     prefill GEMM 列后续工作项并在 SKILL.md 标注边界。）
4. `push_linear` dispatch 增加 `ti.fmt == FMT_I4G64A` 分支，grid/tg 对齐 q8 对应档。

## 3. mv1 kernel 结构（性能关键，逐字对齐 q8row_mv1 的内存模式）

- 每 threadgroup 256 线程 = 8 simdgroup，每 simdgroup 负责 4 行，lane 内 k 维 stride-32 分片。
- 行内循环单位 = 64 列（一个 group）：lane 处理 `k64 = lane; k64 < ng; k64 += 32`——
  ng=cols/64（典型 wq_du cols=2304 → ng=36，lanes 0..31 一次覆盖 + 4 lane 第二轮，残载均衡可接受）。
- 每 lane 每 group：加载 payload 32B（uint4 x2 = 64 nibbles），half2 加载 (zero,scale) 各 1 次，
  nibble 移位解包 → fp32，fma 进 x 点积。**acc 拆两路**：`dot_sum`(q·x) 与 `x_sum`(Σx per group)：
  `row_out = Σ_g [ scale_g * dotq_g + zero_g * xsum_g ]`——数学恒等、op 序确定性保持
  （同 pack 内逐位一致的纪律不受影响；跨 pack 与 Q8 基线本来就有损不比逐位）。
- 每行字节流：Q8_ROW = cols B；I4G64A = cols/2 + ng*4 B（cols=2304 → 1152+144=1296，0.5625×）——
  与 byte-economics 主模型的 H2 推导一致（trunk attn 流 0.5625×，trunk 整体含未转 F32/embed 稍高）。

## 4. 验证链（全部 GPU 进程纪律内，顺序执行）

1. **合成 bitwise harness**（仿 ink_attnproj_bitwise_check.cpp 模式，无权重加载）：
   fixed-seed 随机 I4G64A blob → kernel 输出 vs CPU 参考实现同 op 序 memcmp。
   这锁死的是 kernel 正确性，不是质量。
2. **smoke**：sq10t4.strata 单权重加载（纪律：独占 GPU 窗口），GENERATE 短句不退化乱码。
3. **五件套 bench 质量门**（预注册 H1/H2）：对照组 = sq10 现役 production pack 的同 bench 指纹
   （已在 eval-results 有基线：bfcl 79.17/gpqa 49.75/lcb 24/ruler4k 87.39）。
   H1 失败预期管理：vanilla minmax 量化器 SNR 仅 ~20.6dB（探针实测），**失败是基线预期**——
   此时启动回退臂：GPTQ 校准量化器复用同一格式与 kernel（zero/scale 语义不变），不重做引擎工程。

## 5. 明确不做

- 不碰 embed/router/gate/unembed（预注册排除项）。
- 不做 nvfp4 语义（独立 PR 线，等用户点头）。
- 不做 M>8 GEMM 初版（见 §2.3 边界声明）。
- 不调 INK_Q8WIDE 类实验开关的既有行为。
