# nvfp4 trunk 量化 phase-1 判别实验结果(2026-12-08,leg 97 完成)

> 对应预注册:nvfp4-trunk-quant-preregistration.md §3。采集=quant_calib_probe.py
> leg 97:run10-step16 SQ10 权重、8 条混合 prompt × gen48 greedy、INK_HTAP sweep
> tap visits {6,11,17,18,23,29,30,35,41}(L6/L11/L17 × pass0/1/2,每 visit 385 行)。
> 原始数据 /tmp/quant_calib.bin(40.7MB,会话临时,已随分析结论归档本文件)。

## 判决:两项门全过 —— 项目降级为工程任务,可直接进 GPTQ 实现阶段

**判据 A(单/多 pass 校准):mean cross-pass cos(per-channel RMS)= 0.9622 > 0.9
→ 单 pass 校准足够**(预注册门:>0.9 单 pass 可,<0.7 必须联合)。

| 层 | cos p0-p1 | cos p0-p2 | cos p1-p2 |
|---|---|---|---|
| L11 | 0.9756 | 0.9650 | 0.9961 |
| L17 | 0.9924 | 0.9186 | 0.9254 |

**判据 B(动态范围中止门):pass2 absmax/p999 = 2.84(L11)/2.56(L17)≪ 50
→ nvfp4 groupwise 可行**,不触发"结构性不可行"中止。

## 必须随判决记录的三个 caveat

1. **L17 每通道 RMS 幅度漂移显著**:p2/p0 median=1.74、p95=2.25、max=4.95
   (L11 温和:median 1.03)。per-channel scale 分组(GPTQ 标准做法)天然吸收
   大部分幅度漂移,但 max≈5× 的通道在 pass2 上的有效相对误差更大 —— 建议
   GPTQ 校准集混入 pass2 激活(廉价方案:采集三 pass 合并的 hessian,不增加
   任何实现复杂度),即使判据 A 名义上允许单 pass。**这是保险不是必需**。
2. pass-exit 的 RMS cos(p0-p2=0.617、p1-p2=0.690)远低于层内 visit 入口
   cos —— pass 输出表征跨 pass 确实大幅改写(passskip HARD-STOP 的同一证据),
   但这对量化无直接影响:量化对象是层内权重面对的输入分布,不是最终输出。
3. 校准样本只有 8 prompt × 48 token(n=385/visit),量级偏教学演示。
   phase-2 正式 GPTQ 的 hessian 采集应扩到预注册的 200 条校准 prompt
   (覆盖 gsm8k/math/code/essay),采集管线不变,仅扩 prompt 集。

## 调查过程中排除的伪异常(勿再追)

v6/v18/v30 三个 pass-entry tap 的 385/385 行**逐位相同**,初判疑似 sweep 槽位
映射错。实锤后确认是**引擎构造性必然**:pass 边界处 b_cur 被 bank 机制重置为
prelude 输出(ink_metal_runner.h pass 循环,bank_out 保存 pass 终值、cur 恢复
prelude),因此每层 pass 第一个 core 层(L6)的 visit-start tap 在三个 pass 捕获
同一字节流。这意味着:
- L6 的跨 pass 对不携带任何校准信息,已从判决余弦中剔除(修正前 0.908 的
  均值被虚高/虚低双向污染,且 analyze 初版的 sorted-uniq tag 映射对 slot≥8
  全部错位 —— 本 commit 已修 analyze,改用 sweepmeta 直接映射)。
- 未来任何用 INK_HTAP 做跨 pass 分析的工作都必须记住:**visit-start tap
  测的是层输入,pass 入口的层输入≠上一 pass 输出**(后者在 tag 4/5/6)。

## 下一步(phase-2,GPU 空闲即可启动,不依赖云车道)

1. 扩校准集到 200 prompts,采集三 pass 合并 hessian(对角或 block 对角)。
2. GPTQ-style per-column 量化 L6-17 trunk attn+ctrl 矩阵,group 128,SF4 编码。
3. A/B:gsm8k strict/math500/loopstress/bfcl + think_tok 漂移门 + decode tok/s
   ≥+20% 速度地板(预注册 §4 口径)。
