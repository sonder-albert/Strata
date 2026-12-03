# FlashLoop (2609.29812v2) 精读判决 — R=2 decode-bound 下结构性不适用

日期:2026-12-04。PDF 全文精读(15 页),本地镜像 /tmp/flashloop-2609.29812.pdf。
来源:LoopD 论文引用,同作者(Yang & Liu)。判决:**预注册级否定,不占用实验位**。

## 机制(三件事,全部免训练)

1. Token-sparse updates:跨 loop 的 hidden 变化集中在稀疏 nested 子集,收敛 token 直接复用上一 loop 的 KV。
2. Sparse attention:用 loop r−1 的注意力概率选 top-K 列,只重算这些列的贡献 + 全局质量再归一化(Eq.3)。
3. KV-residual quantization:相邻 loop 的 K/V 残差随深度缩小,比全量 KV 更适合低比特量化。

## 对 Inkling 不适用的三条结构性理由(每条独立成立)

**1. 冗余随 loop 数单调增长,而 Inkling 生产 R=2 只有 1→2 一个 transition——最弱的冗余档。**
论文全部关键图(Fig.2/3)显示 lazy-update 模式在 loop 3→4 才强(10% 列重建 90% 输出是在
loop 3/4 测的);1→2 transition 的 K/V 残差 RMS 仍有 30-50%。收益模型 ~1.64× 是在
R=4 Ouro 上,R=2 下可省的工作量上限本来就只有一半。这是为深循环(4-32 loop)设计的
方法,Inkling 的固定 2-pass core 在它的收益曲线起点之外。

**2. "lossless accuracy" ≠ bitwise-exact,而我们的验收铁律是 greedy byte-identical。**
三项技术全部是近似(稀疏化+再归一化+低比特),论文的 "lossless" 是 benchmark 分数级别。
在 spec-verify 路径里 trunk 数值必须是精确的,否则 verify 本身失去意义——
compressed-domain attention 的既有判决(fp8 KV 之所以能活是因为它在构造上
bit-exact 于自身定义)在这里直接适用:FlashLoop 的任何一件都不能进 verify 路径。
它只能进非 spec 的纯 decode 路径——而那条路径本来就是我们的次要战场
(spec merged-verify 是主力)。

**3. KV 压缩对 decode-bound M1 Max 不在瓶颈上。**
sq10 pack 字节清单(wave 29)已终审:per-token 流量 ~1.5-1.7GB 里 experts ~1.07GB +
unembed 358MB + attn trunk ~110MB,KV/ShortConv 只是余数。SWA-1024 ring 下 KV 总量
随上下文有界,KV-residual 量化即便完美也不动 tok/s。它解决的是 Ouro 的 48GiB KV 问题,
不是我们的 DRAM weight-stream 问题。

## 可回收的唯一碎片

- **"列重要性跨 loop 稳定"这个测量结论本身**(Fig.3b):如果 Inkling 的 attn_res/ctrlgate
  适配训练后浅出口变得 informative,top-K 列稀疏化可以作为浅出口的**成本**削减手段
  ——但那是在 adapter 存在之后的工程优化,不是现在的杠杆。记录备查,不开实验。

## 对路线的正面确认

FlashLoop 的存在本身强化了一个 wave 级判断:loop 模型推理优化社区的全部免训练火力
都集中在**深循环(R≥4)模型的跨 loop 冗余**上,而 Inkling R=2 的收益空间在结构上就
不在这条轴上。我们的轴始终是:(a) tokens-per-weight-read(merged-verify/spec/CB);
(b) bytes-per-token(expert dedup/unembed 位宽);(c) 架构适配后才有意义的 pass 经济学。
