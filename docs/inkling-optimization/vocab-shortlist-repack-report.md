# Vocab Shortlist Repack — 验证报告

日期: 2026-12-01 | 状态: 工具完成,全部验证通过 | 产物: `~/dageno-modelbench/sq10-vsl24k.strata`

## 1. S6_K 布局结论(核心问题:行是否独立可重排)

**结论:行完全独立,重排是纯字节置换,零重量化损失。**

证据链(`tools/squant/codecs.py` + sq10.strata 实测):

1. S6_K 以 256 权重为一个超块(superblock),每超块 198 B 完全自包含:
   6 B 头部(fp16 超块 scale D + 4× uint8 子组 scale u)+ 192 B 打包的 6-bit 码。
   scale 全在超块头部内部——**不存在跨行共享的 scale 数组**(expert body 有前导
   sq_xd fp16 行 scale 数组,但 trunk S6_K 张量没有)。
2. unembed 是 [201024, 2304] row-major。K=2304 = 9×256,所以每行恰好 9 个超块
   = 1782 B 连续字节。实测 `bytes == 201024 × 1782` 整除无余,张量无额外头尾。
3. Hadamard 变换只作用于**激活**(s_xform=2 在 dot 时变换 x),权重编码本身
   不携带跨行结构。

因此行重排 = 1782 B 行的字节级拷贝,无需解码/重编码,bit-exact。

## 2. 工具

`strata-fork/terminal/tools/vocab_shortlist_pack.py`

```
/opt/anaconda3/bin/python strata-fork/terminal/tools/vocab_shortlist_pack.py \
    --in sq10.strata --shortlist traj-data/vocab_shortlist_24k.bin --out sq10-vsl24k.strata
```

行为:
- Section 1 重写:除 unembed 外所有张量(646 trunk + 54 dspark)**字节级原样拷贝**;
  unembed 按 shortlist 顺序逐行写出(行内字节不动)。
- Section 3/4/5(expert 目录、expert 体、self-check)**逐字节原样拷贝**(64 MiB 分块流式)。
- shortlist 嵌入 manifest(见下节)。
- 内置验证可用 `--skip-verify` 跳过;默认全开。

内存:全程 mmap + 行级/64MiB 分块读写,常驻内存 O(块大小),不会把 1.84GB 读进 RAM。

## 3. shortlist 嵌入方式:manifest(不是 tensor)——设计决策记录

设计文档原案是"sidecar 文件,不进权重文件",但本任务明确要求嵌入产物文件。
可选两条路,选了 manifest:

- **新 tensor `vocab_shortlist`(未选)**:trunk loader 按 name/format 遍历
  `trunk_tensors`,未知 format("U32")的张量有触发严格 loader 报错的风险;
  且 section 1 是 GPU trunk arena,语义上只放权重。
- **manifest 字段 `vocab_shortlist`(已选)**:manifest 键是增量式的,不识别该键的
  loader 直接忽略,对未改动的 engine **零加载风险**。u32 数组 JSON+zstd 后 manifest
  未压缩仅 285 KB,代价可忽略。同时写入 `vocab_shortlist_meta`(count、源文件 sha256、
  logits 索引语义说明)。

与设计文档的关系:这是按任务要求的一次性偏离——**变体权重文件与其 shortlist 绑定
交付**;engine 后续仍可实现"默认全量 + 外部 sidecar 覆盖"的双模式,二者不冲突:
manifest 内嵌值作为该文件的权威默认,sidecar 若存在可覆盖。

## 4. 验证结果(全部通过)

输入: `sq10.strata` 10.472 GB(SQ-10)→ 输出: `sq10-vsl24k.strata` **10.158 GB**

| 检查项 | 方法 | 结果 |
|---|---|---|
| 输出文件结构 | `verify_strata_file`:6 section 4K 对齐 + 全文件 SHA-256 + manifest 解析 | 通过 |
| 非 unembed 张量 | 逐张量 SHA-256 源 vs 输出 | **699/699 字节一致** |
| Section 3/4/5 | 源头部 SHA-256 vs 拷贝数据 SHA-256 | 字节一致 |
| unembed 行置换 | **全部 24782 行**原始 S6_K 字节逐行对比(要求抽 100 行,实际做了全量;字节一致严格强于 dequant 数值一致) | **24782/24782 一致** |
| 控制 token | 199998–200057 在 shortlist 内 | **60/60** |
| 体积缩减 | 文件大小差 | **299.5 MB**(unembed 341.6→42.1 MB,−87.7%) |
| 嵌入 shortlist 回读 | manifest `vocab_shortlist` vs 源 bin 文件逐元素 | 一致 |

体积缩减 299.5 MB 略低于设计的 ~310 MB 预估值——设计按 fp32(1.84GB)估算,
而 SQ10 的 unembed 本就是 S6_K 压缩格式(341.6 MB);**每步 DRAM 流量节省应以
299.5 MB/token-step 为准**更正设计文档的换算口径。相对收益不变:仍是 trunk 中
最大的单张量字节流削减(对比 SF4 trunk 整体 ~260MB)。

## 5. 边界与后续(不归本工具)

- **engine 未适配前此文件不可直接加载跑 decode**:logits 索引语义已变为
  `logits[i] ↔ token vocab_shortlist[i]`,需要 engine 侧的 shortlist unembed 路径
  + 输出 id 反映射(设计文档 B/C 节)。config 里 `vocab_size` 保持 201024 不动——
  输入侧(embed、tokenizer、KV)语义不变,输出侧以 unembed shape 为准,这是有意保留。
- **dspark 草稿头未裁剪**:`dspark.markov_head.markov_w1.weight [201024, 256]`
  按输入 token 索引(与 embed 同侧逻辑),按"输入侧不动"原则原样拷贝。draft 侧
  提案裁剪是 engine 任务;在此之前用此权重跑 spec decode 会有表外提案永拒风险
  (设计文档风险节已登记)。
- 行为变更属性:有损(表外 token 不可生成),上线前必须过设计文档 D 节的
  KLD gate + 多语言 bench,并在 SKILL.md 登记铁律豁免。

## 6. 复现

```
cd ~/dageno-modelbench
/opt/anaconda3/bin/python strata-fork/terminal/tools/vocab_shortlist_pack.py \
    --in sq10.strata --shortlist traj-data/vocab_shortlist_24k.bin --out sq10-vsl24k.strata
# 端到端 ~46s(含全量验证),Apple Silicon NVMe
```
