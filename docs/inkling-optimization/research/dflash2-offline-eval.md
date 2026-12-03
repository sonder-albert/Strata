# DFlash2 官方权重 × SQ-10 tapdump:离线接受率测量(E-P 实验)

日期:2026-12-04 · 测量脚本:`tools/dflash2_offline_ep_eval.py` · 全程 CPU-only(torch fp32,4 线程),未触碰任何 GPU/引擎进程。

## 结论(TL;DR)

**官方 incoai DFlash2 草稿在真实 SQ-10 capture 上接受率 ≈ 0(prefix_run 0.011/7),但故障不在我们的实现层、也不在草稿退化——草稿输出是健康、有上下文响应的自然文本分布。故障定位在特征摄入层:SQ-10 特征与草稿训练分布(bf16 target 特征)语义错位,与 wave34 以来的 quantization-shift/visit-off-by-one 假说一致。下一步决定性实验是 bf16 HF 精度特征对照(`tools/dflash2_hf_capture_eval.py` 已备好,需云端内存)。**

## 核心数字

92 个 anchor(单序列 107 行,anchor ∈ [8, 99],context = 该 anchor 前全部 committed 行):

| 指标 | 值 | 参照 |
|---|---|---|
| acc_per_pos[0..6] | **[0.011, 0, 0, 0, 0, 0, 0]** | 生产可用草稿应 ≈ [0.6, 0.5, 0.45, ...] 量级(DFlash2 官方 acceptance length 4.8-5.0) |
| prefix_run 均值 | **0.011 / 7** | 91/92 个 anchor 在第 0 位即失败 |
| proposal-row0 logits 熵 | 7.33(p10 5.16 / p90 9.25) | 均匀分布熵 ln(201024) = 12.21 → **无 uniform 退化** |
| row0 top1 prob 均值 | 0.094 | 健康草稿该有的尖锐度量级 |
| uncropped top16 中 padding vocab(≥200058)占比 | 2.7% | 低;valid-vocab 裁剪(200058)不是症结 |
| fc 输出 rms | 74.6 | hidden_norm 后 rms 0.449(归一化生效) |
| 第一层 attention 输出 cos vs 随机向量 | 0.0013(≈正交,符合预期) | rms 20.1,无爆炸/坍缩 |
| hfin rms | 2.48(嵌入行 rms 1.0) | 幅度合理 |

消融探针(20-30 anchors 子样本,区分性实验):

| 探针 | 结果 | 含义 |
|---|---|---|
| cos(hfin 真实context, hfin 零context) | **0.050**(reldiff 1.53) | 上下文对输出影响巨大 → attention/context 通路在电气上是**通的**,不是死路 |
| 真实 context acc_pos1 | 0.031(n=32 子样本;全量 0.011) | ≈0 |
| 零 context acc_pos1 | 0.031 | 上下文带来的不是"正确性"而是"另一种错误" |
| shuffle context acc_pos1 | 0.000 | 位置/语义打乱后更差 → context 确实携带并被读取了位置敏感信息 |
| **tap 排列扫描(全部 24 种)** | 最佳 (0,2,1,3)=0.150,正确顺序 (0,1,2,3)=0.100,最差 0.000;n=20 噪声 ±0.07 | **没有任何 tap 排列能救回命中率** → 排除"4 路 tap 接错顺序"这类接线 bug |
| cos(hfin_row0, embed[gold]) vs cos(·, embed[rand]) | 0.0028 vs 0.0079 | hfin 方向上对 gold 无残余信号 |

## 方法

1. **参考语义来源**:z-lab/dflash 官方 torch 参考(`/tmp/dflash-ref-work/dflash/dflash/model.py`,clone 于 2026-12-04)逐行核对:
   - rope = 标准 Qwen3/HF 半旋转约定(`rotate_half` = `[-x2, x1]`,freq 对 `(0,1),(2,3),...`,theta 10000)——mlx_helper 的"rope bug 线索"核对结果:**helper 的 rope 与官方一致,非 bug**;
   - softcap:`selector_softcap_mode: after_correction` → unary logits **不**先 cap,topk 在 raw logits 的 valid-vocab 裁剪域上做,selector 打分时 `scores = unary + edge` 之后做 `30·tanh(scores/30)`(incoai sglang 补丁语义,与 config 一致);
   - valid vocab:hf-orig text_config `unpadded_vocab_size = 200058`(存储 201024 为 padding);mask_token 200056 < 200058 在有效域内;
   - context 构建:`hidden_norm(fc(cat(tap5,tap23,tap41,tap48)))` → 每层 k/v proj → per-head RMSNorm → rope(绝对位置);context 只含 **anchor 位置之前** 的 committed 行(anchor 本身从未被 target 处理过,其特征不存在);
   - block 输入 `[embed(anchor), embed(mask)×7]`,位置 `s..s+7`,窗口内**双向**注意力(`is_causal=false`,`|qpos-kpos| < 2048`);
   - selector:`hp = hfin @ hidden_projection`,`edge = ⟨B[cand], A[pred]⊙hp⟩` 逐位置链式贪心。
2. **数据**:`/tmp/tapdump.bin` 107 行单序列(serve 模式,pos 0..106 连续,int32 pos+tok+4×2304 fp32)。tokens 为 target 真实贪婪 continuation,gold 直接取自窗口后续行。
3. **实现**:`tools/dflash2_offline_ep_eval.py`,torch CPU fp32,权重一次性转 fp32(draft 944MB→1.9GB fp32 + embed/head 保持 bf16 926MB,logits 按 16k-vocab 分块 fp32 matmul),常驻内存 <3.5GB。优化:context K/V 是全部 anchor 的共享前缀,整个序列只算一次,按 anchor 切片。92 anchors 评测 25s。

## 故障层级判定

排除链(每层都有正证据):

1. ~~实现错误(rope/conv/mask/selector)~~ ——逐行对齐官方参考;且 pipeline 各中间量幅度健康(fc/hidden_norm/attn/hfin rms 全部合理,无 NaN/爆炸)。
2. ~~uniform 退化/padding 污染~~ ——熵 7.3 << 12.2,padding 候选仅 2.7%,top1 是 `25/220/150201` 这类自然高频 token,草稿在"认真预测自然文本"。
3. ~~tap 排列接线错误~~ ——24 种排列扫描无一能救。
4. ~~context 通路断路~~ ——context 有无/打乱显著改变 hfin(cos 0.05)且 shuffle 更差。
5. **剩下:特征语义错位**。草稿训练时吃的是 bf16 target 在 visit 5/23/41(输入侧)+ final-norm 的特征;SQ-10 serve capture 是 (a) SQ-10 量化后激活、(b) 我们侧"进入 visit"的 tap 语义——两者任一(或叠加)都足以让 fc 输入落在训练分布之外。草稿没有崩溃,而是在 OOD 特征上输出"像语言但不对齐 target 贪婪链"的 token——这正是观察到的全部现象。

**判定:故障在特征摄入层(feature ingestion / quantization-distribution shift),而非草稿本体、selector 或我们的移植。**

## 局限性

- 单序列 107 行、92 anchors:统计上足以判定"≈0 vs 生产级"这个量级问题,不足以分辨 1% 与 5% 的细微差别。
- 本实验无法区分 SQ-10 量化 shift 与 visit off-by-one 两个子假说——tapdump 只有这一种特征,无法在同数据上做对照。**决定性实验是 bf16 HF 精度对照**:`tools/dflash2_hf_capture_eval.py`(需 ~53GB bf16 内存,建议云端;A800 lane 可行)。若 bf16 特征接受率恢复正常 → 量化 shift 确诊,按 SKILL.md 既定路线用 SQ-10 capture 重训/蒸馏;若 bf16 也 ≈0 → 重开 wave34b 的 capture 语义审计(visit 输入 vs 输出)。
- serve capture 的 fp32 tap 是 SQ-10 引擎内部激活直出,未验证其与 HF transformers 同位置激活的数值距离——这本身就是待对照实验的内容。
- 生产 context 长 2048,本序列 context ≤106;但 context 短只会降低上限,不可能把健康草稿压到 0,结论方向不受影响。

## 复现

```bash
/opt/anaconda3/envs/pytorch_venv/bin/python \
  ~/dageno-modelbench/strata-fork/tools/dflash2_offline_ep_eval.py \
  --out /tmp/dflash2_ep_result.json    # 25s, CPU, 92 anchors
```

## 增补:leader 复核的 gold-rank / selector 诊断(2026-12-04 01:05,/tmp/ep_goldrank.py)

在 E-P 管线内补测的判别量(n=40 anchors 子样本):

| 指标 | row0 | row1 | row2 |
|---|---|---|---|
| gold 落入 unary top16 的比例 | **0.20** | 0.0 | 0.0 |
| gold 落入 top256 的比例 | 0.425 | 0.0 | 0.0 |
| gold log10(rank) 中位数 | 2.57 | 5.19 | 4.86 |
| gold softmax prob 均值 | 6.9e-3 | 1.0e-7 | 4.3e-6 |

selector 解剖(first anchor):unary top16 内部 std 仅 1.12,而 edge 修正 std 2.10、
均值 −5.86——**edge 的幅度远大于 unary 的候选间差异,选择实际由 edge 主导**。
在 gold 恰在 top16 的 14 个案例中,gold 的 edge 平均排名 4.64/16、落后最优 edge −2.34:
edge 信号有弱偏向但不足以在 after_correction 打分下翻盘。

**解读(修正主报告的侧重):**
- row0 gold 20% 落进 top16 但接受率只有 1.1% —— unary( token 预测头通路)不是唯一的断点;
  即使候选集正确,selector 阶段仍会选错。**断点是全链路的:特征摄入 OOD 同时污染
  unary 分布(row0 弱错位、row1-2 灾难性错位)和 hp/edge 几何。**
- row1-2 的 log10rank≈5(20 万词表几乎均匀位置)显示 mask 行的 hidden 完全不在
  训练分布——与 OOD 摄入判决一致,且排除了"只是边缘校准问题"的可能。
- 操作性含义:(a) 任何"调 edge/unary 权重配比"的工程修补都不可能救活这条链,
  不要尝试;(b) bf16 对照实验必须同时报告 unary-top16 命中率和 edge-rank-of-gold,
  而不只是 prefix_run——前者恢复而后者不恢复意味着 selector 需要单独重训。
