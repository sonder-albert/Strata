# spec-path 速度扫描判决：batch-1 speculation 在 M1 Max sq10 结构性薄利（2026-12-13）

**实测判决（8 prompts × 256 tokens,batch-1 chained,greedy,同负载五臂）**：

| 臂 | tok/s | accept | 相对 nodraft |
|---|---|---|---|
| nodraft（无投机） | **30.29** | — | 1.00× |
| beam-default（生产默认） | 28.90 | 0.569 | **0.954× 亏** |
| block-nd2 | 28.49 | 0.588 | 0.941× |
| block-nd4 | 25.21 | 0.395 | 0.832× |
| block-nd6 | 22.51 | 0.300 | 0.743× |

**全部投机配置慢于不投机。** 这不是新现象——2026-11-27 SKILL.md 已记录
"69-71% 接受率速度仅 1.1-1.2×,verify 成本近线性于行数"的 anomaly;
本次在统一负载下定量复现并给出了机制级解释。

## 机制：roofline 脊线陷阱（字节亚线性 × 耗时近线性的唯一自洽解释）

两条实测曲线拼出完整因果链：

1. **字节侧亚线性**（本次 EcoSpec marginal 分析）：verify 窗内 distinct
   (phys-layer, expert) 对数随行数亚线性增长——nd6 全窗 ~951 vs 线性 2688
   (0.35×)；窗内 marginal 新 expert 从首行 137 衰减到第 6 行 64。
   token 身份驱动路由（q33）使行间 expert 大量重叠。
2. **耗时侧近线性**（wave91 vf 拟合 a=31.9+12.8·rows,R²=0.89;本次端到端复现）。

唯一自洽的物理图景：sq10 量化 ~5-6 bit/weight,M1 Max 400GB/s ÷ ~10TFLOPS fp16
的机器平衡点 ~25 FLOP/byte;expert GEMM 每行每权重字节用一次,rows=4-8 时
16 FLOP/byte 已抵近脊线——**verify 从纯 memory-bound 滑向混合区**,
字节省了 65% 但时间只省零头。非 mpp 路径的 unique-expert 去重（b_moe_uexp）
已在,字节侧没有更多可省;计算侧的 INK_MOE_MMA 已实测阴性结案（0.84×）——
脊线位置决定了两头都难。

## 后果与路线含义

- **不要再为 batch-1 调 nd/深度**——nd 越深 accept 越低成本越高,全线单调恶化。
  beam-default 已是局部最优但仍净亏 4.6%。
- **spec_adapt 的存在价值被实证**：0.93 gain 阈值的在线 governor 方向正确
  （在亏速内容上关投机）,它救回的正是本次测量的亏损区。
- 真正的大 headroom 不在投机几何,而在：① verify 的 per-row 固定开销
  （attention/sconv/dense 部分随行数的摊薄才是投机的理论收益来源,
  值得分解 ms 构成——若 dense 部分占比大则 beam 优化空间仍在）;
  ② batch 维度（parallel>1 的 merged-verify 才是 amortize 的正主,
  CB server 优先级反向加强）;③ 降 per-row 成本的 kernel 工作须过
  roofline 分析这关——先算 FLOP/byte 再动工。
- 实验资产：tools/specpath_speed_sweep.py（五臂 harness,DONE 双格式解析已修正）
  + /tmp/specpath_speed_report.json 入 eval-results。

## 诚实的边界

- 负载是 8 条多样 prompt × 256 tokens batch-1;长上下文/批量场景结论可能不同
  （merged-verify 的 amortize 在 parallel 下改善,这是 CB server 的论据而非反论）。
- accept 率与内容强相关（历史 json/code 0.69-0.71 vs 本次混合 0.57）;
  高接受内容 beam 可能转正——spec_adapt 的逐请求判决正是为此存在。
