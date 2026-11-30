# Vocab Shortlist — 实施设计(wave33b 后续,P1 单项最大 DRAM 杠杆)

日期: 2026-12-01 | 状态: 设计冻结,待 QKVR/BF16X 端到端验证后实施
前置证据: SKILL.md wave33b(572k 真实流量覆盖测量)+ EXL3 32K=99.31% 独立互证

## 收益核算(重申)

unembed [199998×2304] fp32 = 1.84GB 权重,decode 每步全量读取 ⇒ ~358MB/token(SQ10 下 dense trunk 之后第二大字节流)。裁剪到 24K 行 = 12% vocab ⇒ 每步省 ~310MB DRAM 流量,超过 SF4 trunk 整体(~260MB)。75-80% DRAM bound 下理论 decode 提速 15-25%。

## 语义契约(必须在实施前冻结)

1. **有损行为变更**:表外 token 永远无法被生成。与 QKVR/BF16X 的无损类不同档——必须过 KLD drift gate + 多语言定向 bench。
2. **输入侧不动**:embed 矩阵、tokenize、KV 历史全部不变。裁剪只发生在"hidden→logits"这一步。
3. **控制面全保留**:60 个 added/control tokens(199998-200057)无论流量频率全部强制进表——终止符/模板结构是正确性命脉,0.3% 的流量权重不能碰它们。
4. **logits 语义**:裁剪后 softmax/argmax 在裁剪空间内进行,等价于"表外 token 概率强制为 0 + 表内重新归一"。这不是近似——是精确的改变后的分布。KLD gate 测的就是这个分布漂移。
5. **spec decode 兼容**:verify 的接受判定是 argmax 比较,draft 词表必须裁剪到同一集合,否则 draft 可能提出表外 token 导致永远拒绝(静默接受率崩塌——必须显式对齐,不能靠运气)。
6. **SCORE 协议兼容**:teacher-forced KLD 评估需要完整 vocab logits——SCORE 路径强制走全量 unembed(shortlist 只优化 decode 热路径)。这同时意味着 KLD gate 的测量不受 shortlist 污染。

## 表构造

```
shortlist = top-K by traffic-freq(572k tokens, sharegpt+wildchat)
          ∪ 全部 60 个 control tokens(199998-200057)
          ∪ BPE 字节级 fallback tokens(0-255,保证任何 byte 可生成——防分布外输入死锁)
```
- K 候选: 24576(99.68%)或 32768(对齐 EXL3,余量更宽)。推荐 24576+保留位,因为 24K→32K 的边际覆盖只有 ~0.3% 而流量成本 +33%。
- 表以文件形式分发: `vocab_shortlist.bin`(uint32 数组 + magic + count),`.strata` 外部 sidecar——**不进权重文件**,同一权重可在 shortlist/全量两模式间切换。
- env gate: `INK_VOCAB_SHORTLIST=<file>`,默认 off(铁律: 默认路径 bit-identical)。

## 实施路径(按依赖序)

### A. repack 工具(terminal/tools/vocab_shortlist_pack.py)
输入: unembed 矩阵(fp32 或 SQ10 编码格式)+ shortlist 文件
输出: 裁剪后的 unembed(行重排,按 shortlist 顺序连续存储——连续读而非 gather,这是 358MB→44MB 的关键)
注意: SQ10 编码的 unembed 是按行独立的(row-wise scales),行重排不影响编码合法性。
风险点: unembed 在 sq10.strata 里的编码格式需先核对——若是 row-major per-row-scale,重排 trivial;若有跨行结构,需要在 repack 时重编码。

### B. decode 热路径(engine)
- logits 计算: hidden [2304] × shortlist-unembed [24K,2304]ᵀ → [24K] logits
- argmax/top-k 在 24K 空间;**输出 token id = shortlist[idx]**(一次查表,无分支)
- penalties(repetition/freq/presence): hist 里的 token id 是原始 id,需要反映射 reverse-map[vocab]→shortlist-idx(不存在 = 表外 = skip)。reverse map 是一个 200K 项的 int32 数组(800KB,一次性构建)。
- 采样温度/top-p 全部在裁剪空间——数学上等价于改变后的目标分布,无需额外处理。

### C. draft/verify 对齐
- DSpark/DFlash2 draft 的 unembed 同样裁剪(draft 提出表外 token = 永久浪费 verify 行)
- copy-proposal 路径: copy 的是历史 token,历史 token 可能表外——verify 时 argmax 不可能等于表外 token,接受率会掉。缓解: copy proposals 在提出前检查 shortlist 成员资格,表外 token 序列不提案(一次查表)。

### D. 验证门(预注册)
1. **KLD gate**: SCORE 协议,48 行 6 域固定集,shortlist-on vs shortlist-off 的 per-position top-K logits 分布对比。注意 SCORE 走全量路径(D 项),所以 gate 测的是"完整分布 vs 裁剪后 renormalized 分布"的差异——用同一 teacher 模型两次前向。
2. **多语言定向 bench**: 中文/日文/emoji/生僻 unicode 域,termination-rate + 人工抽查。预期: 覆盖外的 token 出现在输入没关系(输入侧不动),只有生成侧受限。
3. **greedy byte-identical 不适用**(这是故意的有损变更);验收标准是 KLD < 阈值 + bench 无回归 + tok/s 提升实测 ≥10%。
4. **铁律豁免登记**: 这是项目第一个故意的有损 decode 变更,需要在 SKILL.md 里显式登记"行为变更",不能混进无损优化队列偷偷上线。

## 风险与诚实边界

- **0.32% 表外流量是真实能力损失**: 生僻代码符号、多语言混排、罕见 emoji。如果用户场景涉及多语言生成,24K 可能不够——这是产品决策不是技术决策,发布时必须标注。
- **分布漂移**: 边缘概念(医学/法律术语的长尾 BPE 碎片)在裁剪空间内会被最近邻 token 吸收,KLD gate 可能低估这种结构性漂移(它测的是 per-position 分布不是语义)。缓解: 定向 bench 包含专业域。
- **EXL3 已在生产验证**: grant-ai 的 32K shortlist 在 TensorFold 引擎上线且 24/24 bit-exact 通过——但这是因为他们把 shortlist 也用于 verify 一致性,不是无损证据。我们的 KLD gate 是独家增量。
- **draft 侧如果不裁剪**: 接受率会静默崩塌(draft 提案表外 token 永远被拒绝)——这是实施时最容易犯的错误,CI 里必须有"draft 提案 ∈ shortlist"的不变量检查。

## 排期

依赖: QKVR(q47)+ BF16X(q46)端到端验证通过后动手——这三个改动都碰 decode 热路径,串行降低归因难度。预计实施 1-2 天 + KLD/bench 验证 1 天。
