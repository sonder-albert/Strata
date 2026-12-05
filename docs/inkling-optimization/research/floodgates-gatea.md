# Floodgates 门 A 实测判决(2026-12-01)

测量:pass-1-exit hidden → 未来 pass-1-exit hidden(t+1/t+2/t+4)的线性 ridge 可预测性,
按序列划分 train/test,v1 tap 数据(23 seqs,2467 rows)。

| horizon | ridge cos | persistence cos |
|---|---|---|
| t+1 | 0.240 | 0.740 |
| t+2 | 0.354 | 0.708 |
| t+4 | 0.319 | 0.683 |

## 判读:这不是"全灭",而是"线性通道全灭"

1. **persistence >> ridge 是诊断签名,不是噪声**:h1(t) 与 h1(t+δ) 的大部分 cosine 来自
   序列位置的粗略进度编码(静态低维成分),学习型线性 map 在这个信号上没有任何增量——
   甚至还不如直接用身份映射。跨 token 的 hidden 动力学在线性通道里不可约。
2. **与 one-loop ctx probe 的死亡判决互证(第四个独立证据)**:pass 间状态几乎正交
   (persistence 0.055 within-token)、跨 token 几乎无记忆(ctx attn 负贡献)。loop 模型的
   hidden state 在每个 pass boundary 被循环核心整体重写,不是连续动力系统。
3. **对 Floodgates 的含义(判决细化)**:linear-probe 门测的是"无训练前提"——draft pass
   的表征基础是否已经在 trunk 里。结论是**不在**:如果不训练,draft pass 读到的状态对
   未来 token 的建模能力和随机差不多。**但这不判死 Floodgates**——论文本来就是训练
   LoRA 的,从不声称零训练可用;它只提高了训练任务的难度先验:LoRA 需要从头构建
   跨 token 动力学模型,而不是激发已有表征。rank-64×全投影(60M 参数)买不买得到这个
   动力学,probe 无法回答。
4. **修订后的判决:维持 ADOPT-candidate,但门 A 已答(答案:无免费午餐),决定权完全
   移给门 B + 成本核算**。门 B(untrained deep-vs-shallow cache agreement)仍在 GPU 队列
   上做;训练成本 15-30h A800 ≈ ctrlgate 的 1-2 倍。在 ctrlgate/engram/D-cut 都未验效的
   当前,排期建议:**门 B 结果出来前不投训练;A800 下一个空档优先给 engram 冷启动**
   (engram 是能力提升,floodgates 是速度提升,速度已有 dspark-ft +41% 的在手收益)。

## 门 B 结果落地(2026-12-02 07:32,本会话 12-03 补录判决含义)

n=670(两 diverse prompt × 192 token):**r1_agree=0.8299 rR_agree=0.9537 delta=+0.1239**
分段:early r1=0.915/rR=0.994,mid 0.840/0.969,late 0.763/0.912——越深 cache 越稳,
pass-1 自写 cache 随位置衰减但 deep cache 全程维持 0.91+。

**预注册判决命中第一档:rR=0.9537 ≥ 0.6——deep-cache drafting 无需训练即有预测力。
Ouro 综合征(未训练 deep cache 反噬)在 Inkling 上不成立**,LoRA 买的是 refinement
不是从零构建,训练成本先验大幅下修。叠加门 A 答案(线性通道无免费午餐但 LoRA 本就
是训练的),Floodgates 升级为 **ADOPT-confirmed(训练配方移植线)**,排期纪律不变:
draft 对齐是最后做的事情,排在 ctrlgate/engram/D-cut 验证和 infra 重构之后;
训练资源空档优先级 engram 冷启动 > floodgates LoRA > 其他。

**对 merged-verify 架构的额外含义**:draft pass 读 deep KV 这件事在未训练时就是
正确的信息源——CB server 的 merged-verify 设计里 mask slot 直接 attend verify pass
顺带写出的 deep KV,零额外前向成本。这是 floodgates 相比独立 drafter 在 M1
DRAM-bound 上最大的结构性红利。
