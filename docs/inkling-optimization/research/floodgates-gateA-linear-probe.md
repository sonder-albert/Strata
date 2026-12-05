# Floodgates 门 A — 线性探针结果（gsm8k harvest，2026-12-05）

工具:`tools/floodgates_linear_probe.py`(已入 repo)。数据:`/tmp/tapdump_gsm8k_tagged.bin`(5.3GB,300 条干净 strict+1 链,serve 模式因果激活)。输出:`/tmp/floodgates_gateA_gsm8k.json`。
方法:ridge 线性探针,train/test 按 fragment 80/20 划分(防泄漏),vocab 压缩(只用出现过的 token),unigram 基线 ~7.8%。tap 层语义:layer0=pass1 尾(v5),layer1=pass2 尾(v23),layer2=pass3 尾(v41),layer3=最终 ln_f 后。

## 结果表(top1 准确率,held-out)

| k(未来第 k token) | layer0(pass1) | layer1(pass2) | layer2(pass3 尾) | layer3(最终) | unigram |
|---|---|---|---|---|---|
| 1 | 0.373 | 0.325 | 0.506 | 0.693 | 0.077 |
| 2 | 0.268 | 0.241 | 0.334 | 0.352 | 0.078 |
| 3 | 0.211 | 0.194 | 0.265 | 0.253 | 0.078 |
| 4 | 0.168 | 0.169 | 0.211 | 0.200 | 0.078 |
| 5 | 0.149 | 0.144 | 0.175 | 0.174 | 0.079 |
| 6 | 0.138 | 0.129 | 0.149 | 0.150 | 0.079 |
| 7 | 0.122 | 0.118 | 0.133 | 0.129 | 0.079 |
| 8 | 0.113 | 0.105 | 0.121 | 0.120 | 0.077 |

top5 一致形态(k=4 layer2 top5=0.33;k=8 各层 ~0.20-0.22)。

## 判决:GRAY(弱正面)——信息存在但线性可达性低,训练重塑是必要条件也是开放问题

- **正面**:浅层 pass 状态对未来 token 的编码**显著高于 unigram 基线**(k=2 layer2 top1 33% vs 7.8%);k=1 上 layer1 甚至低于 layer0 的反常(pass1→2 过渡的功能重组迹象)之外,各层衰减平滑、非死亡。
- **负面**:即使是**最终** hidden state,k=8 也只有 12% top1——Inkling fixed-3-pass 的表示里,多远未来信息天然稀薄。Floodgates 论文模型的表示被 all-depth supervision 训练塑造成"浅层即编码未来",Inkling 没有这个塑造。
- **与 fg-probe(门 B,h1=0.115 CLOSED)的关系**:两门一致——zero-shot 行为层面单 loop 不可用(CLOSED),表示层面有可训练信号(GRAY)。线性探针是**下界**:LoRA 微调会重塑表示,探针不能上界化训练后的能力。
- **含义**:Floodgates 路线对 Inkling **不是死刑也不是免费**——它变成一个纯训练问题:fixed-3-pass + 无深度监督的 checkpoint 经 LoRA 重训能否学出 mask-slot 多 token 预测,只有训练能回答。成本 15-30h A800 级(估),排在用户优先级序的 draft 对齐阶段(最后),不因本探针结果提前。
- **训练若立项,建议加一项配方修改**:损失里加 pass-1/2 中间层监督信号(LayerSkip 式 early-depth loss 的轻量版),补偿 Inkling 缺失的 all-depth supervision——这是论文前提条件与 Inkling 现实之间的结构性差距,纯 mask-slot loss 可能不够。

## 局限

- 线性探针是表示可线性解码性的下界度量,非线性读出(2 层 MLP)会更高——但 Floodgates 靠的是 trunk 本身的非线性,所以弱线性信号并不否决路线。
- gsm8k 域(数学推理链);代码/散文域未测。
- layer 语义注释:layer1/2 实测的是 v23/v41(各 pass 同构位置),pass 边界语义依赖 SQ-10 harvest 引擎的 tap 配置,已在头部注明。


## 跨域复测:math500 harvest(200 链,同协议,2026-12-05 13:40)

| k | layer0(pass1) | layer1(pass2) | layer2(pass3 尾) | layer3(最终) | unigram |
|---|---|---|---|---|---|
| 1 | 0.342 | 0.234 | 0.508 | 0.742 | 0.047 |
| 2 | 0.235 | 0.163 | 0.314 | (见 json) | 0.047 |
| 4 | ~0.13 | ~0.11 | ~0.13 | — | 0.047 |
| 8 | 0.071 | 0.064 | 0.078 | 0.076 | 0.047 |

**结论不变,两条独立域证据互证**:① 浅层编码显著超基线(k=2 layer2: gsm8k 33%/math500 31% vs 基线 7.8%/4.7%)② k=8 时全部压到 7-12%,多远未来稀薄是模型内在性质不是域伪影 ③ layer1<layer0 的 pass 过渡反常在两域同时出现(0.325<0.373;0.234<0.342)——pass1→2 的表示重组是真实结构现象,值得 ctrlgate/depthkv 线注意。GRAY 判决维持,训练排期不变。
