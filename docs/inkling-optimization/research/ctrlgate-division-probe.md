# ctrlgate bias 结构探针(2026-12-03,GLM-5.4 division-of-labor 假设的零成本检验)

wave52 判决:GLM-5.4 的工业解是 per-token per-pass scalar gate + trained division of
labor(pass-1 conservative/pass-2 aggressive)。建议 READOUT 探针:读 checkpoint 的
per-pass gate 激活或 ctrlgate bias 向量测 pass-1-conservative → pass-final-aggressive 排序。
本探针用 ctrlgate v1-final + v2-step1550 两份已训 bias 做第一轮(零 GPU 成本)。

## 测量事实(ctrlgate_v1 step1550 与 v2 几乎逐位一致——v2 在其基础上几乎没动,说明收敛/冻结)

bias 形状 [4 kinds, 12 layers, 2 pass-slots, 2 gates(forget,message), 2304 hidden]。
注意 ctrlgate 语义:pass-slot 索引的是**消息**——pass0 无消息,k=0 是 pass-1 消息,
k=1 是 pass-2 消息(2-message-pass 系统,第三 pass 的消息与第一 pass 同槽)。

1. **幅度梯度沿深度单调爬升**:pass1 消息修正 absmean 0.041(L1)→0.100(L12),4×;
   pass2 消息 0.062→0.172。**越深层的 loop block 需要的门控修正越大**——cross-pass
   干扰在深处累积,与 fold 保鲜度随深度衰减的 LoopBridge 归因同方向。
2. **pass2 消息修正约为 pass1 的 2.1×**(absmean 0.123 vs 0.058):工业 division-of-labor
   假设在 Inkling 上得到同向证据——后段 pass 的门控需要更大纠偏,或者说训练压力
   把更多修正预算分配给了"精修"pass。
3. **符号系统性偏负**(forget posfrac 0.24-0.28,message posfrac 0.24-0.25):
   排除零均值噪声——修正主要向下推 logits。tanh 域中负 bias 关闭门:
   forget 关小=保留更多旧消息,message 关小=写入更少新消息。两者同向 =
   **纠偏方向是"更保守的消息流"**——与 GLM-5.4 pass-1 conservative 模式兼容,
   但注意这里作用在消息总线而非 residual write 本身。
4. **kind 维度极度稀疏**:4 个 kind 中 2 个 absmean=0(从未被使用/训练),2 个活跃
   (0.175/0.182)。值得审计:kind 是 gate 变体索引还是 per-gate-counter 伪影——
   若半数 kind 恒零,要么包装器只包住了一半门,要么 mod-N 相位错位。
   **行动:ctrlgate v3 训练前必须核对 kind 语义**,否则一半的修正在空转。

## 判决

division-of-labor 方向证据成立(幅度梯度+pass 不对称),但形状与 GLM-5.4 不同:
GLM 是 pass-1 保守写/pass-2 激进写,Inkling ctrlgate 学到的是**全 pass 保守化
消息总线+深层大修正**。这对 ctrlgate v3 的含义:不要平铺修正,把容量集中在
深层(L8-12)和 pass-2 消息上;v3 应该改用 per-layer 幅度先验或干脆只训 L8+。

## 补记(同日深读):kind 稀疏根因破案——不是包装器错位,是 KV-remap 协议梯度死路

细查符号结构后必须先纠正前文一条:pass 级符号在完整 hidden 维上其实接近平衡
(q forget posfrac 0.51/0.54),"系统性偏负"是按通道平均后的弱倾向,不是强判决。
真正的硬事实是 **k/v 两种 kind 逐位全零**(absmax=0.0000,连训练噪声都没有),
q/mlp 全通道训练(nonzero_frac>0.999)。

机制链(train_ctrlgate_cloud.py 逐行核实):
1. `--kv-prob` 默认 1.0 且 kaggle kernel 未设 GATE_ONLY → **每一步都是 kv 模式**;
2. kv 模式下 KVRouter 把全部三个 pass 的 cache 层读取 remap 到 rollout-A 捕获的
   last-pass K/V(detached 常量);
3. attention = softmax(QK^T)V 中 K/V 被常量替换 → **产生 K/V 的上游路径梯度全断**;
4. k_message_gate/v_message_gate 的输出只影响 K/V 投影输入 → bias 梯度恒零;
5. q/mlp 不受影响(Q 决定注意力分布是活路径,MLP 不碰 cache)→ 正常训练。

**含义分两面**:
- 对 v1/v2 部署:零 bias 的 k/v 门 = 基座行为,适配器没有引入错误,只是容量浪费一半;
- 对训练语义:kv-remap 步骤教的是"在陈旧 KV 世界里如何补偿 q/mlp"——这本就是
  pass-skip/LoopBridge 的语义!**ctrlgate 迄今实际上是在为 KV 共享世界训练的**,
  与正常 3-pass 推理(fresh KV per pass)存在分布错位。v1 gsm8k +4pp 是在正常推理
  下测的,说明 q/mlp 补偿部分可迁移,但 k/v 通路的修正能力从未被探索。

**ctrlgate v3 负载修正(已写入 payload 变更单)**:
- `--kv-prob 0.5`:半数步 KV-remap(q/mlp 补偿训练),半数步 fresh-KV(全四门训练)
  ——一次训练同时覆盖两种部署语义,k/v 门首次获得梯度;
- 容量分配无需手工干预(per-layer bias 自然分配),但评估时必须分 kw/world 两臂测:
  kv-shared(LoopBridge 式)vs fresh-KV(正常推理) acceptance 各多少。
