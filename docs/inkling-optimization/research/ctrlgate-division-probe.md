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
