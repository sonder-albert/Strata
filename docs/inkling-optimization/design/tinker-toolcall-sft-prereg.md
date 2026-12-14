# 预注册：Tinker tool-call 行为塑形 SFT（run16，2026-12-14，等用户点头预算）

> 依据：research/bfcl-gencap-verdict.md——bfcl undecodable 是"叙述代替调用"行为病，
> 与预算正交，唯一合规修复路径 = tool-call 格式 SFT/RLVR。Tinker 平台 LoRA-only
> 恰好适用（纯行为塑形无架构件需求）。这是 termination 线关闭后 Tinker $10 余额的
> 第一个合格用途。**本文档在任何训练启动前冻结协议；用户点头前不烧一分钱。**

## 1. 假设（可证伪）

H1：bfcl 风格 tool-call SFT（LoRA，~200-400 step 量级）后，bfcl 五件套口径 acc
    从 0.7917 提升到 ≥ 0.85（undecodable 34→≤10 的转化预期），且
H2：其余四件套（gpqa/lcb/ruler4k/math500）质量保留率 ≥ 0.97——行为塑形不以
    推理能力为代价。
**H2 破线即 REJECT**（宁要 0.79 的均匀模型不要 0.85 的偏科模型）；H1 未达但 H2 过
则判决为弱阳性，是否采纳由成本/收益权衡，不自动 adopt。

## 2. 数据纪律（防泄漏是本案第一风险）

- **禁用本 eval 的两类**：BFCL_v4_multiple/simple_python 的全部 600 行及其 pa 变体
  是验收集，禁止入训练。
- 训练集构造（三源混合，总量 ~3000-5000 条）：
  1. **xlam / glaive / Salesforce APIGen 风格开源 tool-call 数据**（HF 公开数据集，
     与 BFCL v4 无交集——需逐数据集核验来源声明，有交集声明的弃用）；
  2. **BFCL v3 或其他版本/类别**（live/parallel 系列，与 v4 multiple/simple_python
     不同子集——同样需核验重叠，有重叠行按 id 剔除）；
  3. **自合成负例对**：用现有 600 行的 function schema（schema 不是答案，可复用）
     但**重新编写用户问题**（不同实体/数字/表述），答案按 schema 规则生成——
     这部分是"格式对齐"主力，直接针对"叙述代替调用"病。
- 每条训练样本的 completion 必须是**直接 emit function-call JSON**（可选短思考前缀，
  长度分布匹配 correct 行的 68-token 中位形态，不学 77.5-token 叙述形态）。
- 数据脚本落盘即冻结，训练前自审 overlap（id 级 + ngram 级 vs 验收集）。

## 3. 训练配置（Tinker 标准通道）

- 模型：thinkingmachines/Inkling-2-Mini（peft/LoRA 通道，rank 32-64 起步——
  行为塑形不需要大 rank，成本优先）。
- 预算上限：$10 余额内完成——预估 LoRA rank32 × 3-5k 样本 × 2-3 epoch
  在 $3-6 区间；若报价超支，先砍 epoch 不砍数据多样性。
- 超参冻结：lr 1e-4~2e-4、bs 32-64 token 等效、 cosine decay。
  不作超参扫描（预算不允许，单配置单发）。
- SparrowND 在 Tinker 不可用（服务端优化器不可控），AdamW 默认——
  这是平台约束如实记录，不构成对照混淆因为本案无跨优化器对照需求。

## 4. 验收协议（与主流五件套完全同口径）

merge+pack sq10 后走 eval 编排器标准五件套，对照基线 = 现役 sq10 指纹。
bfcl 判决看 undecodable 计数变化（主指标）+ acc（次指标）；
其余四件看保留率。**验收不过线不发布、不换基座**，artifact 归档。

## 5. 风险与反空转

- 平台风险：Tinker 服务状态未实测过 tool-call 格式数据（chat template 的
  function-call 段是否被 template 正确包裹需 smoke 验证——第一个 10-step
  smoke run 就是干这个的，不过不进验收）。
- 反空转：训练后必须先验证 adapter 改变了 tool-call 行为（5 条 held-out
  格式探针叙述率下降）再进五件套——若探针无变化说明训练没学到目标行为，
  不烧五件套的 GPU。
- 泄漏空转：若训练数据意外含验收集变体，bfcl 数字作废重审。

## 6. 状态

等用户点头预算即启动。数据构造脚本是 GPU-free 工作可先行（本文件批准后排队）。
