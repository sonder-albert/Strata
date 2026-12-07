# run16 预注册:BFCL tool-call 格式行为塑形(Tinker LoRA SFT/RLVR)

> 状态:**提案待用户点头预算**——termination 线(run15)终审关闭后 Tinker 余额的第一个合格用途候选。
> 依据:research/bfcl-gencap-verdict.md(85 腿,2026-12-07)。撰写 2026-12-07 19:50,判决规则先冻结再启动。

## 0. 病灶与不变量

病灶(实测):BFCL 200 行子集中 34 行 undecodable 不是预算截断而是**思考叙述代替 function-call emit**
(ntok 中位 77.5 与 correct 68 相当,0/34 cap-hit,97% 集合与预算无关)。acc 上限若修复 ~0.96。
不变量:run10-step16 基线主流 bench 任何一口径掉幅 > 预注册门即判负迁移,回滚。

## 1. 路线选择:LoRA SFT 优先,RLVR 备选

- SFT 为主路线:行为是"格式不 emit"不是"推理错误",专家轨迹监督直接对症;
  GRPO 组内序整形对"全组都不 emit"的题无梯度(run15 教训的同族判决:组内零方差无信号)。
- RLVR 仅作 SFT 不足时的第二臂,reward=可解析 JSON 且 schema 合法 +1 / 不可解析 0,
  不引入任何长度/格式之外的 shaping 项(run12 indiscriminate-penalty 死亡教训)。

## 2. 数据(已核验存在与许可)

**2026-12-07 21:45 扩展(ruler-qa-anatomy.md)**:同一病灶在 RULER qa_1/qa_2 复现(27.0/14.0,
pred=元叙述写满 32 token 上限从未产出答案)。数据混入追加短答 QA 格式样本(exact-span 风格),
验收门追加 ruler qa_1/qa_2 各 ≥+20pp、niah 族回退 ≤1pp。

- 主:`Salesforce/xlam-function-calling-60k`(CC-BY-4.0,60k,单/多/并行调用,BFCL 同源格式);
  冷启动适配纪律:只用其 train 分布构造 Inkling 聊天模板样本,**不直接搬测试集**。
- 备:`Team-ACE/ToolACE`(Apache-2.0,11k,多样化 API)作分布外泛化扰动 20% 混入。
- 污染控制:BFCL 官方测试输入与 xlam 答案的重合扫描(n-gram ≥8 overlap)逐行记录,
  overlap 行剔除并在报告中计数——防止"训练集背答案"式虚高。

## 3. 配方(单变量冻结)

- 基座:run10-step16 trainer state 续训(termination-repaired lineage,不重掷骰子)。
- 方法:LoRA rank 与超参沿用 run10 通道默认值(不引入优化器变量;Tinker 通道 LoRA-only 已确认)。
- 步数:save_every 4,总 16 步上限,首个过验收门的 checkpoint 即停(防止过拟合格式丧失推理)。
- 混入比:tool-call 样本 : gsm8k/math replay 样本 = 7:3,replay 部分是 anti-forgetting 保险,
  不算第二变量(标准持续训练实践,run 系列先例)。

## 4. 验收门(canonical n150 same-binary A/B,全部 pre-registered)

| 指标 | 门 | 判决 |
|---|---|---|
| bfcl acc(200 行) | ≥ +8pp vs 0.792 | 主效果 |
| bfcl undecodable | ≤ 8/200(从 35 降) | 机制命中 |
| math500 strict | 跌幅 ≤ 1.5pp vs 0.944 | 硬门负迁移 |
| gsm8k strict | 跌幅 ≤ 1.5pp vs 92.9 | 硬门 |
| loopstress | 0/24 不变 | 硬门 |
| ifeval | 跌幅 ≤ 2pp | 硬门 |

任一硬门破 => 该 checkpoint 判死,回退上一 checkpoint 重评;全部破 => 路线关闭进 negative-results。

## 5. 归因与截断规则

- bfcl 提升但 undecodable 不降 => 提升来自"猜对更多"而非机制修复,判决为**部分命中**,
  进 MODEL-CARD 时如实拆解,不宣称修复。
- 训练中途 bfcl-dev(训练分布留出 500 行)饱和 >95% 而测试集不动 => 过拟合格式,立即停训。
- 预算:16 步 x LoRA 为上限,无续约;Tinker 余额消耗在报告中逐行记账。

## 6. 不做的事(边界冻结)

- 不改架构、不动 forward hook、不引入 loom/engram 任何件(Tinker LoRA-only 边界判决)。
- 不做 inference 侧 emit 强制(ctrlgate 负迁移判例在前),该方向独立立项才准动。
- 不与 nvfp4/draft 工作争 GPU:全部训练在 Tinker 云端,本地只跑验收 eval 腿(正常排队)。
