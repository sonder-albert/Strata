# wave98 arXiv 扫描（2026-12-14，12-07→12-10 窗）

核验方式：arXiv API id_list 一手核验，四篇全部真实（标题+摘要级）。
幻觉防火墙沿用：wave96 六连禁引不变；本波每篇均单独核验，未核验不入档。

## 分级

### LoopExit（2612.17080）— **ADOPT 候选，passskip 线直接竞品/参照，需精读**
prefill 中段退出：只有最后 w 个 prompt token 进剩余 Core rounds（共享中点 KV + 宽度 w 局部窗），
Coda 与 Prelude 逆序配对只处理最后位置且不存 KV。**prefill compute 与常驻 KV 各砍近半，
decode perplexity 反而 -1.1~-1.4%**，retrofit 仅需 2-10% 额外 token。
- 144M-770M dense 八轮验证 + 51B KDA/69B MLA looped MoE 四 bench +2.78/+1.33 vs non-loop。
- 128K TTFT 实测加速 1.92-1.98×，decode 近持平，fixed-memory throughput 更高。
- 与我们 passskip prefill（HOLD 中）的关系：同族问题不同机制——我们是训练-free 的
  pass 选择性跳过，LoopExit 是训练-aware 的中段退出+逆序 Coda 配对。
  **它的"midpoint exit + 逆序配对"几何是结构发现，perplexity 逆降说明全 prefill 的
  深轮计算对大多数位置是浪费甚至有害**——这与 passskip 的方向性证据互洽但更强。
- 行动：passskip 点火前必须精读 LoopExit 全文——若其 retrofit 配方可直接吸收，
  passskip 臂结构需重设计（加入"逆序 Coda 配对"与"共享中点 KV"两个对照臂）。
  判决影响范围=prefill 线，不动 decode。

### LoopDAS（2612.15005）— MONITOR（delta-guided activation sparsity）
跨相邻步共享投影权重的通道选择稀疏化。训练-free 方向但 activation sparsity
在我们 byte-bound  regime 杠杆存疑（算术非瓶颈）——先不入实验队列，标记跟踪。
若后续证据显示 expert 段算术占比上升（CB 饱和场景），重新评估。

### Frozen-KV expressivity（2612.12433）— 理论参照，与已 settle 的跨-pass KV 共享死刑互洽
LT vs FLT 表达力边界依赖 parallel cross-loop context updates——为我们
"跨-pass KV 共享死刑"提供理论侧解释：KV 冻结丢的是跨轮上下文更新能力。
纯理论，无行动。

### LoopDistill（2612.12385）— MONITOR（student-aware KD，readouts 深度感知监督）
蒸馏训练方法论，远期训练线参照，当前无容量不立项。

### 其他本波命中（核验后判低相关，不跟踪）
TwoHops 已结案（2612.15632 此前精读）；MixLoop 2612.15467 编号与 wave96 禁引
2612.11618 不同——**注意区分**：本波的 MixLoop 是 15467 非 11618，标题相近但需单独核验
才可引用，目前未核验不入档。Thinking-is-Talking/LoopChem/LoopViM/LoopHR 与主线无关。
