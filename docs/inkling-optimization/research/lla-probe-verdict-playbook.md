# lla-probe 判决剧本(2026-12-07 预注册,数据落地前冻结)

对象:`inkling-lla-spectrum-probe` 产出的 `lla_spectrum_probe.json`。
kernel 内嵌的 e1 阈值判决只是第一轴——本轮探针实际携带**四个独立测量臂**,
判决矩阵在数据落地前冻结于此,防事后合理化。harvest 落地后按本表执行,
任何偏离必须在 commit message 中声明理由。

## 臂 1:loop 轴压缩前提(e1,原预注册,不变)

| e1_mean | 判决 | 后续动作 |
|---|---|---|
| ≥0.80 | 压缩通道 OPEN | codec-fitting 探针立项:LLA SVD-init + KL/attn-out 蒸馏配方,decoder-independent eval;kv 压缩进入 CB server v2 容量规划 |
| 0.65–0.80 | PARTIAL | 仅残差混合编码可行(LoopKV 式 planner);先测 rate-distortion 再决定是否值得 serve 侧工程 |
| <0.65 | CLOSED | cross-loop KV 压缩通道关闭,与共享死刑同等终局性;Inkling division-of-labor 几何在 KV 层面坐实,资源全部转向 loom/engram/draft 线 |

边界条件:K/V 分别报告,取均值判决;若 K 与 V 跨档(如 K 0.81 / V 0.55),
按 V 的档位判决(V 是值载体,K 的匹配函数可被原型化补偿——见臂 3)。

## 臂 2:DLA 零成本分解(mean_ratio + contrast 谱,2612.02990 移植)

判读组合(独立于臂 1,但共同决定 codec 形态):

| mean_ratio | contrast top16 | 含义 | 动作 |
|---|---|---|---|
| >0.7 | >0.9 | mean bypass + 固定 Helmert 基的零学习 codec 就有上限空间 | **最便宜路径**:learning-free codec 原型直接进 serve 侧实验,跳过蒸馏 |
| >0.7 | <0.9 | mean 主导但 contrast 弥散 | 混合:mean bypass + learned contrast basis |
| <0.7 | 任意 | DLA 分解形态不适合 Inkling 轨迹 | codec 设计回到 LLA 联合低秩,不借 DLA 结构 |

机会基线:iid 随机轨迹 mean_ratio 期望 ≈ 1/3(P=3 的零信息地板);
isotropic contrast top16 ≈ 0.24(selftest 实测)。两轴判别带宽充足。

## 臂 3:prototype R²(loom head-safety 尺子,TALA Eq.19-20 移植)

预注册判读:
- R² 均值 ≥0.6 且 p10 ≥0.3:**loom topn 稀疏化的头安全谱存在**——safest_heads 列出的
  高 R² 头是 topn 裁剪的第一候选池;loom v7 stage-2 的头选择有实证依据。
- R² 均值 <0.4:Inkling 键以上下文特异性为主,**任何 token-identity 稀疏化都是高风险的**——
  loom topn 的 negative 结果解读时必须排除"头本身不可裁剪"的混淆;positive 结果含金量反而更高。
- LT-MLA 参考点 0.758(native recursion-1)是**参照不是阈值**——Inkling 无 recursion-native
  训练,期望值本就更低。
- 注意 GQA 近似偏置(组内第一个 q-head):若组内差异未来成为判决相关量,补测;
  当前只用 head 间排序,不受单调偏置影响。

## 臂 4:pass-margin(FLM Fig.14 移植,width-vs-depth 问题)

预注册判读(文档已声明 logit-lens 下界偏置):
- margin23/p2_nll 相对值 <2-3%:**pass-3 串行深度可疑**——FLM 式宽度分配
  (parallel final loops)文献支持度上升,值得立 width-allocation 探针项。
- 相对值 >5%:fixed-3-pass 未进收益递减区,FLM 车道对 Inkling 关闭;
  资源集中于 pass 内优化(conv/attn/moe)而非 pass 结构改造。
- 2-5% 之间:不确定区,不行动;若未来有其他独立证据(pass-skip 实验)汇合再判。

## 横切规则

1. **任何一臂的测量缺失(harvest 无对应 key)按 vacuous 处理**:该臂判决降级为
   "未测量",绝不用其他臂的数据递补——反空虚纪律。
2. 三轴谱(head/layer axis)是描述性测量,**无预注册阈值**——只用于与 LLA Fig.2 的
   形状对比(loop 轴是否最陡),不进判决矩阵。
3. 若 e1 CLOSED 但 mean_ratio 高:不矛盾——mean 共享不代表低秩压缩可行
   (contrast 可以满秩)。此时 mean-bypass-only 的容量收益仍可在 CB server 评估,
   但不再称为"loop 轴压缩"。
