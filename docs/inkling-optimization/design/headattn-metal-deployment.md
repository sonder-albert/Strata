# headattn / headattn-topn Metal 推理部署设计(2026-12-07)

> 前置:loom-headattn-preregistration.md 规则 D——"进入 stage-2 前必须完成 Metal 侧成本实测
> (scan/gather 实测 μs/token),若训练增益换算的 tokens/s 收益 < 部署税,降级为 backlog"。
> 本文档在 v6 数据落地**之前**完成架构核算与 kernel 规格,使 v6 verdict 落地时唯一缺件只剩
> 实测数字本身(微基准已可先行)。
> 训练侧事实来源:`kaggle-loomsidecar/payload/train_loomsidecar_cloud.py`(HeadAttnBank /
> LoomHeadAttnPatch),本文数字全部从该文件与 strata 引擎现状推算,未实测处标注【推算】。

---

## 一、训练数学的部署语义(frozen contract)

每个 loop-core 层 ll(12 层)× pass(3)的 attention head(24)输出是一个**实体**:

- **写端**:`key[ll,h] = attn_out_head @ write_k[ll,h]`(head_dim 128 → key_dim 32),
  value 为 head 输出本体(128 fp32,stage-1 无压缩)。实体在**写入后即常量**,
  下游读取不回流写端梯度——部署侧含义:registry 是**只追加、不回改**的结构,
  推理无需版本化。
- **读端**:query 由**共享低秩端口**派生:`xr = GELU(x @ rport_w1[ll])`(d_hid 2304 → d_r 64),
  `q[h] = xr @ read_q[ll,h]`(64 → 32)。**关键部署性质:query 依赖的是当前层输入 x,
  与实体内容无关**——scan 是纯粹的 32 维点积,无深度递归依赖。
- **topn 臂**:logits = q·K/√32,硬 top-16,softmax-over-top16 前向;**推理与 STE 无关**
  (STE 只是训练装置),部署形态 = 硬 top-N gather + 小 softmax,训练/推理前向完全一致。
- **注入**:`attn_out[h] += gate_inject[ll,h] * Σ_e w[e]·V[e]`,pre-o_proj,per-head 标量 gate。
  gate≈0 时整臂 fold 为零成本(规则 D 的退路)——**部署必须支持 per-(ll,h) gate 折叠**,
  即 gate 绝对值低于阈值的头在 scan/gather/inject 全部跳过。

## 二、实体注册表的内存与成本核算【推算】

**关键结构事实:registry 是 per-(position × entity) 的**。训练 payload 中 K/V 张量形状为
[B,T,E,kd]/[B,T,E,hd]——每个 token 位置沿深度轴产生自己的 E 个实体;不存在跨位置的
实体共享。因此 registry 内存 **M ∝ T × E**,其中 E = 上游实体数(与上下文无关、只随深度增长):

| 量 | 值 | 说明 |
|---|---|---|
| E_max | 864 | 12 core 层 × 24 heads × 3 passes(本层写入前的全部上游) |
| per-token registry 字节 | key: 864×32×4B = 110.6KB;val: 864×128×4B = 442.4KB;**合计 ~553KB/token** | fp32;fp16 减半 ~276KB |
| 对比 KV cache/token | per-token-per-layer-per-pass KV = 2(k,v)×8 kv-heads×128×4B = 8KB(fp32);12 core 层 × 3 passes ≈ 98KB/token 的 SWA 窗口内全量(非环 36 层时 ~24KB/token/层-pass 摊销口径不同) | registry 与 KV **同阶但 ~3-5× 更重**(fp32),fp16 后 ~1.5-2.5× |

**这是部署的头号成本,不是 scan compute**。553KB/token 在 batch-1 decode 的每 token
字节税语义下:模型权重流本身 ~数 GB/pass(固定成本,与 registry 无关),registry 的增量字节税
只在**写入**(每 token 每层写 24 实体 = 12 层 × 24 × (128+32)×4B = 460KB/pass-layer-visit,
实际每 token 只在它经过的层写)和**scan 读取**(见下)发生。

**scan compute(batch-1 decode,per token,单个 query-head)**:
- 每 token 的 query 点 = 12 core 层 × 24 heads × 3 passes = 864 个;每个 query 扫描的
  是**它上游**的实体:层序平均 ~E/2 ≈ 432(层 0 只有跨 pass 实体、末层近全集)。
  scan 总计 ≈ 864 query × 432 实体 × 32 维 ≈ **12M MAC/token**,字节读(fp32 keys)
  ≈ 864×432×32×4B = **47.7MB/token**;fp16 减半 ~24MB。
- topn:同 dense 的 scan(N 选择仍要全量打分,除非上 hierarchical indexer——见 §五),
  gather 减为 16×128 加权 = 2K MAC/query,总加权 dense 864×128×864…(见下)。

对照:模型单次 forward 的 attention qk/pv 在 SWA 窗口内每 token ~2×1024×128×24×12×3
≈ 18.9G MAC 量级。**scan+gather 总成本占 forward compute < 1.5%**【推算】,
与预注册"~2% FLOPs 税"一致——**compute 不是瓶颈,内存带宽才是**:
即 scan 读取 fp32 ~47.7MB/token(M1 Max ~400GB/s 上 **~120μs**),fp16 减半 ~60μs;
对照 batch-1 decode ~31 tok/s(32ms/token)基线,税 **<0.4%(fp16)**。
dense 形态下 gather 权重读取同样按上游均值计,与 scan 同阶或更小;结论:
**compute 与带宽税都在噪声带宽内,真正要实测验证的是 dispatch 固定开销**
(864 query 点若分成 36 visit × 3 kernel = 108 次小 dispatch/token,Metal dispatch
开销 ~5-20μs/次 就会变成 0.5-2ms/token = 1.5-6% 税——这驱使 kernel 按 visit 融合
scan+inject 为单 dispatch,见 §3.2 注)。【推算,实测微基准待做】

**结构性结论:O(深度) 实体数语义不变,但 registry 字节占用 ∝ T 是之前"~130KB/序列"
口径的错误——正确口径是 ~553KB/token(fp32)/~276KB(fp16)。** 这改变了与 sidecar/headcar
矩阵记忆的对比税则:矩阵记忆 M ∝ T 且每 token ~150KB;headattn registry 也 ∝ T 但每 token
~276-553KB,**字节税反而更重**。headattn 的真实部署优势只剩两条:(a)实体语义精确可读
(可 top-N 稀疏、可 prune 长尾),(b)与上下文窗口解耦的**深度轴**结构(SWA 窗外实体
不随窗口滑动失效——KV 滑窗丢历史,registry 的深度轴实体不丢)。税则修正必须进 verdict 解读。

## 三、Metal kernel 规格(v1,topn 部署形态优先)

复用 INK_ZSLOOM 已验证的全部基建:per-slot registry buffer、wmask 防并发写竞争、
pre-o_proj 注入点、tree-step 跳过纪律、alpha==0 零派发反空洞纪律。

### 3.1 Buffer 布局

```
b_ha_key[slot][pos][entity]   fp16, key_dim=32    — 分页,与 KV cache 同分配器
b_ha_val[slot][pos][entity]   fp16, head_dim=128  — 同上
b_ha_wmask                    per-row 写掩码(复用 zsloom 主机侧计算逻辑)
b_ha_q                        [M][24][32] fp32   — per-step query scratch
b_ha_logits                   [M][24][E_max] fp16 — scan 输出(dense)或 top16 压缩后
```

分页对齐 KV:pos 维与 KV cache 同生命周期,`rollback_slot` 天然覆盖(截断即失效,
实体是写入时常量,无需恢复历史版本)。**这是相对矩阵记忆的决定性工程优势**:
M 矩阵的 rollback 语义是未定义混乱,registry 的 rollback 就是 KV 的 rollback。

### 3.2 三个 kernel

1. **ink_ha_write**(每 loop-core visit,grid [M, 24],tg 128):
   写 `key = attn_out_head · write_k[ll,h]`(128×32 点积,threadgroup 内归约)+
   value 直拷。与 zsloom_write 同构,多一个 128×32 投影。每 token 每层 ~19KB 写。【推算 <5μs】
2. **ink_ha_scan**(每 loop-core visit,grid [M, 24],tg 视 E 分块):
   计算 xr(GELU 低秩端口,host 侧还是 device?——**device**,x 已在 GPU;
   2304×64 GEMV 每 query 点 147K MAC,864 点 = 127M MAC/token,这是最大的 compute 项,
   但 GEMV 带宽 2304×4B=9KB/点 ×864 = 8MB/token,~20μs,可接受【推算】);
   q·K scan 输出 top-16 index+weight(单次 pass 冒泡插入,tg 内并行归并)。
   topn 部署形态下本 kernel 直接输出压缩后的 (16 idx, 16 w),dense 形态输出全量 softmax。
3. **ink_ha_inject**(grid [M, 24],tg 128):gather 16 实体 value(16×128×2B fp16 = 4KB/query),
   加权求和 ×gate_inject,加进 b_attn_out。与 zsloom_inject 同注入点,逐头独立 gate 折叠
   (gate==0 跳过整头 dispatch 由 host 侧 dispatch-list 构建时静态决定——
   gate 值在权重加载时已知,零运行时分支)。

   **融合注(由 dispatch 固定开销推算驱动):v1 不按独立三 kernel 实现,而是每 visit
   一个 fused kernel(scan+topN+gather+inject 单 dispatch,write 独立)**,把 per-token
   dispatch 增量从 108 压到 72(write+fused)×36 visit 中的实际 core visit 数;
   query/GEMV(xr 端口投影)在 fused kernel 的 threadgroup 头部算一次供 24 头复用
   ——端口投影是 per-(token,layer) 的,24 头共享同一 xr,本身就该只算一次。

### 3.3 逐位一致性与反空洞

- 训练是 fp32 eager,推理 fp16 注册表**不可能逐位一致也不需要**——这不是 greedy 铁律的
  适用范围(那是推理引擎自身 bit-identity 纪律:同输入同参数同输出)。但**引擎纪律照用**:
  gate 全零 => 零额外 dispatch;tree verify step => 注册表写/读全跳过(与 zsloom 一致,
  理由:分支位置语义未定义;**代价评估**:verify 步的 token 如果接受,其 registry 空洞会
  让后续 token 的上游实体缺失——需要在 accept 后补写(rollback 位置之后的 chain 实体),
  这是 v1 规格里**唯一未定的正确性缺口**,标记为实现期 A/B:方案 a) verify 步照常写
  (实体取自各分支自己的 attn 输出,接受哪个分支实体就是对的——但写入发生在 verify 之前,
  写的是 draft 链的,拒绝即污染;方案 b) verify 跳过 + accept 后增量补写(多一遍 attn
  重放,成本高);**方案 c) 推荐:verify 步照常计算但写进 shadow 区,accept 时 commit、
  reject 时丢弃**——shadow 只需 chain 长度 ≤16 个位置 × 24 实体 × 160B ≈ 61KB/slot,成本可忽略。
- mock 后端必须同步实现 ink_ha 三 kernel 的 python mirror(test_shared_prefix.py 同款
  逐位回归),113 mock 回归不得破。

## 四、实测微基准计划(可在 v6 verdict 之前先做)

规则 D 要的是 μs/token 实测。不依赖训练结果,现在就能测:
1. scan kernel 在 E=864/432/216、fp16/fp32 下的 μs/token(M1 Max,batch-1);
2. write kernel 每 token 每层 μs;
3. 全注入路径在 31 tok/s serve 下的端到端税(INK_ZSLOOM 通道可先行借用:
   zsloom_inject 的字节流量与 ha_inject dense 形态同数量级——zsloom 实测 decode
   84.6-92.3% of baseline 里包含的注入税可作为**上界先验**,headattn 只会更轻
   因为读端只有 16 实体 gather vs zsloom 的全 head 注入)。

## 五、scan 加速的远期选项(仅 dense-wins 判决时启用)

若规则 B 判 dense 显著优于 topn(长尾有信息),E=864 全量 scan 的 95MB/token 读税
需要 indexer 化:AttnEx(2612.01233)的 streaming top-k indexer 设计可移植——
实体键聚类质心(如 64 簇)+ 两级 scan(簇打分 → 簇内精扫)。但这只在 dense-wins
世界线立项;topn-free 世界线 scan 成本不变但 gather 已 negligible, scan 本身
可用 fp16 + 融合降至 ~120μs/token(<0.5% 税),**不预设需要**。

## 六、与 CB server / 连续批处理分配线的交叉结论(2026-12-07 live 采样)

用户对 CB 卡点的假设("不合理的分配操作")经 live 采样+静态审计**部分证伪**:

- **live 采样**(pid 99539,ruler4k 真实流量,12s):memmove 13ms + bzero 6ms + vector
  insert 5ms,合计 **~0.2% CPU**;样本主体是 Metal worker 线程等 GPU。decode 期
  分配/拷贝不是 bound。
- **静态审计确认 counting-sort 修复已落地**(ink_metal_runner.h forward_batch:
  per-step unordered_map heap churn 已换固定栈数组),workspace 全部预分配。
- 剩余真实分配热点按理论收益排序:
  1. `logits_scratch/ logits_buf.resize(take×V)`(ink_serve.h 1504/2615/3139/3482):
     resize 不收缩 capacity,重复大步长下摊销为零——**伪热点,不动**。
  2. `pending_queue.erase(begin())`(2191):O(n) 队首擦除,queue 深度大时真实成本;
     **修复方案:换 std::deque 或 head-index 环形**——改动 5 行内,但收益仅在队列
     深度 >100 的极端突发,优先级低。
  3. ngram ctx 重建(2406-2407):每 decode 步拷贝 prompt+gen 全量,O(L)/token,
     L=4K 时 ~32KB memcpy/token ≈ 0.1% 税;**收益太小,不动**。
  4. **真实的结构性问题不在分配,在内存压力**:serve 进程 RSS 3.6GB 但系统
     7.5/9.2GB swap 已用、pageouts 192 万——ruler4k 慢的主因是**系统级 swap
     抖动**(eval 并发 + Wired 17GB),不是进程内分配。这印证"容量/流量优化是主线"
     的判断:KV 压缩(TALA/LoomKV/nvfp4)减少内存占用才是 CB 吞吐的正解。
- 结论:**CB 分配器原地重建/重算不立项**(实测证据否定假设);cb-server-v2 的价值
  在 PassComposer(verify+decode+prefill 共享 weight streaming)而非分配修复。
  用户的"原地重建或重算有理论收益的也试一试"指令在分配维度已试完并关闭,
  在 kernel 维度(megakernel/scan fused)仍然开放。

## 七、判决后行动表(与预注册对齐)

| v6 verdict | 部署动作 |
|---|---|
| A-win + B-sparse-free | 按 §三 v1 规格实现 topn 三 kernel + shadow-commit;微基准进 PR;HF 集成包附带 Metal 后端 |
| A-win + dense-wins | 同上但 scan indexer 化(§五)先进设计评审,再实现 |
| A-parity + B-sparse-free | 只交付微基准数据进 backlog,不实现 kernel |
| 全体 INSUFFICIENT/DROP | 本文档封存为设计参照(zsloom 通道已验证的 registry/wmask/tree 纪律可复用于任何后续垂直路由机制) |
