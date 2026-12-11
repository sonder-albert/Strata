# dsagraft kernel 原生加载移植(2026-12-07 10:00)——发射前修复,未推送

对象:`~/dageno-modelbench/kaggle-dsagraft/`(SWA→DSA index 嫁接 phase-1 dense-warmup kernel,
架构魔改第一顺位 mod 1,arch-adaptation-design.md §1)。

## 修复动机

原 payload 是**死配方**,发射必然失败或烧光配额:
1. **AutoModel + bnb NF4 加载在此 checkpoint 家族已死**(SKILL.md 8668 固化教训):nvfp4 原生
   dequant 把 expert 展开到 ~52GB,CUDA OOM——loomsidecar kernel 日志实证、depthkv 同墙。
2. **HF 下载 + bf16 全量转换的 run.py 每次发射烧 ~19+ 分钟周配额**(loom v6 同一教训已修)。
3. 周配额仅 6h,这种结构性浪费不可接受。

## 移植内容(全部完成,kernel.py 已重建验证)

| 修改 | 内容 | 验证 |
|---|---|---|
| checkpoint 阶段 | 换成 loom v6 同款 dataset 挂载:`canhun2026/inkling2mini-raw-nvfp4` + `inkling2mini-ckpt-config` symlink,零下载零转换;未挂载则直接 abort(sys.exit 3)不退回 HF 慢路径 | kernel run 段已确认含挂载逻辑 |
| 训练数据 | 优先 `/kaggle/input/inkling-train-texts` 挂载,fallback 才 fineweb 流式自建 | run.py 已更新 |
| 加载器 | AutoModel/bnb 整段删除 → `depthkv_common.load_native_inkling`(expert 保持原生量化 memmap 零拷贝、trunk 流式 bf16 上卡、JIT dequant);`depthkv_common.py` 已复制进 payload | 嵌入 blob 逐字节比对 NONE drift;`BitsAndBytesConfig` 已从嵌入训练脚本消失 |
| kernel-metadata | dataset_sources 三元组已登记 | 已更新 |
| encode 设备 | `.to(model.device)` → `.to(device)`(module 无可靠 device 属性) | 已修复 |

## 接口核验(对 transformers 5.24.1 实测,非假设)

- `Inkling2LoopSlidingAttention` 有 `is_sliding`/`layer_idx`/`head_dim`/`num_key_value_groups`——
  IndexDistiller 的滑动层识别与 repeat_kv 展开成立。
- `eager_attention_forward` 签名与 patch 一致(module, query, key, value, attention_mask, scaling,
  dropout, position_bias, sinks, **kwargs),attn_weights 免费返回——KL 蒸馏 target 不需要额外反向图。
- `Inkling2LoopForCausalLM.model` = Inkling2LoopTextModel(直接 `.layers`)——IndexDistiller 的
  inner-model 发现链终点正确。
- SWA eager attention [B,H,L,L] 矩阵 @L=512 fp32:单头单层 ~50MB 级,激活检查点由 transformers
  自身管理,T4 16GB 预算内(batch=4 时需在第一批 [mem] 输出验证——无此探针,发射后首批日志人工核对)。

## 诚实登记的偏差(与 DSA 原版配方相比)

1. 本 payload 只覆盖 **phase-1 dense warmup**(GLM-5/DSA 的 1000 步 indexer 蒸馏);**phase-2
   稀疏联训不存在**——这是设计意图(index 先证明可蒸馏,稀疏联训需引擎侧 top-k gather 先行),
   但意味着产出物本身**不证明稀疏化可行**,只证明 indexer 能学会局部排序。判决标准应写在
   收割时:distill_kl 稳态值 + 对比 random-init 基线的收敛差。
2. KL target 用的是 **SWA mask 内的局部注意力分布**(窗外已零)——indexer 学到的是局部排序,
   全局检索能力是 phase-2/引擎侧的未证命题。
3. Sparrow 优化器在 matrix、AdamW 在 vector(家族统一);KL target detach、indexer 输入未显式
   detach——query/key 本来就是冻结骨干的输出,无梯度回流路径,语义等价于 DSA 的 detach 设计。

## 状态

**修复完成,待推送。** 推送顺序决策未做:当前 Kaggle 队列 loom v6 → depthkv v7 → lla-probe →
(engram-graft 重推)。dsagraft 入队位置需要 quota 会计——1000 步 × ~未知步时是又一个
"第一周沦为步时标定轮"风险,建议排在 loom v6 判决之后,v7 stage-2 触发矩阵之前。
