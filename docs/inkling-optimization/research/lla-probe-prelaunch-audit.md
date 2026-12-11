# lla-probe kernel 发射前审计(2026-12-07 10:30)—— 修复后 PASS,可发射

对象:`~/dageno-modelbench/kaggle-lla-probe/`(loop 轴 KV 奇异谱探针,LLA/LoopVQ/LoopKV 压缩线的
决定性前提测量;配额刷新 12-12 08:00 台北后 llapush watchdog 自动推送,顺位第三)。
纯静态+本机 CPU 测试,未动 GPU。

## 发现并修复的致死缺陷

**`LOOP_END` 未导入 → NameError,整个探针零产出。**
`PassMarginHook.__init__`(lla_probe.py:240)使用 `text_model.layers[LOOP_END - 1]`,
但模块的 depthkv_common 导入清单只有 `NUM_LOOP, NUM_PASSES, LOOP_START`。
`LOOP_END` 不在模块命名空间(AST 验证),**第一个文本的 forward 一调用 hook 注册就崩**,
耗费全部 checkpoint 加载时间(~15-20min T4)后零产出——与 dspark-v2 export 事故同型。
py_compile 无法发现(运行时 NameError),pyflakes 扫描确认修复后无其他未定义名。

修复:`LOOP_END` 加入导入清单;kernel.py 已重建,blob 与 payload 逐字节一致。

## 逐项核查结果

| 检查项 | 结果 | 证据 |
|---|---|---|
| selftest(纯 CPU 统计校验) | **全 PASS** | iid 基线 e1=0.393 落在机会带;合成低秩 e1=0.993 检出;正交通道 e1=0.333;axis_spectrum/ContrastGram/mean_ratio/pass_margin_nll 七组全部判别正确 |
| pyflakes 未定义名 | PASS | 修复后仅剩 prototype_r2 内部两个 dead local(占位函数,实际计算走 run_probe 内联路径,无功能影响) |
| kernel.py ↔ payload drift | PASS | build_lla_kernel.py 重建后嵌入式 blob 与 payload 逐字节一致 |
| 捕获协议正确性 | PASS | KVCapturePatch 是 DepthKVPatch 式全量重实现(conv 状态只走一遍,非 capture-then-call),截获点 conv+norm 之后 cache.update 之前,与序列键位语义逐位一致;pass-through 数学零改动 |
| pass 计数器对齐 | PASS | 每 loop 层每 forward 触发 NUM_PASSES 次,modulo 对齐;多文本间计数器不重置但 NUM_PASSES 整除,对齐保持;PassMarginHook 每文本显式重置 |
| capture 内存上限 | PASS | 12 层×3 pass×(k,v,q) bf16 ~48MB/文本;axis_store 采样 ~30MB/文本×6 文本累计 ~180MB——T4 无压力 |
| checkpoint 供给 | PASS | run.py 复用 ctrlgate/loom 同款 dataset 挂载优先+符号链接链(inkling2mini-raw-nvfp4 + ckpt-config),零下载;HF fallback 仅登记 |
| depthkv_common 一致性 | PASS | 与 kaggle-train/payload 逐字节相同(lm_head rename 链、nvfp4 直读修复全部在内) |
| 前向调用约定 | PASS | `text_model(input_ids, cache=DynamicCache, use_cache=True)` 与 run_loom_singleproc/train_loomsidecar 实证路径相同 |
| 预注册判决阈值 | PASS | e1≥0.80 OPEN / 0.65-0.80 partial / <0.65 CLOSE;iid 机会基线 0.393(selftest 实测标定),0.65 阈值距机会带 ~6 个标准带以上,判别力充足 |

## 设计性偏置登记(已在报告协议中声明,非缺陷)

1. pass-margin 的 logit-lens 跳过非共享输出层(18-23),margin 是 stop-early 反事实的**下界**——
   判决相关的量是 pass 间 ORDERING,不受单调读出失配影响;协议注释已写明。
2. TALA prototype R2 用 GQA 组内第一个 query head 近似匹配函数——语义不变(打分保真度),
   组内差异未测;若未来 loom 稀疏化按 q-head 粒度落地,需要补组内方差测量(当前判决不需要)。
3. 三层轴谱(layer-axis)以 token 索引对齐跨层堆叠,mean-over-batch+KV——是 LLA Fig.2 的
   operationalization 移植,非精确复刻(原文未给对齐细节);报告中已注明。

## 配额预算

6 文本 × seq512 × 1 次 forward + CPU 分析:GPU 占用主要是 checkpoint 加载(~15-20min)+
forward(~1-2min/文本 T4)。**总计 ~30-40min,6h 周配额的 ~10%**——低成本高判别力,
是全部排队 kernel 中配额性价比最高的一个。顺位第三(loom v6 → depthkv v7 → lla-probe)
合理:前两者的训练判决需要它们的完整周期,lla-probe 的测量结果反而可能改变它们的
后续方向(loop 轴压缩 OPEN/CLOSE 影响 codec 线立项),**建议配额刷新后若有第二槽空位,
lla-probe 可与第一顺位并行**——已登记给配额日编排,不改动现有 watchdog 顺序。

## 结论

**GO — 修复 LOOP_END 导入后 kernel 可发射。** kernel.py 已重建同步;llapush watchdog
(pid 99359)12-12 撞线时自动推送修复后的版本。本审计的修复是队列内第三个"发射前拦截"
(v2 export .weight、dsagraft 加载链、lla LOOP_END)——该纪律已回本三次。
