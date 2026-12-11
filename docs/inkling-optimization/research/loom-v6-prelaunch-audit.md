# loom v6 kernel 发射前审计(2026-12-07 09:50)—— PASS,可发射

对象:`~/dageno-modelbench/kaggle-loomsidecar/`(v6 单进程六臂 kernel,12-12 08:00 配额刷新后
push_watchdog_v6 自动重建+推送)。纯静态+本机 CPU 测试,未动训练代码。

## 逐项核查结果

| 检查项 | 结果 | 证据 |
|---|---|---|
| kernel.py 与 payload 同步 | PASS | build_loom_kernel.py 重建后逐 blob 比对:drift NONE |
| STE 公式正确性 | PASS | `w = sparse_w.detach() − dense_w.detach() + dense_w`:forward 硬稀疏、backward dense 梯度直通,数学正确 |
| checkpoint 快照正确性 | PASS | registry 以 tuple 快照进 read_block,backward 重算不受 end-of-forward 污染(12-06 已修的潜在梯度腐败) |
| 实体注册 detach + 跨 pass 共享 | PASS,符合预注册 | pass-2/3 读 pass-1 实体是 loop-aware 变体的设计意图(预注册 §1);detach 防 36 层反向图爆炸;随机写键是"路由机制纯净信号"的刻意选择,write-key 训练明确留 stage-2 |
| zero-init gate | PASS | gate_inject 零初始化 → α=0 基线逐位不变(smoke test 1 实证) |
| 多样性探针 | PASS | probe 在 torch.no_grad 下运行(避免 checkpoint 重算双计),训练后 teardown 前测量,entropy/effective-entities/top1/5-share 全套输出 |
| crash-resume | PASS | 每 eval 边界 checkpoint bank+optimizer+numpy RNG 位点;journal 重放保证 verdict parser 拿到完整损失曲线 |
| LoRA 对照臂参数匹配 | PASS | rank 从发现的实际 q/k/v 维度解出(2304×3072 / 2304×1024),修正了 v5 的 ~13% 欠配 |
| 优化器一致性 | PASS | SparrowND(matrices)+ AdamW(vectors/gates),六臂统一;单进程内 RNG 纪律复刻 v5 的子进程边界 |
| smoke 测试 | **9/9 PASS**(headcar/headattn/headattn-topn × zero-init 不变性/扰动差异/gate 梯度非零) | 本机 CPU 实测 |
| singleproc 逻辑测试 | **6/6 PASS**(优化器分流/参数覆盖/patch 装卸) | 本机实测 |

## 残留风险登记(不阻塞发射)

1. **优化器换代的横比断裂已声明**:v5(纯 AdamW)截断曲线与 v6(SparrowND)不可横比,v6 是自含确认轮——代码注释已写明,判决时勿引用 v5 曲线。
2. pass 间共享注册表的分布漂移风险预注册 §三-4 已登记:若全部臂(含 lora)后 1/3 步发散,先怀疑 shared-registry 稳定性而非机制。
3. T4 显存:step<=2 的 [mem] 日志会报 peak/headroom,发射后第一批输出必须核对此行——checkpointed read 的 ~5-10% 步时成本是设计内交换。
4. diversity 探针默认 probe_batches 参数由 runner args 控制,发射后确认 `[diversity]` 行出现在两个 headattn 臂——缺失即视为探针 vacuous,判决降级处理(反空虚纪律)。

## 追加审计(09:55):配额预算风险与收割链修复

**配额数学**:T4 周配额 21600s(6h,12-12 08:00 台北刷新)。v6 预算 = 250 步 × 6 臂 × ~12s/步 ≈ 5h + 自测。
**12s/步是无实证基线的估计**——loom 系列从没有一条臂在 T4 上跑完过。若真实步时 20s,预算 8.3h > 配额,尾臂必然丢失。

**结构性缓解(已存在,不需改代码)**:
1. 臂序 decision-critical-first(base→lora→headattn→headattn-topn→sidecar→headcar):配额耗尽时丢的是 sidecar/headcar,核心判决(base vs lora vs headattn 两臂)已落。
2. crash-resume journal + checkpoint 写入 /kaggle/working,**kernel 输出包在会话结束(含 cancel/quota-kill)时会带回这些文件**——journaled loss 行让 verdict parser 重建完整曲线,ckpt 可在下一周配额中续训(arm 级 resume 已验证)。
3. 已修:harvest 链原本只在 complete/error 触发,**cancel/cancelled 状态会无限挂起**——loom_v6_harvest.sh 已扩展,本地脚本已更新。

**不可缓解项(诚实登记)**:Kaggle REST 在 kernel 运行期间不暴露 stdout(kernels/output 空),**步时无法中途观测**,无法做中途 cancel 决策。这意味着第一周的结果必然是"拿到什么算什么"——若步时灾难,第一周沦为步时标定轮(同 depthkv 的教训路径),判决顺延到第二周。这是配额约束的固有成本,不是设计缺陷。

## 结论

**GO — v6 kernel 无需任何修改即可发射。** 配额刷新(12-12 08:00 台北)后 push_watchdog_v6 自动重建+推送,
loom_v6_harvest 自动收割;判决按预注册执行,v7 stage-2 触发矩阵(loom-v7-stage2-design.md §1)已就位。
