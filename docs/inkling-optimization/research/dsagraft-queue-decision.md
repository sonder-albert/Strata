# dsagraft 入队决策(2026-12-07 11:50,leader)

## 结论:第五顺位,loom v6 判决后再评估;发射前必须补三项反空虚加固

kernel 修复已完成(dsagraft-native-loader-port.md,死配方已活),但**不排在当前队列**。

## 决策依据

1. **配额数学**:本周配额 6h,已排队 loom v6(~5h)+ depthkv v7(~4-7h)+ lla-probe(~0.6h)
   + dspark-v2fixed(第三顺位 slot-filler)+ engram-graft(第四顺位)——**深度超售**。
   dsagraft 1000 步 × bs4 × seq512 即便顺利也是 2-4h 量级,本周无望。
2. **优先级链**:用户排期 arch 魔改第一,但 DSA graft 的 phase-1 indexer 蒸馏的服务端价值
   (sparse top-k retrieval)依赖 CB server 与 attn kernel 改造链,而 infra 阶段的 megakernel
   A/B、PassComposer 激活判决都还没落地——**先证明推理侧能吃下 sparse 收益,再训 indexer**,
   不然训出来也是库存资产。
3. **loom v6 判决可能改变架构线优先级**:若 headattn/topn 臂胜出,注意力改造的重心是
   跨 head 路由而非跨位置稀疏检索——DSA indexer 与 loom 不是替代关系但共享注意力改造预算。

## 发射前必须补的三项加固(审计发现,当前 payload 缺口)

| 缺口 | 风险 | 修法(套用 depthkv/ctrlgate 同款) |
|---|---|---|
| 无 [mem] headroom 自证 | bs4×seq512×fp32 attn 权重图(sliding 层 firing × 24 头 × 512² fp32 单 firing ~100MB,3-pass 累积 ~1.8GB+反传)有 OOM 可能;无日志就无法裁决 | 前 3 step 打 peak/headroom(一行,照抄 train_depthkv_cloud.py) |
| 无 hit-rate 权重正确性门 | backbone 映射错了 1000 步全是垃圾(成本 >depthkv:bs4 不是 288 标量) | 训前 teacher-forced hit <0.3 拒训(照抄) |
| 无中间 checkpoint | quota-kill 后 1000 步全损,resume 不支持 | eval-every 边界 torch.save(bank+optimizer+step)(照抄 depthkv 的 ckpt dict 结构) |
| (次要)无 val heldout | KL 下降不可信程度上升(训练集过拟合不可分) | 末段 5% 文本 heldout,eval-every 报 val KL |

加固工作量 ~40 行,全部有现成模板。**本周不加固,因为不发射**;
loom v6 判决落地后若 dsagraft 升顺位,先加固再进 watchdog。
