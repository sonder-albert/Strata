# nvfp4 验证判决:dualsmoke + P3 spot(2026-12-08 00:10)

## 实测数据(96-nvfp4-validation 双腿,cov 全 1.0)

**dualsmoke**(parallel-1 draft-off,4 prompts x2):
- 双 pack 均正常启动生成,无 NaN/垃圾/崩溃(crash=0)——smoke PASS;
- tok/s:nvfp4 28.45 vs sq10 28.73(**-1%**,draft-off trunk-only 口径);
- 发散形态:r0_essay@2/r0_repeat@1/r0_math@10/r0_code@143——早期发散在 attention
  trunk 重量化下预期(每 token logits 全程受扰),非腐败形态;**但 repeat@1 说明
  即便最易地形也立即分叉**,SF4 trunk 的数值扰动不可忽略。

**P3 spot**(gsm8k n100 同协议):strict **0.67** vs sq10 baseline 0.933(**-26pp,远超 ±4pp 噪声带**),
lenient acc 0.96,tok/s 42.8。

## 判决:requant 工件质量不可接受——PR 照发但定位收紧

1. acc 96% vs strict 67% 的剪刀差 = 答对但格式/ boxed 形态坏——数值扰动对长链推理的
   精确收尾破坏力大于对粗答案的影响。作为质量探针结论:**Q8_ROW→SF4 离线重量化
   在 attention trunk 范围不是质量无害的**(与 wave95 CHALICE 判决互补:误差是 grid 主导,
   9.4% RMS 的重量化在 deep-chain 任务上不可接受)。
2. **PR 定位调整**:dense SF4 kernel 本身正确(kernel check 5/5 bit-exact host-vs-GPU),
   PR 价值=原生 NVFP4 checkpoint 的就绪路径(native QAD 权重未来到位时即插即用)+
   DRAM 字节削减的管线验证。PR 正文必须明确:requant 数字仅证明 kernel 路径效率,
   生产质量需 native 权重。**不得以 requant 质量数字作为发布质量声明**。
3. tok/s -1%(draft-off)与 wave 初测 +1% 一致(噪声内):attn trunk 仅 1/4 DRAM,
   SF4 化该区间的收益被 unembed/expert/KV 的主导成本稀释——**真实收益数字必须等
   native QAD 权重 + unembed 覆盖,与 PR 正文既有 caveat 一致**。
4. 不阻塞 PR 开启:kernel 正确性证据完备(5/5 bit-exact + smoke + 实测速度),
   质量 caveats 全部如实写入。native 权重到位前 nvfp4 不进生产路径(default-off
   编译态维持)。

## 对 draft 阶段的含义

SF4 trunk 重量化的数值敏感度(fast-divergence)提醒:DFlash2 tap 训练若以 SF4 权重
为 target,hidden 分布与 Q8 基线显著不同——tap 数据采集与 target 部署形态必须同 pack,
不能混用(distill windows 已是 SQ10 采集,与 SQ10 部署一致,无碍)。
