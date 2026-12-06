# 百度 AI Studio lane 现状笔记（loom v6 迁移任务附带产物）

日期：2026-12-07 00:02（Asia/Taipei）  
状态：**全部入口封锁，BLOCKED**。本文件是为未来重开此 lane 保留的全部实测事实。

---

## 0. 一页结论（2026-12-07 复审）

| 入口 | verdict | 今日实测证据 |
|---|---|---|
| CLI 产线 `aistudio submit job`（coupon） | **死路（账户层面，非故障）** | 创建请求返回 `errorCode 500 "余额不足，请充值"`（CLI 上层报 11003）。12-03 的服务端 500 故障已修复——错误信息从 "Internal server error" 变成明确的余额不足，说明参数校验真实执行了，产线计费域余额就是零 |
| CLI 产线 `aistudio submit job`（acoin） | 死路（任务规则禁止付费） | 12-03 已实测 11003 余额不足；本次未重复测试 |
| notebook 实例控制面（cookie 通道） | **风控墙仍在** | `POST /studio/project/cluster/allList` → `errorCode 8407 您的账号存在安全风险, 请在完成人机验证之后继续操作`（2026-12-07 00:00 实测，与 12-03 相同） |
| notebook GPU 配额 | **本周已耗尽** | `POST /studio/resource/user/summary` → `resourceWeekQuotaMap: {DEV:0, DCU:0, V100:0, A100:0}`，`resourceTotal:0, resourceFree:0`。权益上限 `V100:2880分/周, A100:240分/周`，但剩余全为 0。重置时间未知（UNVERIFIED） |
| notebook 实例内 torch | **平台政策禁止**（未复测） | 12-03 报告：V100 CUDA 实例上任何 `import torch` 输出被整段替换为 "Cannot run import torch because of system compatibility"。免费 bi-v150S 是天数智芯 iluvatar 卡，无 CUDA。即 torch+triton 负载在 notebook lane 物理+政策双重不可行 |

任务前提（"Baidu V100-32GB SDK pipeline jobs can run the same payload NOW if the environment cooperates"）不成立：**即使 coupon 产线恢复，pip 安装 torch/triton 只是必要非充分条件——产线计费账户与 notebook 免费额度不互通，且该账户余额为零，无解**。

## 1. CLI 产线实测细节（可复用）

### 1.1 提交语法（参数校验免费，可安全探测）

```bash
aistudio submit job -n NAME -p PKG_DIR -c 'bash run.sh' \
    -e paddle3.0_py3.10 -d v100 -g 1 -pay coupon
```
- env 枚举：`paddle2.4_py3.7 / paddle2.5_py3.10 / paddle2.6_py3.10 / paddle3.0_py3.10`（无 paddle3.3）
- 硬件只有 `v100`（32GB），GPU 数 1/4/8
- 代码包为目录，zip 后 ≤50MB
- `-pay` 枚举：`acoin`（A币，付费）/ `coupon`（算力点 v1）
- `-m` 可挂最多 3 个 dataset

### 1.2 计费事实（2026-12-07 复审）

- **产线计费域（A币/算力点 v1）与 notebook 实例资源域（V100/A100 小时、算力点）是两个不互通的账户**。12-02 终审结论，12-07 的错误信息变化（服务端 500 → 明确"余额不足"）进一步确认：校验路径本身已通，余额就是零。
- 未发现任何面向产线域的算力点充值/发放渠道（UNVERIFIED，未在网页端检查过）。
- 探针提交在"参数校验"阶段即失败，不产生消费；真正的消费从 bosacl+上传+回调成功后才可能开始。因此探测是免费的。

### 1.3 日志/产物回收机制（未实测，来自 SDK 源码）

- `aistudio job <id> ls` / `cp` 管理的是 job 容器内 **output 目录**（经 BOS STS 中转），不是 stdout。
- SDK 无 stdout 日志 API。**如果未来此 lane 复活，必须在 run.sh 里把日志 tee 到 output 目录**（或在脚本里主动 `cp`），否则日志不可回收。
- 相关 API（`aistudio-sdk 0.3.9` 源码）：
  - create: `POST https://aistudio.baidu.com/paddlex/v3/pipelines/sdk/create`
  - list: `POST /paddlex/v3/pipelines/sdk/list`（今日实测 errorCode 0 空表——服务端正常）
  - stop: `POST /paddlex/v3/pipelines/sdk/stop`
  - output 文件: bosacl STS + `job ls/cp`

## 2. `train.aistudio-app.com` 终审

- 裸域各路径（/doc /docs /api /swagger /openapi.json）全部 nginx 404（12-07 复测）。
- 11-29 已终审：那是 ERNIE/Qwen 白名单模型无代码微调服务的后端，token 无效，不能跑自定义权重。与 loom payload 无关，不再投入。

## 3. notebook 实例 lane 复审

cookie 控制面（`~/dageno-modelbench/aistudio/asclient.py`）仍可用：`user-info`、`project detail`、`resource summary` 均 errorCode 0。但：

1. **风控墙**：`allList`（及推测 `running`）触发 `errorCode 8407 账号存在安全风险`。12-01 凌晨曾自然消失一次，12-03 起持续至今。解除条件：**用户在 AI Studio 网页手动过一次人机验证（滑块）**。我无法代过。
2. **配额耗尽**：`resourceWeekQuotaMap` 全 0。即使风控解除，GPU 实例也起不来。重置时间点 UNVERIFIED——若按自然周（周一 00:00）重置则今日应为满额，实测仍 0，说明要么重置周期不是自然周、要么权益未到账/已消耗。**解除前需要在网页端确认配额页**。
3. **torch 政策拦截**：12-03 已定论，本次未复测（实例起不来）。就算 1+2 解除，torch+triton 负载仍大概率被输出层拦截。绕过政策不在任务授权内。

## 4. 权重上云通道（12-03 定量结论，今日未变）

- `aistudio upload`（hub 通道）账户级限速 **~1MB/s**，19.5GB ≈ 5.4h，不值得。已建 model repo `20585541/inkling2mini-native`，含 config/tokenizer 全套（byte-identical 验证过）。
- 实例内 modelscope 渠道实测 **9.96MB/s**（33min/19.5GB）——若实例 lane 复活，这是唯一的权重通道。
- hub 下载回程 ~1.2MB/s，需 `STUDIO_CDN_HOST=gitea-cdn.baidu-tech.com` 修 403，文件落在 `._tmp/` 下要手动取。

## 5. loom v6 payload 的环境需求清单（迁移评估用，已读代码确认）

- python deps：`torch`（CUDA, sm70 可用即可）+ `triton` + `transformers>=5.24` + `tokenizers` + `safetensors` + `datasets` + numpy
- checkpoint：`model-00001-of-00001.safetensors`（18.6GB，nvfp4 原生量化）+ config/tokenizer 全套（kaggle 上靠 dataset mount，云上需 modelscope/HF 下载）
- 训练数据：`train_texts.jsonl`（本地 `~/dageno-modelbench/kaggle-datasets/inkling-train-texts/train_texts.jsonl`，小文件）
- 显存：T4-16GB 靠 expandable_segments + 微批勉强装下；V100-32GB 宽松。fp16 dequant 后参数 ~53GB——**这是 notebook lane fp16 路径的数字；torch 路径用的是 nvfp4 JIT dequant（triton kernel），Kaggle T4 实测可装进 16GB**，V100-32GB 无压力
- triton sm70（V100）：官方支持，非障碍
- 运行结构：单进程一次加载 backbone，6 个 arm（base/lora/headattn/headattn-topn/sidecar/headcar）各 250 步，Kaggle 预估 ~5h
- 产物路径硬编码 `/kaggle/working/loom_{arm}.pt`（`run_loom_singleproc.py` train_arm teardown），**迁移时必须改为参数化或适配 output 目录**——这是唯一已知的代码级移植修改点

## 6. 复活条件（按依赖序）

1. 用户网页端过人机验证（解除 8407 风控）
2. 确认配额重置/到账（网页端配额页；`resourceWeekQuotaMap` 任一 GPU 项 > 0）
3. notebook 实例内实测 `import torch` 是否仍被政策拦截（免费 CPU 实例即可测，不耗 GPU 配额）
4. 若 3 通过：V100 notebook 实例 + modelscope 权重通道 + 适配产物路径后跑 smoke
5. CLI 产线 lane：除非产线计费域获得算力点（用户操作，非我可达），永久死路

## 7. 备选（不在本 lane 内，仅供上层决策）

12-03 报告已列：ModelScope 实例 / Colab / Tinker 三条 torch 兼容路线已通或有方案。Kaggle lane 12-12 解禁。
