# 百度 AI Studio 训练 lane bootstrap 验证报告

日期：2026-12-03（Asia/Taipei）  
范围：仅链路验证，未跑任何训练。所有云端动作零消费或分钟级；A800/V150S 实例本次**未启动**（原因见 §3.4）。

---

## 0. 一页结论

| 通道 | verdict | 实测依据 |
|---|---|---|
| CLI 产线（`aistudio submit job`） | **死路（服务端层面）** | coupon 计费 → create/callback 500 Internal server error；acoin → 11003 余额不足。notebook 免费额度与产线计费账户不互通 |
| hub 上传通道（`aistudio upload`） | **可用但被账户级限速 ~1MB/s** | 多组实测见 §2；19.5GB 全量 ≈ 5.4h，不值得 |
| hub 下载通道（实例侧消费） | **可用，~1.2MB/s**（需 `STUDIO_CDN_HOST` 修复 403） | 25MB tokenizer 字节级一致 |
| notebook 实例 torch | **dead-end（平台政策）** | 2026-11-30 实测拦截；V150S 无 CUDA，A800 上 import torch 被平台替换输出 |
| notebook 实例 **paddle** | **已生产验证的正解** | ctrlgate 在 A800 完成 1450 步训练（12-01/02），gsm8k strict +4.0pp，本身就是最强 hit-gate 证据 |
| hit-probe smoke harness | **已就绪，未执行** | 实例启动今天被人机验证墙拦（§3.4）；harness 落盘可一键跑 |

**训练方向裁决：百度 lane 的 torch 链是 dead-end，paddle 链已经跑通生产。** 今天的新信息是：上传通道速率已定量、产线 CLI 复测仍死、实例启动新增人机验证风控。

---

## 1. CLI 产线复测（`aistudio submit`）

2026-12-03 08:58 实测，探针包 374B：

```
aistudio submit job -n inkling-probe-env -p <pkg> -c 'bash run.sh'   -e paddle3.0_py3.10 -d v100 -g 1 -pay coupon
→ errorCode 500 'Internal server error' (create/callback 阶段)

同包 -e paddle2.6_py3.10 -pay acoin
→ error_code 11003 '创建产线参数校验请求失败: 余额不足，请充值'
```

- 代码包上传 BOS 本身成功，死在创建/计费环节。
- 与 12-01 记录一致：**产线计费体系（A币/算力点 v1）与 notebook 免费额度（A800/bi-v150 每日小时）是两个不互通的账户**，产线账户余额为零。
- 即使服务端恢复，产线只支持 paddle2.4-3.0 + V100（无 A800 选项），且是黑盒执行环境，不适配自定义 Inkling 训练栈。
- **verdict：dead-end，不再投入。** 用户提到的 `train.aistudio-app.com` 路线 12-01 已终审：那是 ERNIE/Qwen 白名单模型的无代码微调服务，token 401，不能跑自定义权重。

## 2. 权重上云通道（`aistudio upload`）实测

### 2.1 两个前置坑（已解决）

1. **SDK 不能创建 dataset repo**：`create_repo` 只支持 model/app，`--repo-type dataset` 会在 preupload 报 `error_code in result`。dataset repo 只能在网页端手动创建（docs 原话："create the repo first in the webpage"）。**但无所谓**——产线 `-m` 挂载已死，dataset repo 没有实际消费者；model repo 在 Gitea 底座上完全等价。
2. **命名空间是数字 UID，不是显示名**：`canhun2023` 在 Gitea 不存在（`GetUserByName` 404）。正确 repo id 是 **`20585541/inkling2mini-native`**。model repo 已通过 `aistudio_sdk.hub.create_repo` 创建成功（`/modelcenter/v2/models/sdk/add` 200）。

### 2.2 速度实测（2026-12-03 上午，本机 macOS 直传）

| 测试 | 结果 | 折算 |
|---|---|---|
| 10MB 随机（非 LFS 通道） | 13.2s | ~0.76 MB/s |
| 100MB 随机 LFS（单文件，默认） | 93.4s | **1.07 MB/s** |
| 100MB 随机 LFS（max-workers 8） | 97.0s | 1.03 MB/s — 单文件无 scaling |
| 6×32MB 并行文件（max-workers 6） | 194.7s | **0.99 MB/s 聚合** — 分片/并行无效，账户级限速 |
| 同内容重传 | 3.5s | 服务端 sha256 去重秒回（二次传输零成本） |
| 1GB LFS 单文件 | 16min40s | **1.07 MB/s**，大文件同速，BOS multipart 通道可用 |

- **19.5GB 全量推算：~5.4 小时**。LFS 单文件上限 50GB（SDK 常量），19.5GB 单文件尺寸本身没问题，纯粹是带宽不值。
- **决定：不上传全量权重。** 理由：(a) 唯一消费者（notebook 实例）已有 hf-orig，且实例内 modelscope 渠道实测 9.96MB/s（33min 19.5GB），比上传快 9 倍还多；(b) hub 下载回程仅 ~1.2MB/s（见下），即使传完，跨集群同步场景下载回实例反而更慢。该通道对本项目是劣化路径，不是备选。
- 已上传（小文件，秒级）：config/tokenizer/index 等 8 个元文件 + tokenizer.json（25MB，46s）。仓库里还留着 10/100MB/1GB 探针文件（CLI 无删除命令，需网页端清理，不影响使用）。

### 2.3 下载回程（实例侧消费视角）

- 默认 CDN host `bj-gitea-online.cdn.bcebos.com` 对 LFS 文件 **403 Forbidden**（SDK `switch_cdn` 的 LIMITED_HOST 签名 host 不匹配 bug）。
- 修复：环境变量 **`STUDIO_CDN_HOST=gitea-cdn.baidu-tech.com`**，25MB tokenizer.json 下载 21.5s（~1.2MB/s），**与本地原件 byte-identical**（cmp 验证）。
- 注意：文件落在 `._tmp/` 下未 rename 到目标名（SDK 收尾 bug），用的时候取 `._tmp/<name>`。

## 3. notebook 实例 lane

### 3.1 torch：dead-end（平台政策，非技术问题）

既有实测（2026-11-30，V100-32G 实例）：任何 import torch 的子进程输出被整段替换为 "Cannot run import torch because of system compatibility"，即使逻辑本身成功——输出层拦截/进程杀死。torch 2.6 wheel 本身含 sm_70，**不是兼容性问题，是平台政策**。今天未复测（实例起不来，见 3.4），但该结论三天内两度一致，且与用户任务书要求「pip install torch」直接冲突——这是任务书里需要修正的前提。

- 免费 GPU（bi-v150S 32GB）：天数智芯 iluvatar 自定义设备，**无 CUDA**，torch CUDA 物理不可用；paddle 走 custom_device。
- A800 80GB：有 CUDA，但 torch import 被平台拦截。
- 结论：**torch 链在百度 lane 无任何落地组合**（免费卡无 CUDA + CUDA 卡禁 torch）。如果 paddle 产线不适合 torch 工作负载——不是产线不适合，是整个平台禁止 torch。

### 3.2 paddle：已生产验证（这就是 smoke 要的答案）

任务书要求的 hit-gate 证据，已有的比要求更强：

- ctrlgate 训练在 A800 上完成 **1450 步**（2026-12-01/02）：step0 loss 7.298 → 单调下降，最终产物 `ctrlgate_bias.safetensors`。
- 加载路径即本报告 smoke 用的同一条：原始量化 ckpt → GPU dequant → fp16 前向。**第一步 step0 loss 7.30 ≈ ln(200k vocab)=12.2 的随机基线远低**，且持续学习——本身就是权重映射正确的实证（错误映射的 loss 会钉在 ~22，torch triton 事故实证过）。
- 下游 canonical A/B：gsm8k n150 strict **67.3% → 71.3%（+4.0pp）**，tok/s 不降反升。权重链条端到端正确已是 settle 事实。
- 向量化 MoE 数值验证 rel-err 2e-7（A800 实机）。

### 3.3 hit-probe smoke harness（本次新交付）

`~/dageno-modelbench/baidu-lane/smoke-pkg/`（< 70KB，远低于 50MB）：

- `hit_probe_paddle.py` — teacher-forced hit-rate 探针：与 torch trainer 同协议（97 token、前 32 position 跳过、argmax hit + CE loss），gate：hit>0.45 或 loss<4.0。硬性拒绝非量化 ckpt（bf16 overlay 直接 exit 32）。
- `paddle_inkling.py` / `load_real.py` / `st_reader.py` — 直接复制自生产验证的 `~/dageno-modelbench/paddle-ctrlgate/`（w13 interleave、nvfp4/mxfp8 dequant、全部 iluvatar/CUDA 修复都在里面）。
- `bootstrap_smoke.sh` — 一键链：设备探测 → ckpt 存在/格式双 gate → 探针，超时保护内嵌（缺权重直接中止而非下载 33min）。
- `probe_texts.jsonl` — 4 段 fineweb 风格自然散文探针文本。

执行方式（实例可启动后，~15min 内完成）：
```
cd ~/dageno-modelbench/aistudio
python asclient.py start acoinCardA100Schedule   # 或免费 V150S——但注意 §3.5 显存约束
python asclient.py upload ~/dageno-modelbench/baidu-lane/smoke-pkg work/smoke-pkg
python asclient.py shell 'bash /home/aistudio/work/smoke-pkg/bootstrap_smoke.sh' --timeout 1800
```

**今天未执行的原因：见 3.4。** 它的边际价值本来就有限——§3.2 的生产证据已经覆盖了它要验证的东西；它的真实用途是未来换 checkpoint/换平台版本后的快速回归。

### 3.4 新阻塞：实例启动人机验证

2026-12-03 09:00 实测，`POST /studio/project/running`（免费 normalSchedule CPU）返回：
```
errorCode=8407 您的账号存在安全风险, 请在完成人机验证之后继续操作
```
- 11-30 深夜起 GPU 启动就间歇触发滑块风控；12-01 凌晨曾自然消失，今天**连免费 CPU 都被拦**。
- 这不是付费/配额问题，是账号风控状态。需要用户手动在浏览器过一次滑块验证（UI 操作，我无权代为执行）。
- 影响：今天无法做任何实例内验证。**解除条件：用户在 AI Studio 网页手动启动一次项目环境并完成滑块。**

### 3.5 显存/设备事实（复用既有实测）

- bi-v150S 32GB：fp16 参数 52.8GB > 32GB，**物理上跑不了全参数前向**——hit probe 在免费卡跑不了，除非改 lazy-dequant（未实现，工作量约半天）。
- A800 80GB：fp16 加载 ~53GB + 激活，97 token batch1 探针无压力；训练时 1450 步已实证。
- A800 扣费口径 UNVERIFIED：schedule 标注 5000/h（推测 5 A币/h，余额 1000），与用户所述「每日 20h 免费」对不上——启动前以页面弹窗为准。

## 4. 建议的训练 job 配置草案（未执行）

在 paddle lane 已验证的基础上，训练入口不需要新设计——就是 12-01 跑完 ctrlgate 的那套：

```bash
# 实例: acoinCardA100Schedule (A800 80GB), paddle 3.3.0 项目镜像
python train_ctrlgate_paddle.py   --checkpoint work/hf-orig/model-00001-of-00001.safetensors   --data work/ctrlgate/train_data.jsonl   --dtype float16 --steps 1500
# 参考速率: ~14s/step @ batch4×512 → 1500 步 ≈ 5.8h
# 纪律: 后台进程+日志文件; 完成立即 asclient download 产物; 30min 无响应止损
```

新增 smoke 前置（建议每次换权重/换镜像后跑一次）：`bootstrap_smoke.sh`，~15min。

如果未来必须 torch（例如直接复用 NeMo/GRPO 生态）：百度 lane 无解，走 ModelScope 实例/Colab/Tinker，这三条已通或已有方案。

## 5. 文件清单

本次创建/修改（全部本地，`~/dageno-modelbench/baidu-lane/`）：

- `REPORT.md` — 本报告
- `smoke-pkg/hit_probe_paddle.py` — hit-rate 探针（新写）
- `smoke-pkg/bootstrap_smoke.sh` — 一键 bootstrap（新写）
- `smoke-pkg/probe_texts.jsonl` — 探针文本（新写）
- `smoke-pkg/paddle_inkling.py` / `load_real.py` / `st_reader.py` — 复制自 paddle-ctrlgate 生产链
- `submit-probe/pkg/run.sh` — 产线环境探针（提交了两次，均未创建成功，无消费）
- `upload-probe/` — 上传测速探针文件（10MB/100MB×2/6×32MB/1GB）
- `dltest/` — 下载回程验证（tokenizer.json byte-identical）
- `page_*.html` — 前端探测快照（可删）

云端状态：model repo `20585541/inkling2mini-native` 已建并内含：config/tokenizer 全套（byte-identical 验证过）、smoke-pkg 的 .py/.jsonl（注意 `.sh` 被 hub 后缀黑名单拒绝——bootstrap_smoke.sh 只走 asclient upload 分发）、测速探针文件（10/100MB/1GB，网页端可手动清理）。无任何运行中实例；无任务消费。
