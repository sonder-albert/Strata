# 百度 A800 loom v6 训练通道报告

日期：2026-12-07 05:20（Asia/Taipei）
任务：打通 paddle-loom payload 在百度算力上的真实训练通道，至少一次 smoke 步数验证。

---

## 0. 一页结论

**通道结论一句话：notebook 实例通道（cookie 控制面 + Jupyter kernel exec）是唯一可行通道，A800 80GB 是唯一可行机型，且该通道在 12-01/02 已被 ctrlgate/engram 生产训练实证——今天唯一的阻塞是账号级人机验证风控墙（errorCode 8407），解除它需要用户在网页端过一次滑块。**

| 子问题 | 结论 | 证据 |
|---|---|---|
| A800 程序化访问 | **有，且是生产验证过的**：cookie 控制面 `POST /studio/project/running` 启停实例 + Jupyter kernel websocket exec + 内核 base64 文件通道。SDK 产线无 A800 | 本报告 §1；`aistudio/API-NOTES.md`、`asclient.py`；12-01/02 ctrlgate 1450 步/engram 1220 步生产记录 |
| SDK 产线（`aistudio submit job`） | **死路（双重）**：env 最高 paddle3.0（不满足 3.3.0）、device 只有 v100（装不下），且计费域余额为零——今天复测仍是"余额不足" | §1.3，今日实测命令+输出 |
| paddle 3.3.0 约束 | **notebook 镜像自带 3.3.0，无需任何 pip 覆盖**。项目 10936391 的 `projectFraText: "PaddlePaddle 3.3.0"` 今日 API 复测确认；`aistudio submit` 的 paddle3.0 env 反而给不出 3.3.0 | §2，今日 `project detail` 输出 |
| 权重传输 | **不需要传输**：`hf-orig` 量化 ckpt（19.5GB）自 ctrlgate 时代起就在实例持久盘 `/home/aistudio/work/hf-orig/`（12-01 boot 日志实证路径+tokenizer 在）。payload 的 `load_real.py` 原生支持 nvfp4 量化 ckpt，GPU 上 dequant 直灌参数（生产验证路径）。兜底通道：实例内 modelscope 9.96MB/s（~33min） | §3 |
| V100 可行性 | **物理死路**：量化/bf16 两种来源最终都 dequant 成 fp16 参数 ~53GB > 32GB。V100-32GB 装不下，SDK 产线即使复活也无意义 | §3.3 显存账 |
| 8407 风控墙 | **今天仍在**：连免费 CPU 实例 `normalSchedule` 启动都被拦（今日 05:11 实测）。这是唯一硬阻塞，解除=用户网页端过一次滑块 | §4，今日实测 |
| smoke 状态 | **未点火（通道被风控墙挡着），但自动链已全部就绪**：`loom_vigil.py` 在 screen `loomvigil` 值守，墙一解除自动完成 上传→stage-A(GPU 路径验证)→stage-B(真实权重 3 步 loss)→收割日志 | §5 |

---

## 1. A800 程序化访问通道

### 1.1 结论：notebook 实例通道是唯一活路，且已生产验证

程序化控制面完整存在（`~/dageno-modelbench/aistudio/asclient.py`，全部端点实测过的运行代码，非推测）：

- **启停/切换**：`POST /studio/project/running`（scheduleName=`acoinCardA100Schedule` = A800 80GB）、`/studio/project/stop`——12-01/02 多次实测成功
- **命令执行**：Jupyter kernel websocket `execute_request`（`{baseUrl}api/kernels/{id}/channels`），shell/python 任意执行，生产期每日使用
- **文件传输**：内核 base64 分块写（`write_file_exec`）+ contents API 读，1MB 二进制精确往返验证过
- **后台进程**：`start_background_shell`（Popen + start_new_session + 日志文件）——ctrlgate 训练就是这么跑的

**最强证据是既有生产记录**：ctrlgate 在此通道完成 1450 步训练（gsm8k strict +4.0pp），engram 完成 1220 步。通道本身不是问题。

### 1.2 配额/计费口径

- 实例计费：A币（acoin）。12-01 实测 boot 前后余额 69112 不变（扣费在 boot 后异步或按小时结算，粒径 UNVERIFIED）；schedule 标注 5000/h（推测 5 A币/h → 余额理论上限数百小时，即便按 5000 点/h 也有 ~13.8h）。smoke 全程 ≤1.5h，远小于任一口径的余额
- **quota 复核需要在网页端**：`/studio/resource/user/summary` 的 `resourceWeekQuotaMap` 全为 0，但该 map 覆盖的是免费卡体系（DEV/V100/A100），A800 走 A币付费不受它约束（ctrlgate 时代每周配额同样耗尽但 A800 照跑）。**不确定性已用最小成本隔离：vigil 只在实例能 boot 成功后才消耗资源，boot 失败零成本**

### 1.3 SDK 产线复测（今日，确认死路）

```
$ aistudio submit job -n loom-probe-env -p . -c 'bash run.sh' \
    -e paddle3.0_py3.10 -d v100 -g 1 -pay coupon
response: {'errorCode': 500, 'errorMsg': '余额不足，请充值', ...}
{'error_code': 11003, 'error_msg': '创建产线参数校验请求失败: 余额不足，请充值', ...}
```

- `aistudio-sdk` 已是 pip 最新版 0.3.9（`pip index versions` 实测：最高 0.3.9，无更新版可升）
- 即使产线计费域有余额也救不了：env 枚举 paddle2.4–3.0（无 3.3.0）、device 只有 v100-32GB（显存装不下，见 §3.3）
- **死路终审，不再投入**

---

## 2. paddle 3.3.0 约束核实

payload 哪里需要 3.3.0：本机验证用的是 pip 装的 paddle 3.3.1（README 明记），runner 依赖 `paddle.nn.Layer` 实例属性 patch 语义 + fleet recompute + fp16 内核——3.0 与 3.3 的 API 兼容面未经测试，属于未验证风险，用户明确要求 3.3.0 是正确的保守决定。

**关键事实：不需要 pip 覆盖**。项目 10936391 的 notebook 镜像就是 paddle 3.3.0：

```
今日实测 GET /studio/project/detail:
  "projectEnvText": "python 3.10",
  "projectFraText": "PaddlePaddle 3.3.0",
  "paddleVersion": "3.3.0"
```

且 ctrlgate/engram 两代生产训练就在这个镜像上跑完——实例侧 `import paddle` 拿 3.3.0 是默认路径，零安装零外网依赖。SDK 产线的 paddle3.0 env 反而是给不出 3.3.0 的那条路，这进一步坐实产线不可用。

（次要风险备忘：本机 smoke 验证在 paddle **3.3.1**，实例是 **3.3.0**——同小版本系列，实例属性 patch 语义差异风险低但未实测。stage-A 的 tiny dry-run 就是为此设计的 first-touch 验证。）

---

## 3. 权重通道与显存账

### 3.1 权重已在实例上（最优解，零传输）

12-01 A800 boot 日志（`aistudio/a800_boot.log`）实证：

```
/home/aistudio/work/hf-orig/model-00001-of-00001.safetensors
/home/aistudio/work/hf-orig/tokenizer.json
```

`/home/aistudio/work` 是跨 reboot/规格切换的持久 overlay（ctrlgate/engram 两代训练依赖此事实且产物均成功回收）。权重在 12-02 之后无实例运行，无丢失理由；stage-B 脚本第一步就检查文件存在性，缺失时明确报错而非盲跑。

### 3.2 payload 原生支持量化 ckpt——19.5GB 即可，不需要 52.8GB bf16

读 `paddle-loom/load_real.py` 确认：

- `checkpoint_is_quantized()` 检测 nvfp4 量化 ckpt（`w13_weight` key 存在性）
- GPU 实例上走 `load_experts_gpu()`：量化张量 memmap → **GPU 上 dequant** → `paddle.assign` device-to-device 直灌参数，不经过 53GB host 内存 staging（ctrlgate/engram 生产路径）
- 数学已验证：dequant 对 bf16 ground-truth 平均相对误差 ~2e-3（nvfp4 固有噪声），gsm8k +4.0pp 的下游收益证明该噪声对训练无害

`run_loom_paddle.py` 的 `--checkpoint` 接受目录，自动回落 `model-00001-of-00001.safetensors` 文件名——直接指 `/home/aistudio/work/hf-orig` 即可。**结论：52.8GB bf16 上传问题不存在**（而且 hub 上传通道实测账户级限速 ~1MB/s，52.8GB 要 ~14 小时，本来就是劣化路径）。兜底通道（若实例盘意外丢失）：实例内 modelscope `thinkingmachines/Inkling-2-Mini` 公开可拉，实测 9.96MB/s ≈ 33min，今天复核该 repo `model-00001-of-00001.safetensors`（19,526,019,168 B）在线。

### 3.3 显存账——A800 是唯一可行机型

| 项 | fp16 占用 |
|---|---|
| backbone 参数（dequant 后） | **~53GB**（bf16 文件 52.8GB 同源数字） |
| loom 单臂 patch/optimizer（SparrowND 动量 + LoRA/bank 参数） | ~1-3GB |
| batch1×512 激活（fp16, 24 层 loop） | 数 GB |
| **合计** | **~56-60GB** |

- V100-32GB / bi-v150S-32GB：53GB 参数本身就装不下，**物理死路**，无 mmap/offload 捷径——`load_real.py` 是逐 tensor 流式加载但终点是全部参数驻留显存做前向，反向训练无 offload 实现（实现成本约半天以上且吞吐不可接受，不在授权范围）
- A800-80GB：~20GB headroom，ctrlgate bs1/engram 已实证可行
- **注意 GPU 时间窗冲突**：ctrlgate guardian（screen `a800guardian`）也在等这堵墙倒下，倒下后它会自动 boot 实例并恢复 ctrlgate v2 训练（本地桥进度 step1550/3000）。ctrlgate 训练本身占着一份 fp16 backbone（~53GB+），与 loom smoke 互斥。vigil 的处理：stage-A（tiny 模型）随时可跑；stage-B 只在 `nvidia-smi` 显示 >62GB 空闲时发射（即 ctrlgate 完成或尚未启动的窗口）

---

## 4. 唯一硬阻塞：8407 人机验证风控墙

今日 05:11 实测（免费 CPU 实例，零成本探测）：

```
POST /studio/project/running (scheduleName=normalSchedule)
→ errorCode=8407 您的账号存在安全风险, 请在完成人机验证之后继续操作。
```

- 12-03 起持续至今，连免费 CPU 都拦；`/studio/project/cluster/allList` 同样被拦
- 只读端点（project detail / user info / resource summary）不受影响，cookie 本身没过期——是账号风控状态，不是凭证问题
- 历史上有过自然消失（12-01 凌晨）的先例，但不可依赖
- **解除条件：用户在 https://aistudio.baidu.com/project/edit/10936391 网页端手动过一次滑块验证**。CLI/API 无法代过——这不是技术问题

---

## 5. 自动链（已部署，墙倒自动点火）

`screen loomvigil`（PID 会话今日 05:19 启动，已复测确认 wall 状态并在轮询）：

```
~/dageno-modelbench/loom-smoke/loom_vigil.py   — 15min 轮询，状态机持久化在 state.json
~/dageno-modelbench/loom-smoke/pkg/            — 待上传 payload（paddle-loom 六文件 + 两个远程脚本）
```

状态机：

```
wait-wall        → 探测 /studio/project/running 是否还被 8407 拦
wait-ready       → 墙倒后等 notebook baseUrl 就绪
upload           → 内核 base64 通道上传 payload + train_texts.jsonl（5.3MB，~2min）
stageA-run       → tiny dry-run（GPU 路径/patch 语义/selftest 门禁 first-touch 验证，几分钟）
stageB-waitgpu   → 等 nvidia-smi 空闲 >62GB（避开 ctrlgate 占用）
stageB-run       → 真实 ckpt，arm=base，3 步，batchsize 1，seq512，fp16
done             → 收割 stageA.log / stageB.log / loom_base.pdparams 到本地 loom-smoke/
```

判别标准（stage-B 的 loss 行，parser 兼容格式）：

```
step 0: loss X.XXXX |g|max Y.ZZZZ     ← 期望 ~5.7（与 torch v6 lane step-0 逐位一致是本实验的跨 lane 一致性证据）
step 1: loss ...
step 2: loss ...
```

预计端到端时长：boot（~2min）→ 上传（~3min）→ stage-A（~5min）→ 加载+dequant（GPU dequant，生产实测 ~10min 量级）→ 3 步训练（分钟级）→ 收割。**GPU 空闲窗口内总计 ~30-40min，A币消耗 ≤1h 当量**。

纪律：vigil 从不 stop 实例、从不 kill 他人进程；stage-B 抢不到窗口就持续等待并在日志里说明。

---

## 6. 用户还需要做什么（按依赖序，只有第 1 步是硬性的）

1. **过一次滑块**：打开 https://aistudio.baidu.com/project/edit/10936391 ，若弹人机验证就完成它；顺手点一次"启动"任意环境确认不再弹验证，然后可以不管——`loomvigil` 15 分钟内自动接管全程
2. （可选，决定 GPU 时序）ctrlgate v2 还差 1450 步（本地桥 step1550/3000，bs1 约 5-6h）。墙倒后 `a800guardian` 会先抢 GPU 续训 ctrlgate。若想让 loom smoke 先跑（40min 出结果），在网页过完滑块后跟我说一声，我可以在 guardian 之前手动点燃 loom smoke；否则默认顺序是 ctrlgate 先跑、loom 排在其完成或间隙窗口
3. smoke 出结果后决定正式 loom v6 六臂训练（250 步/臂 × 6，单臂 bs1 估 ~2-3h，总计需分段并开 resume，属于后续任务）

## 7. 证据文件清单

- 本报告：`strata-fork/docs/inkling-optimization/research/baidu-a800-channel-report.md`
- 值守脚本：`~/dageno-modelbench/loom-smoke/loom_vigil.py`（日志 `loom_vigil.log`）
- smoke payload：`~/dageno-modelbench/loom-smoke/pkg/`（与 `paddle-loom/` 同源副本 + `loom_smoke_a/b.remote.sh`）
- 收割产物（墙倒后自动生成）：`~/dageno-modelbench/loom-smoke/stageA.log`、`stageB.log`、`loom_base.pdparams`
- 历史事实源：`aistudio/API-NOTES.md`、`A800-PLAN.md`、`PADDLE-A800-LOG.md`、`baidu-lane/REPORT.md`、本目录 `baidu-aistudio-pipeline-notes.md` / `baidu-lane-report.md`

未动的边界：strata-fork git 无 commit/push；未触碰任何现有 screen 会话与 /tmp/eval_dropdir；未在本机跑 GPU 任务；无任何含 secret 的文件上传。
