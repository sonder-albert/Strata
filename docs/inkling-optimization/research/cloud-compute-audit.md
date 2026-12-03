# 云算力平台训练通路审计报告

日期:2026-12-04(Asia/Taipei)  
范围:ModelScope 魔搭 / 百度 AI Studio / Colab 三条训练 lane 的通路审计与恢复。本机 GPU 未动(被 ifeval eval 占用),Kaggle 未动(quota 12-05 reset),Tinker 不在本报告范围。

---

## 一页结论

| 平台 | 状态 | 一句话 |
|---|---|---|
| **Colab** | **可用,训练流水线运行中** | T4 runtime 已建、SSH 隧道已通、ctrlgate 训练流水线(下载→fp16转换→NF4训练)已在 VM 上后台运行,watcher 自愈 |
| **百度 AI Studio** | **阻塞(账号风控),保活回路已重建** | 实例down + errorCode 8407 人机验证,只能用户过一次滑块;旧 guardian9 每40秒打一次重启API是在喂风控,已kill并替换为节流版 supervisor v10 |
| **ModelScope 魔搭** | **阻塞(启动被人机验证门控)** | 实例 Stopped(API 实测,与用户"我已启动"不一致);启动端点网页 captcha 门控,无 API 通路;ms-vigil4 在正确值守,点启动后全自动 |

**用户需要手动做的事(共两件,每件约30秒):**
1. 百度:打开 https://aistudio.baidu.com/project/edit/10936391 过一次滑块人机验证(之后 supervisor 自动重启实例、续训 ctrlgate v2 从 step 1550  checkpoint 恢复)
2. 魔搭:打开 https://www.modelscope.cn/my/mynotebook 点一次"启动"(之后 ms-vigil4 自动建立通道、跑 ctrlgate+engram)

---

## 1. Colab — 可用,流水线已实际跑起来

### 通路状态(全部 2026-12-04 实测)
- **MCP 控制面(API)可用**:`colaboratory.googleapis.com/mcp`,gcloud ADC token + `x-goog-user-project: colab-train-canhun`,经 Clash 代理 127.0.0.1:7897。`create_runtime` (VARIANT_GPU/T4/SHAPE_STANDARD) 一次成功:`runtimes/r-c3d394d0-54a8-4754-86f8-bb36b36e24bc`。**之前的"T4容量危机"今夜不存在。**
- **SSH 数据面可用**:VM 内 sshd(127.0.0.1:2222)+ cloudflared quick tunnel。`ssh colab` 免密直连成功,Tesla T4 在线,torch 2.14.1+cu130 且 `cuda.is_available()=True`。
- **训练流水线已提交并在跑**(02:35 起,UTC 18:35):
  1. 19.5GB nvfp4 权重从 `modelscope.cn/models/thinkingmachines/Inkling-2-Mini` 直接下载(**15-23MB/s 实测**,Colab 出口直连 ModelScope 无墙)——这是本次审计的关键发现:Colab 可以白嫖 ModelScope 的模型分发,不需要魔搭实例活着
  2. `convert_stream_fp16.py` 流式转 fp16(逐 tensor .done sidecar,可断点续)
  3. `train_ctrlgate_cloud.py --quant4`(NF4 量化加载,T4 16GB 可装),300 步 seq256 batch1
  4. 产物 `/tmp/dl/out/ctrlgate_adapter.pt` 完成后由 watcher 自动 scp 回 `~/dageno-modelbench/ms-out/colab-ctrlgate_adapter.pt`
- **自愈回路**:`screen -r colabwatch`(`colab/lane_watch.py`)——VM 死亡自动重跑 bootstrap(重建 runtime+隧道)、重传 payload、重踢流水线,全部幂等。

### 关键命令
```
python3 ~/dageno-modelbench/colab/bootstrap_runtime.py   # 一条命令全量重建(runtime+sshd+隧道+验证)
python3 ~/dageno-modelbench/colab/mcp.py list            # 列 runtime
ssh colab 'tail -5 /tmp/dl/train.log'                    # 看训练
ssh colab 'tail -3 /tmp/dl/pipeline.log'                 # 看流水线阶段
```

### 阻塞点(已解决,留档)
- cloudflared quick tunnel 429 限流(12-02 起反复失败的根因):免费隧道按出口 IP 配额,Colab VM 出口被限。**解法:带退避重试(5次×20s),今晚第1次重试即恢复**;若再遇持久 429,备选 localhost.run 反向 SSH(已在重试脚本里实现但未启用)。
- 卡死的 scp(pid 33927):已在审计前自行退出,确认无残留;它卡死的原因是旧隧道 VM 已死。现 scp 走新隧道全部秒级完成。

### 风险/边界
- T4 VM 几小时会被回收;转化+训练全程可断点续,watcher 跨代恢复,但**长训练建议保持 300 步小规模定位**(smoke/适配器性质)。全量 fp16 转换 ~40 分钟,是每次新 VM 的固定成本。
- 免费层 GPU 可用性波动,今晚正常不代表每天正常;watcher 对"create_runtime 容量不足"只能退避重试。

---

## 2. 百度 AI Studio — 阻塞(风控),保活回路已重建

### 通路状态
- **cookie 控制面可用**:`/studio/project/detail` GET 实测 errorCode=0(鉴权没过期),实例状态 `running=false`。
- **重启/启动被风控**:`POST /studio/project/running` 实测 **errorCode=8407「您的账号存在安全风险,请在完成人机验证之后继续操作」**——免费 CPU normalSchedule 同样被拦。这不是鉴权过期、不是参数错误、不是 API 变更,是账号级人机验证门控。
- **产线 CLI(`aistudio submit`)终审死亡**(12-04 02:31 复测):coupon 计费 → `errorCode 500 余额不足,请充值`(11003)。产线计费账户与 notebook 免费额度是**两个不互通的账户**,且产线环境最高只有 paddle3.0/v100,**不满足 PaddlePaddle 3.3.0 硬约束**。这条线无论余额如何都不该再投入。

### guardian9 重启失败根因(leader 问题的直接回答)
1. **不是鉴权过期**:同一会话的 GET detail 一直成功;**不是参数错误**:同一 payload 在 12-03 22:0x 曾多次返回「成功」;**是 8407 风控**。
2. **guardian9 是风控的饲料**:v9 在 8407 下仍每 ~40 秒打一次重启 API(guardian.log 里 01:12→02:35 连续 Traceback)。它文件里虽有 backoff 逻辑,但依赖 `'8407' in full` 匹配——而子进程 stderr 被截断打印,检测路径脆弱,且状态全在内存。07:00-13:26 已打约 1000 次失败重启,**账号风控很大程度是 guardian 自己喂出来的**。不打 API 才是解除风控的最快路径。
3. 日志空洞(02:35 后无输出)是 v9 后期 backoff sleep 生效的表现,不是进程死了。

### 已执行的修复
- kill 旧 guardian9(pid 96734),`screen -dmS a800guardian` 起 **supervisor10.py**:
  - 8407 状态下重启探测**节流到 30 分钟一次**,状态持久化在 `supervisor-state.json`(进程重启不丢)
  - 非 8407 失败走指数退避 2→4→…→30 分钟
  - 每个 captcha 周期只发**一次** macOS 通知,不再反复弹窗
  - 实例恢复后自动:enter notebook → ws-hold 保活 → bridge 推回最新 ckpt → `--resume` 续训
- 02:40 首轮探测确认仍是 8407,已进入节流值守。

### 实例类型确认
- `acoinCardA100Schedule` = **Tesla A800 80GB**(allList snapshot 实证:displayName "A800 80GB",12C/96GB)。选择**正确**:fp16 backbone 52.8GB + 激活,bi-v150S 32GB 物理装不下(除非实现 lazy-dequant,约半天工作量,未做)。
- bi-v150S 免费 10h/天只能用于小于 32GB 的任务或 CPU 预处理(bf16 转换、数据准备)。
- ctrlgate v2 进度:step **1550/3000** checkpoint 已桥接回本地 `~/dageno-modelbench/v150-ctrlgate-v2/bridge/ckpt.s1550`;engram v1(step 1220, loss 5.61)与 ctrlgate v1 adapter 已在 `aistudio/artifacts/`。实例 overlay 再丢也不致命。

### 阻塞点与下一步
- **唯一阻塞:用户在网页过一次滑块**。之后一切自动。风控解除时间不可控(几小时到一天,期间不再被打会更快)。
- PaddlePaddle 3.3.0 硬约束:notebook 项目镜像已是 paddle 3.3.0(项目级配置),产线 CLI 最高 3.0 —— 进一步确认产线路线不可行,训练只能走 notebook 实例内执行(现状即是)。

---

## 3. ModelScope 魔搭 — 阻塞(启动 captcha 门控)

### 通路状态
- **API 状态查询可用**:`GET /api/v1/notebooks/all?Channel=dsw`(Chrome cookie 解密通道)实测返回 3 个 notebook,全部 **Stopped**——包括历史实例 `dsw-hqr153qa28muwrr447`。**用户记忆的"已启动"与云端实际状态不符**(可能启动后又被自动停止,或启动的是另一个已 rotation 的实例)。
- **启动端点无 API 通路**:`POST /api/v1/notebooks/{id}/start` 与 `POST /api/v1/notebooks/start` 均 404——网页控制台的启动走的是另一套带 captcha 的端点,逆向成本不值(vigil 之前的结论复核无误)。
- **保活机制已经在正确位置**:`screen ms-vigil4`(modelscope-boot/vigil.py)持续值守:一旦实例变 Running,自动发现 jupyter ws 路径 → 建 terminal → 粘贴 bootstrap → ms-relay 通道 → ctrlgate+engram 续训(engram checkpoint 在 NAS `/mnt/workspace`,不丢)。12-03 全天的日志证明它工作正常,缺的只是那一次手动点击。
- cookie 401 插曲已自愈(12-03 08:34 重启解密后恢复,当前 API 调用 200)。

### 阻塞点与下一步
- **唯一阻塞:用户到 https://www.modelscope.cn/my/mynotebook 点一次"启动"**。验证码每次启动都要人过,无法自动化。
- 36h 配额注意:实例空闲会被自动停止回收,所以"点了启动就忘"会浪费配额——建议用户在准备盯训练的时间段点。
- 备选(未启用):Twinkle TaaS(serverless 训练 API,记忆索引里有未经用户验证的线索,endpoint `https://www.modelscope.cn/twinkle`,Tinker-client 兼容)。**本轮未实测**;若 notebook 实例线持续不稳定,值得花 30 分钟用最小 LoRA job 探一次。

---

## 4. 跨平台横向结论

1. **训练算力的实际分布应该是**:Colab T4 跑小规模 smoke/适配器(PyTorch 原生,已在跑)→ 百度 A800 跑 Paddle 生产训练(等滑块)→ 魔搭 24GB 跑 ctrlgate/engram 续训(等点击)。三条 lane 的产物互为备份,任何一条活了都能出 ctrlgate adapter。
2. **模型权重分发不依赖任何实例存活**:ModelScope CDN 公网直链 15-23MB/s(Colab 实测),任何新 VM 20 分钟可重建训练环境。这条事实降低了魔搭实例 NAS 的战略价值(NAS 上真正不可替代的只有 engram 训练 checkpoint)。
3. **风控是养出来的**:两个平台的人机验证都被高频自动重试加重。所有保活回路的通用纪律——状态探测可以勤,**变更类 API(启动/重启)在失败后必须指数退避且持久化状态**。

## 5. 本次创建/修改的本地文件

- `~/dageno-modelbench/aistudio/supervisor10.py` — 风控感知 supervisor(新)
- `~/dageno-modelbench/aistudio/supervisor.log` / `supervisor-state.json` — 运行状态
- `~/dageno-modelbench/colab/lane_watch.py` + `colab_lane.log` — Colab 跨代 watcher(新)
- `~/dageno-modelbench/colab/ssh_endpoint.txt` 未更新(隧道 host 写在 `~/.ssh/config` 的 Host colab 块;当前 `shadow-near-phil-tenant.trycloudflare.com`)
- 云端:Colab VM `r-c3d394d0` 上的 `/tmp/dl/`(pipeline.sh/权重/转换/训练);百度/魔搭无变更(均被门控)

未做:git commit(按任务约束)。
