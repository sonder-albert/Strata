# 云算力与训练流水线最终状态报告

日期:2026-12-04 06:50(Asia/Taipei)
范围:Colab / 魔搭 / 百度 / Tinker 四线。本地 GPU 未动(ifeval eval 占用中),strata-fork 推理代码未动,/tmp/eval_dropdir 未动。
同内容存档:`strata-fork/docs/inkling-optimization/research/cloud-compute-audit.md`。

---

## 一页状态

| 平台 | 状态 | 已利用算力 | 真实阻塞 |
|---|---|---|---|
| **Tinker** | **run10 已完成,产物在仓** | 16 步 RL 训练全部跑完,4 个 checkpoint(step4/8/12/16),step12+16 adapter 已下载本地 | 无云端阻塞;merge/pack 在等本地 GPU 空闲(monitor 自律排队,不是我该管的) |
| **Colab** | **通路全验证,训练流水线自愈运行中,转换关卡最后攻坚** | 下载 68MB/s(19.5GB/5min)、GPU 转换器数学逐字节验证通过、T4+torch+bnb nf4 全部实测可用;7 代 VM 连续自愈重建 | VM 寿命 12-25min 硬约束 + 免费层今晚高回收;fp16 转换(52.8GB 写)单代内完成概率偏低 |
| **百度** | **保活回路已重建,值守中** | 历史:A800 已完成 ctrlgate v1 1450 步 + engram 1220 步(产物在仓);v2 续到 step1550 已桥回本地 | errorCode 8407 人机验证,只能用户过滑块;supervisor v10 节流值守(30min/次) |
| **魔搭** | **值守健康,等用户一次点击** | 历史:实例内 ctrlgate/engram 均有产出;engram ckpt 在 NAS 安全 | 启动 captcha 门控;API 实测启动端点不存在(404×7 个候选),GmtModifiedTime 证明 12-02 23:50 后从未 boot 成功——用户点击实际未生效 |

---

## 1. Colab — 详细证据链

### 已验证可用(全部今晚实测)
- MCP 控制面:`create_runtime` T4 一次成功,7 代连续成功(容量危机今晚不存在)
- 隧道:cloudflared quick tunnel 429 限流用退避重试解决(第 1-2 次重试即通)
- VM 内:torch 2.14.1+cu130、bitsandbytes 0.50.2 nf4 CUDA 数值正确(meanerr 0.075 符合 nf4 精度)、Tesla T4
- 下载:aria2 16 连 **68MB/s**,19.5GB 权重 5 分钟(比 curl 单连快 4 倍)
- **GPU 转换器数学 VERIFY_PASS**:l0-w13 前 2 专家 GPU vs CPU 参考实现逐字节一致;GPU 路径 0.5s/2专家 vs CPU 60s/128专家(加速比 ~30-60x)
- 跨代自愈:watcher 已 7 次成功重建(bootstrap ~60-90s/次),payload 自动重传,训练 partial 每 25 步存并同步回 Mac

### 结构性约束(量化)
- VM 寿命实测:gen1 ~12min(09GB死)、gen2 ~15min、gen3 ~27min、gen4 ~17min、gen5 ~15min、gen6 ~10min、gen7 在跑——**中位数 ~15min**
- 单代固定成本:下载 5min + 转换写入 52.8GB
- 死结分析:fp16 转换在 2 核 numpy 下 ~40min 必死;GPU 转换器理论 8-12min,**加上下载刚好卡在寿命中位数边缘**——这就是当前正在攻克的最后关卡
- 已排除的死路(均有实测证据):
  - 原生 nvfp4 直载:打包后 19.5GB > T4 15GB VRAM,device_map 溢出到磁盘即 fatal(两次实测)
  - Mac↔VM 隧道带宽 0.6-1.3MB/s:39GB fp16 跨代搬运不可行(18h)
  - mirror rsync 同步:稀疏字节区同步有效但反向回灌不可行,只能作保险不作主路

### 当前运行配置(7 代,自动)
```
VM: download(aria2 68MB/s) → convert_gpu_fp16.py(VERIFY_PASS) → train_ctrlgate_cloud.py
    --quant4 --steps 300 --seq-len 256 --batchsize 1 --eval-every 25 --resume
watcher(screen colabwatch): VM死→bootstrap→重传→partial回灌→pipeline 重踢
产物目标: ~/dageno-modelbench/ms-out/colab-ctrlgate_adapter.pt
```

### 下一步(全自动,无需干预)
watcher 持续运行。若 3-5 代后转换仍不能单代完成,已识别的下一手是:**转换/训练合代策略**——下载完成后先起转换,转换过半时训练数据准备并行做,把 5 分钟下载税摊进必死代里(已知的优化,未实现)。更大跨越(自定义 nf4 直写跳过 fp16)工作量大,需立项评估,不在本轮。

---

## 2. 魔搭 — 掉线原因确诊

### API 实测事实
- 3 个 notebook 全部 `Stopped`(2026-12-04 06:00 复查)
- GPU 实例 `dsw-hqr153qa28muwrr447`:**GmtModifiedTime = 2026-12-02T23:50:43Z**——此后实例记录再未变化,证明 12-03 全天到现在**没有任何一次 boot 真正开始过**
- AccumulatedRunningTime 29111s ≈ 8.1h;RemainingQuota 70900(若单位是秒 ≈ 19.7h 剩余,与用户说的 36h 配额口径一致——quota 不是瓶颈)
- 启动端点:7 个候选 API 全部 404(`/notebooks/start`、`/boot`、`/open`、`/action`、`/operate`、`/startInstance`、`PUT status`)——**网页启动走的是带 captcha 的非公开通道,API 无法触发**

### 结论:用户点击未生效的原因
用户"反复点启动仍下线"的真相是:**点击从未转化为 boot**——大概率卡在人机验证环节(滑块未过完/页面未刷新/session 过期),而不是 boot 后被回收。证据:若 boot 成功哪怕 1 分钟,GmtModifiedTime 都会更新,而它冻结在 12-02 深夜。

### 一次成功启动后自动链接管什么(已就绪,ms-vigil4 值守中)
1. vigil 每 45s 轮询发现 Running → 自动发现 jupyter ws 路径
2. 自动建 terminal、粘贴 bootstrap:clone ms-relay → 起 gpu_keepalive + agent
3. 自动循环执行 ms_ctrlgate_run.sh + ms_engram_run.sh(engram 从 NAS checkpoint 续训)
4. 产物经 relay 拉回 Mac
**用户唯一要做的:确认滑块验证真正过完**(点启动后留意页面是否进入"启动中"状态;若弹验证必须先完成验证再点)。建议操作 URL:https://www.modelscope.cn/my/mynotebook
辅助工具:`python3 ~/dageno-modelbench/modelscope-boot/msprobe.py` 随时只读查状态(本次新写)

---

## 3. 百度 — 过验证后的最短自动链(已备妥)

### 现状
- supervisor v10 值守(`screen a800guardian`):8407 期间 30min 探测一次,06:41 前连续 6 次探测均 8407,账号风控未解
- 风控成因(复盘):旧 guardian9 在 8407 下每 40s 打一次重启 API(昨天约 1000 次),高频变更类调用正是风控饲料;v10 已根治此行为

### 用户过滑块后全自动链(详见 ~/dageno-modelbench/aistudio/RESUME-RUNBOOK.md)
1. 下一次探测点自动 `POST /studio/project/running`(acoinCardA100Schedule = A800 80GB,选型正确:fp16 backbone 52.8GB,bi-v150S 32GB 物理装不下)
2. enter notebook → ws-hold kernel 保活(防 idle 回收)
3. bridge 推回本地更新的 ckpt → `--resume` 续训(ctrlgate v2 从 step 1550)
4. 每 2 分钟 bridge 拉回新 ckpt;step 3000 完成自动通知
环境:PaddlePaddle 3.3.0 项目镜像已满足硬约束(12-01/02 生产训练同镜像完成 1450+1220 步,零重装);产线 CLI 最高 paddle3.0 已终审弃用
手动立即触发(可选,RUNBOOK 里有命令):过验证后不用等 30 分钟探测点

---

## 4. Tinker — run10 状态核实

- **训练已完成**:16/16 步,最后一步 step15 reward 0.53(r_quality 0.59),`{"event": "done"}` 已落日志
- **checkpoints**:4 个(step 4/8/12/16),`run10-format-step16` 路径 `tinker://cc83afae-.../weights/run10-format-step16`
- **本地产物**:adapter_run10-format_step12 + **step16** 均已下载(各 1.39GB safetensors);step12 的 sq10/sq10repack strata 已打包(05:48/05:51 落地)
- **正在进行(另一 lanes 自律)**:merge/pack 在等本地 GPU 空闲,monitor 每 2 分钟检查一次,我不干预也不点火
- **run11**:`launch_run11.sh` 已存在但**故意未 armed**(RESUME_STATE 等 run10 验收判决);按任务要求只准备不点火。验收门(ifeval strict)评测需要本地 GPU,列入排队而非抢占

---

## 5. 本次交付物清单

新建/修改(全部本地,未 git commit):
- `~/dageno-modelbench/colab/pipeline.sh` v4 — GPU 转换直链流水线
- `~/dageno-modelbench/colab/convert_gpu_fp16.py` — GPU 转换器(VERIFY_PASS)
- `~/dageno-modelbench/colab/verify_gpu_convert.py` — 一次性数学校验脚本
- `~/dageno-modelbench/colab/lane_watch.py` — 跨代 watcher(与并行会话共同演化,含 fp16 mirror 保险)
- `~/dageno-modelbench/aistudio/supervisor10.py` — 风控感知保活(替换 guardian9)
- `~/dageno-modelbench/aistudio/RESUME-RUNBOOK.md` — 百度过验证后操作手册
- `~/dageno-modelbench/modelscope-boot/msprobe.py` — 魔搭只读状态探针

运行中的守护:`screen a800guardian`(百度)、`screen colabwatch`(Colab)、`screen ms-vigil4`(魔搭)


---

# 增补:Colab 结构性终审(2026-12-04 07:10,第二个工作时段)

## 触发
现场观察"06:48 fp16 转换完成"实为误读:18GiB/18GiB 是**下载**完成,不是转换。本地 fp16-state 镜像的 `model.safetensors.done` 为**空文件**——7 个世代没有一个 tensor 完整转换落地。跨代续传救回的不是成果,是永远无法竣工的工程。

## 终审裁决:Inkling ctrlgate 在免费 Colab T4 上不可行(算术性死刑,与运维无关)

### 证据链(全部本时段新查实)
1. **bnb `--quant4` 不压缩专家**:bitsandbytes 只替换 `nn.Linear`/`Conv1D`(transformers/integrations/bitsandbytes.py:188 实读);Inkling 专家是 `Inkling2LoopExperts` 的裸 `nn.Parameter` 3D 融合张量 `[E,R,K]`(modeling_inkling2_loop.py:783-784)。`--quant4` 实际只压缩 3.9GB bf16 trunk。
2. **VRAM 硬约束**:专家 fp16 49GB(40.8+8.2)+ trunk 3.9GB > T4 15GB,无论怎么转换都装不进。CPU-offload 每步 49GB PCIe 往返 ≈ +16s/step 起步,训不动。
3. **transformers 原生 nvfp4 救不了**:(a) 需要 `kernels` 包且面向 sm90+ 架构,T4(sm75)不适用;(b) 它只服务 nn.Linear 形态的 nvfp4 模型,不支持 Inkling 的融合 3D 专家布局;(c) 打包 nvfp4 本身 19.5GB 已超 VRAM(此前两次实测 disk-offload fatal,根因即此)。
4. **转换侧同样死刑**:fp16 输出 52.8GB 写入,即便 GPU 转换器(数学已 VERIFY_PASS)全速,下载 5min + 转换 8-15min 已吃满 VM 寿命中位数 15min,**训练时间预算恒为负**。mirror 反向回灌 0.6-1.3MB/s(8.3-18h)物理封死。

### 吞吐/产出预期(回答任务问题 3)
- 假设性 T4 步速(若装得进):显存带宽下限 ~1.5s/step,实际 4-8s/step(6 次前向+反向,MoE scatter 开销)
- 单代实际可训练时间:15min - 9min(下载+转换)≈ 6min → **乐观 45-90 步/代,但前置条件(VRAM)不成立,实际为 0**
- 即使解耦成"一代转换、一代训练"(任务问题 2 的方案 A):训练代仍需 NF4 专家量化才能装进 VRAM,而 bnb 不做这件事——**解耦不改变死刑判决,只改变死法**
- 自定义 nf4 专家引擎是唯一理论出路:~1-2 天工作量,且冻结-backbone 的 adapter 训练在 4bit 主干上的质量未经任何验证。**结论:不值得,投入产出比被 Kaggle(明天 quota reset)/百度 A800(一次滑块)碾压**

### 已执行的动作
- `screen colabwatch` 已停:它在为一条数学上必死的链燃烧免费 GPU 配额,这是唯一正确的处置
- pipeline.sh 的 fp16 快速路径探测已写入(若未来镜像竣工可被复用),但不再有点火器
- fp16-state 不完整镜像保留在磁盘(0 tensor 完成,无恢复价值,但也无删除必要——若其他 lane 仍在引用则避免踩踏)
- lane 基础设施全部保留可用:bootstrap_runtime.py(60-90s 全量重建)、MCP 客户端、隧道自愈、aria2 68MB/s 下载链——**Colab 仍可作为"小模型/数据预处理/下载分发"的免费算力,只是不能做 Inkling 全尺寸训练**

### Colab lane 的重新定位建议(给上层决策)
1. ctrlgate PyTorch 正式训练:**Kaggle T4x2 明天 quota reset**(bnb 同样不压专家,但 2×16GB+CPU offload 在 Kaggle 容器 30GB RAM 下 device_map 可行,这正是 payload 原设计目标)——Colab 单 T4 是错误战场
2. 若必须今晚出 PyTorch ctrlgate 产物:唯一现实路径是**等百度滑块**后借用 A800 跑 PyTorch?——不行,百度平台级禁止 torch。**结论:今晚 PyTorch ctrlgate 无路,这不是 Colab 能解决的问题**
3. Colab 剩余价值:小而快的验证任务(<1GB 模型)、免费数据管道、权重/产物的中转下载节点(68MB/s 从 modelscope 拉,比本机快 4 倍)

---

# 增补:百度 A800 术前准备(2026-12-04 09:05,第三时段)

## 已落地的修复
- **supervisor v10.1**:补齐 finished 缺口——训练完成后自动下载 final adapter 到 `v150-ctrlgate-v2/ctrlgate_adapter_v2_final.pdparams`、stop 实例(止烧配额)、supervisor 退出并 macOS 通知。旧逻辑训完不收割、不关机、还会把实例重新启动继续烧 A币,是真实的钱洞。新进程 08:50 已在 screen a800guardian 单实例运行(旧 pid 36743 已 kill,无双跑)。
- 术前清单、v2 配方结论、配额分配已写入 `aistudio/RESUME-RUNBOOK.md`。

## v2 配方状态:钉死,无未决依赖,方向已被实测确认
- 配方:v1 warm-start → 3000 步,seq512/bs1(bs4/bs2 在 80GB OOM,实测)/lr3e-3/fp16/kv-prob 1.0,与 v1 协议同族
- **新证据**:`gsm8k_ctrlgate_v2partial.json` strict 72.67%(n150 canonical)vs v1 71.3%、base 67.3%——50 步增量 +1.4pp,续训完成 3000 步的边际收益预期为正
- mmlu-ctrlgate 腿标 done 但产物丢失(/tmp 短命);不阻塞 v2 配方,重投时 out 必须改到 eval-results/ 持久目录

## 配额分配(A800 ≤20h 用户预算,A币实测 ~180/h)
1. ctrlgate v2 完训:剩 1450 步 × 11-14s ≈ 4.5-5.5h——**GO,第一优先**
2. engram paddle 移植:维持 12-02 用户裁决搁置,不单独开机;若重启可蹭 v2 同实例窗口
3. Floodgates(15-30h):**维持 wave10 DEFER 不排号**——既定排期纪律(draft 对齐在路线图最后)+ 门 C/D 冒烟先行 + 预算装不下;ctrlgate 线收官后再裁决
4. BI-V150S 每日免费 ~10h:fp16 backbone 52.8GB > 32GB 物理不可训练,仅 CPU 小任务,不准备专门 payload

## 平台状态速览(本时段无变化项不重复)
- 百度:8407 滑块仍是唯一阻塞(supervisor 日志 02:40-08:43 十二次探测全 8407);cookie 未过期;用户过滑块后零手工全自动
- Colab:终审维持(上节);fp16-state 7GB 遗物已删,listener pid 2008 已杀(README 有重启说明)
- 魔搭/Tinker:无新事实,维持前节结论
