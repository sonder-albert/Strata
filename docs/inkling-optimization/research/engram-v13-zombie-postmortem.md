# engram fp16 v13 死亡验尸：12h cap 空转，零训练步，零产物（2026-12-13 13:10）

原始证据：`kaggle-out/inkling-engram-graft/`（kernel.log 6225B，输出包 30 文件全是 payload 源码回显，无任何 adapter blob）

## 事实链（全部实测）

1. kernel 12-12 16:28 UTC 点火（v13 fp16-split），env probe 正常，T4 到位。
2. 启动序列健康：checkpoint dataset 挂载拷贝 1.5min、fp16 16 张 zstd 表解压 155s 完成、
   build_train_data 写出 4000 条训练文本（2400 fineweb + 1200 openr1 + 400 openmathinstruct）。
3. **日志在 t=314s（点火后 5 分钟）永久停止**——最后一行是 datasets parquet 生成器
   清理异常 `AttributeError: 'NoneType' object has no attribute 'ArrowInvalid'`（stderr）。
   此后 12 小时无任何 stdout/stderr。
4. kernel 状态一直保持 running 直到 ~12-13 04:30 UTC 被 cancelAcknowledged——
   墙钟正好 12h，**死因是 12h session cap**，不是配额墙（配额 21600s 在 10:31 台北
   就先撞穿了，平台未即时强杀，又宽限了 ~2h）。
5. **零训练证据**：没有 hit-rate 验证行、没有 step 0 loss、没有任何 checkpoint 保存记录；
   输出包无 engram_adapter blob（save 在每 50 步，若训练真开始 12h 至少应有数十个保存点）。
   结论：训练从未进入第一步，或者进入后立刻死亡——两种情形产物均为零。
6. 配额代价：本周 timeUsed 终值 28605s（上限 21600s）。v13 单 kernel 墙钟 12h 占其中
   最大单份；**约 7-9h 配额烧在了一个从未训练一步的僵尸进程上**。

## 死因分析（置信度分层）

- [实测] 日志流在 t=314s 死亡。parquet AttributeError 是 datasets 库生成器清理路径的
  已知噪声型 bug，本身通常不致命——但它是日志里最后一个生命迹象。
- [推断-高置信] 主进程在数据构建收尾或模型装载早期死亡/死锁，kernel wrapper 未检测到
  子进程死亡（或 stdout pipe 断裂导致 wrapper 本身挂起），Kaggle 侧只看到"进程还在"
  于是跑到 12h cap。**僵尸 kernel 是本事故的核心形态**。
- [推断] hit-rate 门、权重装载、表加载任一环节崩溃都可能产生同一形态；无法进一步
  定位，因为没有任何后续输出。**这正是事故最不可接受的部分：12h 盲飞。**

## 影响与判决

1. **engram-graft Kaggle lane 本周关闭**：零产物、不可 resume（无 checkpoint），
   v13 全部投入沉没。engram 线下一次尝试按 stepattrib 裁决必须去 bf16 原生卡
   （魔搭 V100/百度 A800），T4 训练时代以零产出收场。
2. **depthkv v8 残留疑点判别证据丢失**：原计划用 engram 同 loader 家族的 hit-rate
   表现判别 v8 的 0.297 是否含真实映射缺陷——此证据已不存在，该疑点重新开放，
   判别权移交 12-19 后的 hfcapture/codec probe（同 loader 的 forward-only 验证路径）。
3. 12-19 配额周点火序不变：hfcapture 1h → codec probe 2h，均 forward-only、
   短时长、早期验证门——本事故形态（长时间盲飞）在它们身上结构性不可能。

## 工程教训（进 SKILL）

- **僵尸 kernel 是真实事故形态**：子进程死亡但 kernel wrapper 存活时，平台侧 status
  永远 running，watcher 的终态监听毫无意义。今后所有训练 kernel 必须：
  (a) 每 10-15min 向 /kaggle/working 写一个 progress marker 文件（step+timestamp），
      harvest/监控侧以"marker 年龄 >30min"判死，而不是只看 kernel status；
  (b) hit-rate/weights-load 等训前验证证据必须在进入训练循环前 flush 落盘——
      若 30min 内无验证证据，kernel 应自我终止而非空转；
  (c) build/data 阶段结束打印显式 DONE 标记，无此标记 + 无 step 行 = 数据期死亡。
- 大模型训练 kernel 的"点火后 10-15min 死亡点检查"纪律这次被执行了但无效——
  因为死亡发生在检查窗通过之后（数据构建完成后、训练开始前）。检查窗必须覆盖
  "第一个 step 行出现"为止，不是覆盖到"环境就绪"。
