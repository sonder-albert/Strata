# dspark-distill v2 export 死亡 RCA + v3 合并修复(2026-12-07 10:10)

## 事故解剖

12-05 推送的 export-fixed v2 kernel(inkling-dspark-distill-v2)**训练完整跑完 3000 步
(5.2h,ema 4.96→3.04 收敛形态良好)后,最终 export 崩溃,mtp_ft 从未写出——整轮配额产出为零。**

根因:v2fixed 的 export 修复**漏了一处**。`q_norm/k_norm/k_norm_ctx` 三行的
`.weight.data` 已修(它们是 nn.Parameter 不是 nn.Linear),但同一函数里
`markov_head.markov_w1` 也是 nn.Parameter(line 183 定义),line 380 仍写
`m.markov_head.markov_w1.weight.data` —— 周期性 export 每 250 步静默失败
(warn 日志),最终 export 无 try 包裹直接 crash,kernel 状态 = error。

**这正是 SKILL.md 已固化教训的第二次发作**:"Kaggle kernel 的死亡成本主要是加载时间,
本地必须 ast/干跑验证"——export 函数从未被 dry-run 过,v3 已补 selftest 但该 selftest
不覆盖 export 路径本身。

## 修复(已落地,待推送)

`docs/inkling-optimization/kaggle-train/payload/dspark_distill_v3.py` 合并三路修复:
1. **export 修复**(v3 原有):`markov_w1.data` 正确形式,全文核查无残留 `.weight`-on-Parameter;
   periodic export 加 traceback dump(下次失败可见完整栈)。
2. **分辨率管线**(从 v2fixed 合入):`resolve_npz`(4×1.98GB part 拼接)+
   `resolve_weight_files`(inkling-dspark-core 1.85GB 挂载优先,免 19.5GB 全量下载)。
   注意:v3 原 payload **没有**这两个函数——v2fixed 运行时实际跑的是它们,不合并则 v3 发射即死。
3. **checkpointing**(v3 原有):每 250 步 torch.save model+muon+adamw+step+ema,启动自动 resume。

验证:`--selftest` ALL PASS(F1-F4 全绿,export 无 .weight-on-Parameter 残留——脚本级核查);
`kaggle-dspark-distill-v2/run.py` 已替换为合并版,kernel-metadata 数据集挂载不变
(sq10-distill-taps + dspark-core + train-texts 全在)。

## 排队状态

v2fixseq screen 已重启 armed:等 GPU 批量槽 <2 占用即推送(loom v6/depthkv v7 优先,
本 kernel 第三顺位 slot-filler)。**注意:3000 步 × ~6.3s/步 ≈ 5.3h,单周 6h 配额内
恰好完成但零余量**——若中断,resume 只在同会话内有效(/kaggle/working 跨会话不持久),
checkpoint 不能跨周继承。这是周配额模型的固有限制,与 loom v6 的处境相同。

## v1 数据存档(不丢弃)

kaggle-out/inkling-dspark-distill/mtp_ft.safetensors(v1,11-29)+ live A/B 判决已落:
acc_rate 0.359 vs stock 0.635,速度 9.4 vs 10.7 tok/s —— v1 否决生效,相关 legs 不重跑。
v2 的目标门(预注册):live pos0 acceptance >= v1 live(0.357)、coverage >= 0.165、
mean_step > 2.088,且 offline acc/pos0 >= 0.75(v1 振荡带 0.07-0.79 非收敛)。
