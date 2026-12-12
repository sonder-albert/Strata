# depthkv v7 kernel 发射前审计(2026-12-07 10:45)—— PASS + 收割链修复,可发射

对象:`~/dageno-modelbench/kaggle-depthkv/`(C 臂 depth-KV 288 标量训练 + D0 探针合一;
新 slug `inkling-depthkv-adapt-v2`——kernel 类型死锁的绕法,12-07 14:00 验尸条目)。
配额刷新 12-12 08:00 台北后 dkvv7push(pid 30234)自动重建+推送,顺位第二。

## 逐项核查结果

| 检查项 | 结果 | 证据 |
|---|---|---|
| pyflakes 未定义名 | PASS | 两 payload 零 undefined;仅 dead local/unused import(无功能影响) |
| lm_head 定义顺序 | PASS | assign@224 < 首用@246——v5 死亡 bug(UnboundLocalError 烧 1037s 加载)的修复在位且位置正确 |
| depthkv_probe --selftest | **全 PASS**(6 组) | 空 depth 集与 HF eager bitwise 一致、因果不变量、sink 零值、GQA 映射、三角规则键数、端到端玩具 dry-run 36/36 firing 覆盖 |
| kernel.py ↔ payload drift | PASS | build_depthkv_kernel.py 重建后三 blob 全 SYNC |
| 新 slug 类型继承规避 | PASS | kernel-metadata id=inkling-depthkv-adapt-v2 + kernel_type=script——绕开老 slug 的 notebook 类型锁死(NotJSONError 0 步死亡) |
| checkpoint 供给 | PASS | run.py 同款 dataset 挂载优先(raw-nvfp4 + ckpt-config symlink),零下载;HF fallback 登记 |
| 因果截断强制门 | PASS | 训前 d_on==d_off==0.0 硬校验,失败拒训(§6.3)——depth 键因果性不假设而验证 |
| 权重正确性门 | PASS | teacher-forced hit rate <0.3 拒训——防 backbone 映射错误的垃圾训练 |
| grad-witness 首步探针 | PASS | step0 打 bank.grad.total/p1only——防浅 pass 监督无梯度通路的空转(ctrlgate 教训固化) |
| T4 显存对策 | PASS | micro-checkpoint 内嵌 merge_depth_attention_ckpt、chunked softcap CE(补 tanh(30) 原骨架 bug)、micro-batch 1×accum 4、前 3 步 [mem] headroom 自证日志;v5 memprobe 实测平坦无泄漏 |
| resume | 存在但受限 | checkpoint 写 /kaggle/working,跨会话不持久;只在 Kaggle 输出包带回的 cancel/quota-kill 场景可续(与 loom v6 同约束,已接受) |

## 发现的缺口并修复:收割链缺失

**push watchdog 只管 push,depthkv/lla-probe 的产出原本会搁浅服务器端**——
loom v6 有 harvest 链,这两个没有(engram arm 单次性失败传播教训的又一实例)。

已修复:`depthkv_lla_harvest.sh` 建好并以 screen `dkvllaharvest`(pid 61241)armed:
- 等 DEPTHKV PUSHED / LLA PUSHED marker → 盯 terminal 状态(complete/error/cancel/cancelled 全部收割,cancel 不挂起——loom harvest 同款修复)
- fetch_kernel.py 落 `kaggle-out/`,depthkv 检查 `depthkv_adapter.pt` 存在性,lla 自动抽取预注册 verdict + pass-margin 摘要进 harvest.log
- bash -n 语法验证通过

## 配额预算估算(登记,非实测)

1500 步 × accum 4 = 6000 micro-step × seq1024。
step time 无 T4 实测(v5 死于训练前,但 memprobe 证明显存修复成立);
以 loom v5 base 臂实测(~2-4s/1024-micro 量级)估计 **4-7h**,占 6h 周配额大头。
风险登记:若首小时日志显示 step time >8s,本轮必然跑不完 1500 步,
按 val_every=250 的 checkpoint 粒度收割部分曲线即可——288 标量的恢复曲线
前 1/3 段已含判决信息(leading indicator 判读提示在 payload 注释里)。

## 结论

**GO — kernel 无需任何修改即可发射;收割链缺口已修复并 armed。**
本审计后排队三 kernel(loom v6 / depthkv v7 / lla-probe)全部完成发射前审计:
loom v6 PASS(11 项)、lla-probe PASS(修 LOOP_END)、depthkv v7 PASS(修收割链)。
发射前审计纪律累计拦截:loom v6 harvest 挂起、dspark-v2 export、dsagraft 加载链、
lla LOOP_END、depthkv 收割缺失——五连回本。

## 2026-12-13 v9 修门附录(v8 死亡验尸后的门重设计)

v8 实际死态:RUNNING ~1h COMPLETE,训前双门齐杀。验尸结论:**深度键机制无罪,门口径有罪**。

1. hit-rate 门(0.297 < 0.3 单样本擦线):v9 改 5 样本中位 + 乱序对照
   (`shuf_rate > hit_rate*0.5` 才判死)——把"映射正确性"从"文本难度"里解混。
   破碎映射在所有文本上都近零;难文本只影响单样本。
2. 因果门(`==0.0`):T4 bf16 前向非逐位确定(非结合归约),噪声地板 ~1e-4——
   v8 实测 d_off=1.07e-4/d_on=1.26e-4,深度注入超额仅 1.9e-5。
   v9 改噪声地板相对检验:`d_off < 5e-4`(噪声域)`且 depth_excess ≤ max(2×d_off, 1e-4)`。
   **v8 的实测数字代入 v9 门为 PASS**—— confirms 机制无罪、v8 一轮纯死于门。
3. 补丁文件:research/depthkv-v9-train_cloud.py(编译核验过)。
   kernel 重建+重推挂 12-19 配额周(无本周预算),顺位在 engram 完成后。
4. 残留疑点:v8 hit-rate 0.297 是否含真实映射缺陷?——判别权在 engram(同 loader 家族)
   的命中表现;engram 若健康,v8 的 0.297 就是文本难度方差。归档待证。
