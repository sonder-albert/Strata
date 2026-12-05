# P0 官方权重摄入判别实验 — 落地件与操作手册

日期：2026-12-04
归属：wave53-draftalign.md P0 分流器的可执行件；归因背景见 dspark-acceptance-gap-analysis.md。
状态：**就绪待点火**——权重已落盘核验、probe 脚本已入库单测、摄入路径已代码级确认。GPU 被 eval 队列占用，实验本身未执行。

---

## 1. 判别器的设计修正(对 wave53 原文的一处口径更正)

wave53 P0 的判据写作 "mean_step ≥ 4.2、pos1 ≥ 0.85",参照 nanoattention 的 4.64——但 nanoattention 跑的是 **DFlash2 权重(block-parallel + selector 架构)**,我方引擎实现的是 **MTP/DSpark 型 drafter**,两者不同族。正确的同族参照系是：

- **vllm PR #69028 实测：同一官方 MTP 权重，mean acceptance length 3.58**(GSM8K 200 题，T0,TP1 GB200)`[原文]`;
- DFlash2 模型卡的对照行：官方 MTP(DSpark)在同 target 上 **3.52** `[原文]`。

因此本 probe 的冻结门是：**official mean_step ≥ 3.2 且 pos1 ≥ 0.75 → ENGINE-CLEAN;mean_step < 2.6 → ENGINE-FAULTY；中间为 GRAY**。链长统一钉 `INK_SPEC_ND=7` 与 vllm 对齐。DFlash2 权重本身已下载存档（见 §2),是我方未来 P3 架构升级的对照件，**当前引擎无法运行它**(selector 架构未实现）——这不是缺陷，P0 要分流的正是 MTP 族内的差距。

## 2. 权重落盘

| 文件 | 位置 | 大小 | 核验 |
|---|---|---:|---|
| 官方 MTP(判别器主角) | `~/dageno-modelbench/hf-orig/mtp.safetensors` | 635,801,416 B | 与 HF 上 `thinkingmachines/Inkling-2-Mini/mtp.safetensors` x-linked-size **逐字节一致**；结构完整性校验通过(header+data 精确铺满)。镜像副本：`~/dageno-modelbench/hf-dflash2-official/mtp-official/mtp.safetensors` |
| 我方蒸馏对照 | `~/dageno-modelbench/kaggle-out/inkling-dspark-distill/mtp_ft.safetensors` | 635,801,384 B | 3000 步 kaggle 蒸馏产物。**与官方权重 tensor-for-tensor 布局完全相同**(54/54 个 tensor，名称、shape、dtype 零差异，仅数值不同)——证明蒸馏 repack 链路的格式侧无罪，摄入是干净的 drop-in |
| DFlash2 权重(存档，非本实验用) | `~/dageno-modelbench/hf-dflash2-official/dflash2/model.safetensors` | 989,975,616 B | **已下载完成并核验**(结构完整性通过，80 tensors，全 945 个 1MB 块写入确认);block_size 8、selector_rank 256、target_layer_ids [5,23,41,48] 的 qwen3 型 block-parallel drafter(`config.json`+`sglang_inkling_dflash2.py` 参考实现并存);P3 架构升级对照件。下载备注：HF xet CDN 对整文件流式连接限速，aria2c `-x 8 -k 8M` 分段下载是唯一成功路径(curl 整流/hf CLI 均卡死) |

**布局同构的证据意义**:P0 两腿的唯一变量是权重数值本身。若官方权重也崩，嫌疑只剩引擎 tap/verify 路径或 SQ10 对齐对象错配；蒸馏链路的格式/repack 环节已被布局同一性预先排除。

## 3. 摄入路径结论(代码级核实)

**`--dspark <path>` 外部侧车替换，零 repack，serve 模式全线连通。**

链路证据：

1. CLI:`ink_main.cpp` `--dspark` 标志写入 `bopts.dspark_path`；统一 `mf.open(model, err, false, cfg.bopts.dspark_path)` 入口，serve/bench 全模式同一管道。
2. 装载：`ink_gguf_loader.h` L750+——`explicit_dspark` 非空时直接使用；为空才做目录自动发现(`mtp.safetensors` / `dspark-*.gguf`)。外部 safetensors 逐 tensor 读入，`ink_dspark_name()` 加 `dspark.` 前缀写入 `m.dspark_tensors`,**覆盖同名嵌入 tensor**;norm/fuse 类按 `ink_dspark_wants_f32` 自动 BF16→F32 widening(与嵌入路径同一语义)。
3. 布局门：`ink_dspark_layout_check` 失败会打印原因并**整体禁用 drafting 启动**(不会静默半载)——官方文件与蒸馏文件布局同一，必然过门。
4. 激活见证：serve 启动 INFO 行 `drafter=dspark drafting=dspark`;engine stderr 的加载行打 `dspark=54`(tensor 数)。**probe 报告验收时须核 stderr_tail 里该行存在**，否则该腿是 vacuous。

备选路径(生产移植时才需要):`tools/repack_dspark.py --src sq10.strata --mtp-src <dir>` 把外部 mtp 重编码嵌入 pack(S5_K/Q8_ROW/F32 格式对齐)——P0 实验**不需要**走这条，embedded vs external 的 dtype 差异会污染归因。

## 4. Probe 脚本

`tools/dflash2_official_probe.py`(已入库，语法+分析逻辑单测通过——用 `research/dcut/verrow.jsonl` 真实数据验证 chain 重建，正确复现 mean accepted run 0.747/mean_step 1.747/i3=0 硬墙，与 canonical 记载一致)。

机制：

- 两腿同 trunk(`sq10.strata`)、同流量(math×2/code×2/prose × 2 轮 = 10 请求/腿)、greedy T0 seed99、parallel 4、`INK_SPEC_ND=7`;
- leg `distilled` = `--dspark …/mtp_ft.safetensors`,leg `official` = `--dspark …/hf-orig/mtp.safetensors`；可选第三腿 `embedded` 对照 pack 嵌入行为;
- 每腿收：DONE 行 drafts_accepted/offered + verrow chain rows → **真实链重建的 mean_step**(1 + mean accepted run，无独立性假设，这是与 vllm 3.58 同口径的数)、per-depth acceptance、pos1(i=0)、tok/s;
- byte-identity 检查：greedy spec 无损 ⇒ 两腿 committed token 流必须逐字节一致，分叉即 verify 正确性 bug，单独报告;
- 冻结判别门自动判定 ENGINE-CLEAN / ENGINE-FAULTY / GRAY，写入输出 JSON 的 `verdict` 字段。

## 5. 待执行命令(GPU 空档后)

```bash
cd ~/dageno-modelbench/strata-fork
python3 tools/gpurun.py --name dflash2-p0 --cap-minutes 90 --no-lock -- \
  python3 tools/dflash2_official_probe.py \
    --out /tmp/dflash2_p0.json --n-rounds 2 --gen 300 --legs distilled,official,embedded
```

- `--no-lock` 是必须的：probe 内部每腿自行 `gpu_lock.acquire()`(与 eval 队列在腿间公平轮换),gpurun 再持锁会自等死锁——verrow_chain.sh 已建立的同款模式。
- 预估时长：每腿 10 请求 × 300 token,parallel 4，单腿 ~10-20 分钟，三腿 30-60 分钟含加载。
- 验收附加检查：`jq '.legs[].stderr_tail' /tmp/dflash2_p0.json | grep dspark=54`——确认 drafting 真实激活(vacuity 门，q13/q47 教训)。
- 结果处置：**ENGINE-CLEAN → 进 P1 tap 审计(蒸馏链);ENGINE-FAULTY → 停 draft 训练线，引擎 tap/verify 排查升为 P0;GRAY → 先做 wave53 P1.5 的 SQ10-vs-bf16 对照再分流**。

## 6. 证据边界

- `--dspark` 覆盖语义与布局门行为是**代码阅读结论**(`ink_gguf_loader.h` L750-860),未做运行期验证——probe 第一腿启动时的 stderr 见证行即为验证，若 layout check 打印拒绝信息则整条摄入路径需要返工，这是 probe 自身的第一道检查。
- verrow chain 重建算法已在历史数据上验证，但历史数据是 production cap=2 期采集；INK_SPEC_ND=7 下深链行为将以本次 probe 数据为准。
- DFlash2 权重仅作存档；任何"用 DFlash2 权重跑 P0"的提议都是范畴错误(架构未实现),除非 P3 架构升级先行。
