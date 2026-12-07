# Colab T4 车道:loom v6 提前点火(2026-12-07)

> 目的:loom v6 六臂实验(base/lora/headattn/headattn-topn/sidecar/headcar,250 步/臂)
> 是架构魔改线的最高优先级判决实验。Kaggle 配额 12-12 08:00 才刷新;Colab T4 12-07 复活可用,
> 同一套 payload(single-proc v6,checkpoint-resumable)提前 5 天开跑。
> **与 Kaggle v6 watchdog 完全同配置,先落地者提供判决数据**——若 Colab 先完成,
> Kaggle 12-12 的额度可让给 depthkv/lla-probe 提速;若 Kaggle 先,Colab 数据是独立复现。

## 车道资产

- `~/dageno-modelbench/colab/bootstrap_runtime.py` — T4 获取 + cloudflared ssh 引导(幂等)
- `~/dageno-modelbench/colab/loomv6_supervisor.sh` — 跨 VM 死亡存活环:探活 → 重引导 →
  重同步 payload → 恢复下载(resume)→ 重启训练(journal 恢复);每 10min 循环;
  screen `loomv6sv` 已 armed
- payload = `~/dageno-modelbench/kaggle-loomsidecar/payload/` 原样 rsync(不修改,
  判决可比性依赖与 Kaggle 完全同码)
- journal 本地镜像 `~/dageno-modelbench/colab/loomv6-journal/`(跨 VM 死亡的训练状态备份)
- VM 工作目录 `/content/loomv6/`;权重 `/content/loomv6/ckpt/`(hf-mirror 下载,断点续传)

## 与 Kaggle 路径的环境差异(判决解读时声明)

1. Kaggle:dataset 挂载 symlink;Colab:hf-mirror HTTP 下载(字节相同,同源)
2. Kaggle:`/kaggle/working`;Colab:LOOM_OUTDIR=/content/loomv6
3. 两者都是 T4 16GB(cc7.5,bf16 inductor 禁用 → eager 路径),torch 2.14.1+cu130,
   transformers 5.24.0——与 Kaggle 内核同族
4. 步时预计同量级(~12s/step 或更慢),六臂 250 步约 5h+;VM 寿命是主要风险,
   journal checkpoint(eval-every 25 步)保证跨死亡恢复不重跑已完成臂

## 判决不变量

- 判决只认 `parse_loom_verdict.py` 对 stdout/journal 行的解析;Colab/Kaggle 来源在报告中标注
- 若两车道数据都存在且判决冲突,以 Kaggle 为准(canonical),Colab 作敏感性证据
- supervisor 退出条件:六臂 journal 全部含 `done; wall` 行

## 时间线

- 12-07 11:15 bootstrap OK(T4),payload+train_texts 已同步,权重下载启动(~11MB/s,~30min)
- 12-07 11:20 supervisor armed(screen loomv6sv)
