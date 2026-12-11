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


## 下载源教训(2026-12-07 实测,写入车道知识)

- huggingface.co 与 hf-mirror 对**未认证的 Range 请求返回 401**(无认证 GET 整流也会被拒)——
  从 Colab 数据中心 IP 段尤其如此;`hf auth login` 是用户待办,车道不能依赖
- **modelscope.cn 支持未认证 206 分段下载**,单连接 ~2.6MB/s,16 路并行实测 ~18MB/s,
  19.5GB ckpt ~17min;这是 Colab 车道的 canonical 权重通道
- 小配置文件(config/tokenizer 等)huggingface.co 直连可下,weights 必须走 modelscope
- dl_parallel.sh(16 段 curl -r + 尺寸校验拼接)已存 `~/dageno-modelbench/colab/dl_parallel.sh`

## VM 死亡实测(12-07 11:26)

首个 T4 VM 寿命仅 ~40min 即消失(runtime 从 list 消失,ssh 隧道失效)——
验证了 supervisor 跨死亡重建环的必要性;`/content` 完全重置,journal 本地镜像
(loomv6-journal/)是唯一训练状态存活点。重供给(payload+config+下载重启)已实证可自动完成。


## 传输通道再修正(12-07 11:50)

- VM 内 modelscope 并行下载实测仅 ~1.5MB/s(限速比探测更狠),40min 寿命下不可行
- 最终方案:**Mac 直推**——本地已验证的 hf-orig 权重 dd 切成 37×512MB 段(/tmp/loomv6_parts),
  rsync --partial --inplace 逐段重试推送,VM 端 cat 拼接;段内容稳定,跨 VM 死亡只需重传缺失段
- ssh 隧道(cloudflared quick tunnel)大流量会断(broken pipe 实测),--bwlimit=12000 限速保稳
- 实测速率 ~4MB/s,全程 ~80min;push_weights.sh 幂等,supervisor 死亡重建环自动重启
- journal 本地镜像是唯一跨死亡训练状态


## 传输通道最终定型(12-07 12:30):Kaggle dataset 通道

- **权重已在 Kaggle 私有数据集 `canhun2026/inkling2mini-raw-nvfp4`**(v6 kernel 的训练输入)
- VM 内实测 `kaggle datasets download` ~27MB/s(Kaggle/Colab 同为 Google 骨干),
  比 Mac 直推(4-9MB/s)快 3-6 倍,且 **19.5GB ~12min 可塞进单 VM 寿命窗口**
- access_token 已配到 VM `~/.kaggle/access_token`(supervisor 重建环自动重配)
- kgdl_weights.sh(VM 侧幂等拉取+组装)+ kgdl_supervisor_push.sh(Mac 侧保活包装)
  取代 mac-push 方案;push_weights.sh(37 段 rsync)保留为 fallback
- VM 死亡频率实测 10-40min/次,kaggle 通道是唯一能赶上的路径
- --force 重下成本可接受(整 zip 重下 ~12min);部分下载的 zip 不续传——注意这个代价
