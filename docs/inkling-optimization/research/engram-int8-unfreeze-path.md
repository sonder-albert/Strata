
## 2026-12-07 08:50 状态更新
- kaggle CPU kernel canhun2026/engram-int8-convert COMPLETE(08:06)
- 本地下载中(engramfetch screen),完成后 engramchain 自动 verify+upload dataset `canhun2026/engram-hy4-int8`
- verify 脚本: kaggle-datasets/verify_upload_engram_int8.py(大小/done marker/scale 重算抽查 3 表 × 200 行)
- **下一步(待 dataset 落地)**:engram-graft kernel.py 需要加 int8 装载路径——当前 kernel 设计是 fp16 32GB HTTP range 流式(死因),int8 形态是 16 表 × (rows,96 int8 + rows fp32 scale) 本地 dataset 文件,装载改为 mmap .i8 + 按行 dequant(scale 乘回),训练侧 lookup 行为不变(精度实测 dot median 0.62%/p95 7.9%)
- engram-graft kernel 状态 CANCEL_ACKNOWLEDGED,不占配额
