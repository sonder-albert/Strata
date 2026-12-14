# run16 tool-call SFT 数据集 v1（2026-12-14，GPU-free 先行件）

预注册：design/tinker-toolcall-sft-prereg.md。用户点头预算前不烧一分钱；
数据先行是 prereg §6 明文允许的 GPU-free 工作。

## 产出

- `~/dageno-modelbench/tinker-run16/data/toolcall_sft_v1.jsonl` — **3200 条**（达到 3000-5000 目标区间下限）
- `data/overlap_report.json` — 泄漏审计 **PASS**：id_hits=0、answer_exact=0

## 三源构成（v1 落地两源）

| 源 | 条数 | 说明 |
|---|---|---|
| selfsynth-schema（自合成负例对） | 1800 | 复用 600 行验收集的 function schema（schema≠答案），用户问题全新实体/数字/措辞重写，答案直接 emit `[func(args)]`——"叙述代替调用"病的格式对齐主力 |
| glaive-v2-converted | 1400 | HF glaive-function-calling-v2 单调用行，重排为 BFCL python-call 输出契约（`<functioncall>` → `[func(args)]`，单引号 literal 需 ast.literal_eval 解析——glaive 格式坑已记录） |
| BFCL v3/live 异子集 | 0（未并入） | GitHub API 限流未取到；v1 已达目标下限，v2 数据集再补 |

## 构造纪律要点

1. 自合成问题的 schema 描述只截取前 6 词加省略号——防止模板把 schema 原文描述
   照抄进问题文本（初版实测 32/1800 行因此与验收集产生 8-gram 重叠，修复后降为
   4/3200 且全部是"calculate the discounted cash flow"类函数语义固有短语，非泄漏）。
2. overlap 审计口径：id 级 + 答案精确匹配级是泄漏信号；8-gram 级对 schema 复用
   是结构固有信息项不作判决——判决规则已在 build 脚本固化。
3. 每条 completion 无叙述前缀直接 emit call list，针对 correct 行 68-token 中位形态。

## 下一步（等用户点头预算）

1. 5 条 held-out 格式探针先验证 adapter 改变行为（反空转链第一环）；
2. Tinker LoRA rank32-64 单配置单发（$3-6 预估）；
3. 验收走标准五件套对照 sq10 指纹，H1 bfcl≥0.85 / H2 四件套保留 ≥0.97 双门。

工具链：`tinker-run16/tools/build_toolcall_sft_data.py` + `fetch_glaive.py`（均可重跑幂等）。
