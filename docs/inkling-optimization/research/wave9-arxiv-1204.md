# wave9 — arXiv 2026-12-04 期补扫(12-03T14:00 ET 之后投稿的净增量)

扫描时间:2026-12-04 04:46–04:50 CST(= 2026-12-03 15:46 ET)。
检索预算使用:~6 次(arXiv listing、arXiv API x4、abs 页核对 x4)。

## 结论:零净增量负结果——且是结构性不可得,不是"没有相关论文"

**目标窗口内的论文目前在整个 arXiv 系统里尚不可见,连 1 篇都不存在可扫描的对象。**

### 核对链(全部原文页验证,无凭记忆)

1. 当前最新 daily listing 仍为 `cs.CL/new` 与 cs.LG/new 共同页面 "Showing new listings for Thursday, 3 December 2026"(cs.CL 新投稿 48 篇、cs.LG 132 篇)。该 listing 收稿截止为 12-02T14:00 ET,全部落在上次扫描已覆盖范围内,不产生净增量。
2. arXiv 全站可见的最高编号为 **2612.04357**(abs 页实测 200,"Grounded Policy Learning for Computer Use Agents",`Submitted on 2 Dec 2026`)。更高编号逐一实测:
   - 2612.04500 → 404
   - 2612.04600 → 404
   - 2612.04700 → 404
   - 2612.04800 / 2612.04900 / 2612.05000 → 404
   即 12-03 当天提交的论文编号段尚未发布。
3. arXiv API `submittedDate` 索引更滞后:cs.CL 按 submittedDate 降序最新一条停留在 `2026-12-02T18:59:45Z`;`[202612031400 TO ...]` / `[202612031900 TO ...]` / `[202612040000 TO ...]` 三个区间查询均返回 0 条(API 索引跟随每日公告批,未公告即不可见)。

### 时序解释

arXiv 每日公告批在美东时间 ~20:00 落站。目标窗口(12-03T14:00 ET 之后投稿)的论文将随 **Friday, 4 December 2026 期** 公布,预计可检索时间为:

**12-04 20:00 ET(= 台北时间 12-05 09:00)之后。**

## 命中论文清单

无。命中数为 0,且该 0 是"候选集为空"的结构性零,而非"有论文但都不相关"。

## 判决

| 项 | 内容 |
|---|---|
| ADOPT / TEST / WATCH / REJECT | 均不适用(无对象) |
| TALA / MoLT / U-MoLT 重复报告 | 无(无新证据出现,保持原 REJECT 判决) |
| 下一步 | 台北时间 12-05(周六)上午重跑本扫描:届时 Friday 期 listing 已上线。注意 Friday 期会合并 12-03T14:00~12-04T14:00 ET 的投稿;周六/周日投稿并入 Monday 期,滚动扫描即可。 |

## 复现命令

```
curl -s https://arxiv.org/list/cs.CL/new | grep "Showing new listings"
curl -s https://arxiv.org/abs/<id> -o /dev/null -w "%{http_code}"   # 404 = 未公告
curl -sG "https://export.arxiv.org/api/query" \
  --data-urlencode "search_query=cat:cs.CL AND submittedDate:[YYYYMMDDHHMM TO YYYYMMDDHHMM]"
```
