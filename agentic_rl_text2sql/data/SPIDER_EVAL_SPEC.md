# SPIDER_EVAL_SPEC：两个 SQL 查询结果何时算"一致"

版本 v1（arl_data，2026-11-26）。参考实现：`spider_exec.py`（标准库）。这份规范供框架智能体（奖励）和评估智能体（评测）共用；修改规范要同时改代码和 `tests/test_spider_exec.py`，并由决策智能体批准。

## 1. 执行（标准 SQL 和模型 SQL 都按这个跑）
| 项 | 规定 |
|---|---|
| 打开方式 | `sqlite3.connect("file:<abs>?mode=ro", uri=True)` + `PRAGMA query_only=ON` + authorizer：拒绝 ATTACH/DETACH、所有写或 DDL（包括 TEMP 表）、除只读白名单（`quick_check, integrity_check, database_list, table_list, table_info, table_xinfo, index_list, index_info, foreign_key_list`）以外的 PRAGMA |
| 单条语句 | 一次只执行一条语句（Python sqlite3 遇到多条语句会报错 → 算执行失败） |
| 超时 | 墙钟时间，默认 **10 s**，用 progress handler 每 1 万条 VM 指令检查一次，超时就中断（算执行失败，`timed_out=True`）。奖励里可以调短（建议 5 s），评测统一用 10 s |
| 行数上限 | 默认 100 000 行。超过上限 → `truncated=True`：标准答案超过上限的条目在清洗时剔除；预测超过上限 → **判为不一致**（不在截断后的结果上比较） |
| 文本解码 | `text_factory = bytes.decode("utf-8", errors="ignore")`，与 test-suite 相同（Spider 里有少量不是合法 UTF-8 的文本） |
| 错误 | 任何异常 → 执行失败；预测执行失败 = 不一致 |

## 2. 比较（`result_eq(gold_rows, pred_rows, order_matters, mode)`）
按顺序判断：
1. **两边都为空 → 一致**，不管列数是否相同（与 test-suite 相同）。一边空一边不空 → 不一致。
2. **行数不同 → 不一致**（多重集合语义，重复行要计次；`DISTINCT` 有没有会影响结果）。
3. **列数不同 → 不一致**。
4. **列顺序不要求一致**：只要存在一个列置换使两边相等，就算一致（与 test-suite 相同）。候选置换按"预测第 j 列的所有取值都出现在标准第 i 列里"剪枝；test-suite 随机抽 20 行剪枝，我们用全部行确定性剪枝，结论相同、可复现。最多枚举 5040 个置换。
5. **行顺序**：`order_matters` 为真时按列表比较（顺序必须一致），否则按多重集合比较。
   - `order_matters` 只由**标准 SQL** 决定：
     - strict 模式：`"order by" in gold_sql.lower()`（test-suite 原样，子查询里的 ORDER BY 也算）；
     - canonical 模式：正则 `\border\s+by\b`（只多容忍 ORDER 和 BY 之间有多个空白或换行）。
   - 清洗输出里两者都有：`metadata.has_order_by`（canonical）和 `metadata.order_matters_strict`。
6. **单元格规范化**（只在 canonical 模式下做；strict 模式用原始 Python 值，比较时 `3 == 3.0` 为真，和 test-suite 一样）：
   | 值 | canonical |
   |---|---|
   | NULL | `None`。不等于 `0`、`""` 或 `"None"` |
   | 整数 | 原样 |
   | 浮点 | 整数值（且绝对值小于 2^53）→ 转成 int（`3.0 ≡ 3`）；否则保留 **10 位有效数字**（`0.1+0.2 ≡ 0.3`，`2/3 ≡ 0.6666666666666666`，但 `0.667 ≠ 2/3`）；NaN 和 ±Inf 转成标记字符串 |
   | 字符串 | **原样**：区分大小写，不去首尾空格，不做 Unicode 规范化。`"3"` 和 `3` 不相等（SQLite 的类型不同） |
   | BLOB | `"__0x<hex>__"` |
   规范化是幂等的，所以存下来的（已经规范化过的）标准结果可以直接和新执行的原始结果比较。

## 3. 两种模式的用途
- **canonical**：RL 奖励（A/B/C 三组的"结果一致"都用它），以及评测里的辅助指标。只放宽了数值表示，不放宽字符串和行或列结构。
- **strict**：评测的**主指标**，口径与 test-suite 在**单库**上的执行匹配相同（`keep_distinct=True`），可以和文献对比。
- 评估智能体对每个检查点**两个都报**，并报两者不一致的条数。

## 4. 与官方做法的差异（逐条说明）
| 方面 | Spider 原版 `evaluation.py` 的 exec | test-suite `exec_eval.py` | 本规范 |
|---|---|---|---|
| 比较方式 | 按 SELECT 的 val_unit 把结果映射成列再比较（需要解析 SQL，不支持多个 col_unit） | 多重集合 + 列置换；有 ORDER BY 时按顺序比较 | 同 test-suite |
| 数据库 | 单个库 | **同一 db_id 的多个增强库都要一致**（test suite） | 单个原库（增强库在 ModelScope 上取不到，见 DATA_PLAN） |
| DISTINCT | — | 默认**去掉两边的 DISTINCT**再比较（`--keep_distinct` 关闭这一步） | **保留** DISTINCT（等同 `--keep_distinct`）：模型在多轮里能看到重复行，应该学会去重 |
| 值替换 `--plug_value` | — | 可选 | 不用 |
| 数值 | Python 相等 | Python 相等 | strict 相同；canonical 额外保留 10 位有效数字 |
| 快速拒绝 | — | 每行内部排序后比较集合 | 每行内部排序后比较多重集合（更严格的必要条件，结论不变） |
| 超时 | 无 | 60 s（asyncio，不能真正中断 sqlite） | 10 s，真正中断 |
| `YEAR(CURDATE())` 替换、`> =` 修正 | — | 有 | 不做（Spider train 和 dev 的标准 SQL 不需要；模型 SQL 出现时按执行失败处理） |
| 只读 | 否 | 否 | 是（mode=ro + query_only + authorizer） |

**注意**：只在单个原库上执行会高估准确率（有些"碰巧结果相同"的错误 SQL 在增强库上能被发现；test-suite 论文就是为此提出的）。报告里要写"执行准确率（单库，非 test-suite）"。

## 5. 标准结果的存储（清洗输出）
- `metadata.gold_result_hash`：canonical 规范化后算 sha256。`order_matters` 为假时先把行排序，列序保持原样。**哈希相同 ⇒ 一致；哈希不同 ⇏ 不一致**（列可能是置换过的），最终判定必须用 `result_eq`。
- `metadata.gold_result`：≤ 50 行且 ≤ 8 KB 时内联（canonical 形式），否则为 null，到 `gold_results/<split>.jsonl` 按 id 取全量。
- 结果很大的情形：标准结果超过 10 万行的条目已剔除；奖励函数里建议对预测也设同样的行数上限，或者直接在奖励进程里重新执行标准 SQL 并缓存（Spider 的库都很小，重新执行很便宜），存储的结果用来核对。
- `metadata.gold_is_empty`：标准结果为空。**空结果的题目对 RL 奖励有漏洞**：任何返回空结果的查询都会被判一致。清洗时保留这类题并打标记，另外输出 `train_nonempty.jsonl` 和 `val_nonempty.jsonl`。用哪一份由决策智能体定。

## 6. "部分重合度"（B、C 组）不在本规范内
由框架智能体提出。建议直接基于本规范第 2 节的规范化单元格和多重集合来定义，这样 Φ=1 与"一致"相同。
