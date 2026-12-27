# 2　分析原图，读懂承接位置

先看 `continuation status <book_id>` 和[分析指南](../analysis.md)。已具备分析和对应时间线就复用。当前工程绑定旧分析时沿用它，除非用户要求更新。

新书没有分析才运行：

```sh
ops call createInsightAnalysisJob --input '{"bookId":"…","scope":"full"}'
jobs wait <job_id> --brief --timeout 180
ops call getInsightRun --params '{"run_id":"…"}' --output analysis.json
continuation status <book_id>
```

核对发布状态、失败页和缺页；能补缺就用增量或指定页。全书任务已包含分层汇总和时间线，完成后仍缺时间线才用 `ops call rebuildInsightTimeline --input '{"bookId":"…"}'` 并等待。不要另做一轮全书总结。

资料就绪且没有工程才用 `ops call syncContinuationAnalysis --params '{"book_id":"…"}' --input '{}' --output draft.json` 建立草稿。记下 `projectId`。用户指定从中间某页接起时，先按[更新配置](story.md#更新配置)保存 `sourcePage`，只读截止该处的资料。

```sh
continuation source <project_id> --output source
```

读 `book.md`，长书先看导读，再按涉及的人物、事件和页码定位。用 `source.json` 对应全书页码、原页和图片 ID。另取代表性原图和承接位置附近的连续原图，实际打开看。可直接看本次导入的原稿，也可在取资料时加 `--pages <页码…>`，或 `pages image <page_id> source --output original.png`。

跳过广告、附录和预告，找到最后一个实际场景。核对谁在场、知道什么、手中物品、未完成的动作和情绪；看人物说话方式、画风、分格与读序。有上一话时一起读 `previous.json` 和已采用的 `previous.png`。区分原作事实和新创作，缺失的资料不要当成已发生的事。进入[剧本](story.md)。
