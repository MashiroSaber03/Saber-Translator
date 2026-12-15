# 漫画分析、概览和问答

1. `ops call getInsightBootstrap` 查书、页数、`analyzedPageCount`、`activeRun` 与活跃任务。用书籍 ID 定位原作。分析直接读取漫画原图，已有译图、OCR、修复工程都不是前置条件。只想看已有资料时不启动新分析。
2. 查 `listInsightChapters`、`listInsightPages` 和 `getInsightPage`，必要时用 `ops call getInsightRun --params '{"run_id":"…"}'` 核对已发布版本、`missingPageIds` 和失败数。说明缺页的影响，避免把部分分析当完整原作。
3. 需要补分析且允许相应视觉和文本模型调用时用 `ops call createInsightAnalysisJob --input analysis.json`。例如 `{"bookId":"…","scope":"incremental"}` 补分析，`page` 配 `pageIds`，`chapter` 配 `chapterIds`。全量 `full` 会重新分析，核对范围再用。记录 `runId`，跟踪每个 `jobId`，完成后重新读已发布的版本。
4. 已生成的概览用 `getInsightOverview`，参数为 `bookId` 与 `template`，如无剧透 `no_spoiler`、故事梗概 `story_summary`、人物 `character_guide`。时间线用 `getInsightTimeline`，查 `eventPage`、`characterPage` 分页。检查 `status`、`runId` 和依赖版本。缺失或过期且确有需要时，只重建相应的 `rebuildInsightOverview` 或 `rebuildInsightTimeline`。用户要无剧透时避免透露后文。
5. 问答先用 `getInsightQaStatus`，查询参数 `bookId`、`mode`。查具体页或事实用 `exact`，叙事和全书脉络用 `global`。不可用时看 `reason`、`repairAction`；缺向量时查 `rebuildInsightVectors`，勿直接重跑逐页分析。
6. `ops call askInsightQuestion --params '{"book_id":"…"}' --input question.json --output answer.sse`，例如 `{"question":"两人第一次见面时说了什么？","mode":"exact"}`。输出文件是事件流，检查成功终态与事件内容，按候选页核对原图再引用。区分原作证据和推断，未得到原图佐证时不编造逐字对白。
7. 导出当前分析资料用 `exportCurrentInsightBook` 或 `exportInsightPage` 加 `--output`。需要后台生成可下载文件时使用 `createInsightExportJob`，对照任务 `artifacts` 下载。续写和角色工坊沿用该书的已发布分析。
