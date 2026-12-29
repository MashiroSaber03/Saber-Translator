# 漫画分析

只请你看图解读，可直接看原件或按[读图方法](continuation/source.md#自己读图并保存)取图，交付所需的分析文稿。没有续写委托就不建续写工程。下面用于查询或生成 Saber 的正式分析。

## 先核对原作和版本

`ops call getInsightBootstrap` 查书籍、页数、`analyzedPageCount`、`activeRun` 和任务。分析直接用漫画原图，无需 OCR、翻译或去字。查看已有资料时不启动新分析。

用 `listInsightChapters`、`listInsightPages`、`getInsightPage` 查看原页。`getInsightRun` 核对已发布版本、`missingPageIds` 和失败数。缺页时说明影响。

## 按问题取资料

| 用户要什么 | 先读 | 缺失或过期时 |
| --- | --- | --- |
| 简介、梗概、人物 | `getInsightOverview` 传 `bookId` 和 `template`，按需选 `no_spoiler`、`story_summary`、`character_guide` | `rebuildInsightOverview` 只重建所需概览 |
| 时间线 | `getInsightTimeline`，查 `eventPage`、`characterPage` | `rebuildInsightTimeline` |
| 具体事实或全书脉络 | `getInsightQaStatus`。具体问题用 `exact`，全书叙事用 `global` | 看 `reason` 和 `repairAction`。缺向量查 `rebuildInsightVectors` |
| 导出资料 | `exportCurrentInsightBook` 传 `book_id` 和 `template`，单页用 `exportInsightPage`，均加 `--output` | 需后台文件时用 `createInsightExportJob` 取任务产物 |

确需补分析且允许模型调用时，用 `ops call createInsightAnalysisJob --input analysis.json`。增量传 `{"bookId":"…","scope":"incremental"}`。指定页、章用 `page` 加 `pageIds` 或 `chapter` 加 `chapterIds`。全量 `full` 会重做。跟进 `runId` 和各 `jobId`，完成后重新读取发布版本。

## 问答与核实

```sh
ops call askInsightQuestion --params '{"book_id":"…"}' --input question.json --output answer.sse
```

请求如 `{"question":"两人第一次见面时说了什么？","mode":"exact"}`。检查事件流终态、来源页和原图。区分证据与推断，不凭概述编造逐字对白。无剧透请求不透露后文。

续写读 [continuation.md](continuation.md)，生成角色卡读 [studio.md](studio.md)，沿用该书已发布的分析。
