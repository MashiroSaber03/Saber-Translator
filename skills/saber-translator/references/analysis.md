# 漫画分析

先弄清读到哪里、要回答什么、是否留作长期资料。分析直接看原稿，不依赖检测、OCR 或翻译。原作事实与续作设想分开。

## 选择合适的工作量

- **临时解读**。只看几页、评价画风、解答具体疑问或写一段简介，直接看所给原图或查下方已有资料，按[读图方法](analysis/reading.md)核实。无需为此建书、发布或建续写工程。
- **复用**。书架上用 `analysis status <book_id>` 查已发布版本、缺页和草稿。全书上下文、时间线和向量索引各有状态（`contextStatus`、`timelineStatus`、`vectorStatus`）。`stale` 已过期，`degraded` 需核对覆盖范围。保留用户修订，资料够用就直接取。
- **正式分析**。用户要完整分析、指定范围入库或长期复用时，只处理缺少或指定更新的部分。新稿先看目录和少量代表页，确定方案后按[导入说明](prepare.md#导入)入库并核对页序。

## 正式分析前

自己读图入库，先确认 `analysis status` 可用。还没建书就用 `ops describe beginInsightDraft --request-only`。缺接口先说明要更新并重启 Saber 后端，单换 Skill 不够。旧服务仍可用 `listInsightPages`、`getInsightPage` 查已存成果，或按委托临时解读、使用原有批量分析。

指定自己读图就不查在线配置，全权委托按授权决定。方式未定时，抽看代表页，查[批量分析](#saber-批量分析)所用绑定。两种都可用时，按[开工前沟通](../SKILL.md#开工前怎么说)简短建议，等用户选好再导入或成批读图。

> 这篇不长，我建议直接看图细读，用当前会话额度。也可以让 Saber 把原图发到你配好的模型服务后台分析，用服务商额度。两种都能在分析页逐页查看。你想用哪种？

## 工作清单

资料够用直接查证。新分析在「自己读图、自己汇总」和「委托 Saber」中选一条，不重复做。

| 阶段 | 分项待办 | 留给下一步 |
| --- | --- | --- |
| 定位 | 核对范围、剧透边界、页序及已有资料 | 书 ID、待处理范围 |
| 自己读图 | [接续或建草稿](analysis/save.md#开始或接手) · [连读原画](analysis/reading.md) · [逐页记录、分批保存](analysis/save.md#逐页记录批量保存) | 实存范围、草稿版本、跨段疑点 |
| 自己汇总 | 回原页核实转折和身份 · 覆盖全书时整理分段、人物和时间线 · [按范围发布](analysis/save.md#汇总与发布) | 发布稿和原页依据 |
| 委托 Saber | [提交分析](#saber-批量分析) · 等待并处理失败或缺页 | 任务 ID、发布结果 |
| 核验交付 | 核实当前版本和覆盖范围 · 回读关键页和相关引用 | 结论、未决处及分析入口 `/insight?book=<book_id>` |

只交实际完成的部分。需要时沿用已发布版本[交给续写](continuation/source.md#已有工程或正式分析)或[角色工坊](studio.md)。

## Saber 批量分析

用 `models bindings vlm chat embedding --book <book_id>` 查本书配置（未导入先看全局，导入后核实本书）。这条路径会建立向量索引，重排不参与全书分析。确认获准后 `ops call createInsightAnalysisJob --input analysis.json`。默认优先增量 `{"bookId":"…","scope":"incremental"}`。指定 `page` 加 `pageIds` 或 `chapter` 加 `chapterIds`，`full` 会重做。跟进各 `jobs wait <job_id> --brief --timeout 180`，用 `ops call getInsightRun --params '{"run_id":"…"}' --output run.json` 查发布、失败和缺页。别为查资料重启任务。

## 按问题取资料

以下接口用 [ops call](connection.md#连接)，较大结果加 `--output` 到工作目录，按需读取。先看分析版本和范围。

| 需要 | 读取方式 |
| --- | --- |
| 原页及叙述 | [按页取图或只取文字](analysis/reading.md)。也可用 `listInsightChapters`、`listInsightPages`、`getInsightPage` 导航。 |
| 人物、简介或梗概 | `getInsightOverview` 传 `bookId`、`template`（`character_guide`、`no_spoiler`、`story_summary`）。 |
| 事件和人物依据 | `getInsightTimeline` 传 `bookId`，把 `eventPage.nextCursor`、`characterPage.nextCursor` 分别传给 `eventCursor`、`characterCursor` 续读。 |
| 导出 | `exportCurrentInsightBook` 传 `book_id` 和 `template`，单页 `exportInsightPage` 传 `page_id`，均用 `--output`。后台导出提交 `createInsightExportJob`（`book_id`，正文 `{}`）并等待，按 `artifacts` 里的 `assetId` 用 `getImmutableAsset` 传 `asset_id` 下载完整 ZIP。 |

能据现有资料和原图回答就自己回答。用户要 Saber 问答时查 `getInsightQaStatus`（`bookId`、`mode`）。全局 `global` 和 `exact` 里写明“第 2 页”这类页码只用语言模型。`exact` 的可用状态指语义检索，缺索引仍可指定页码。语义检索另需索引和向量模型，重排按需用。`ops call askInsightQuestion --params '{"book_id":"…"}' --input question.json --output answer.sse`，如 `{"question":"两人第一次见面时说了什么？","mode":"exact","useReranker":false}`。核对终态、出处和原句。

缺检索索引不妨碍阅读、导出或创作。使用自己读图的分析时，可按需看 `reason` 和 `repairAction`，仅在获准后用 `rebuildInsightVectors` 补向量，或用 `rebuildInsightTimeline`、`rebuildInsightOverview` 补对应资料。不要因缺一项重跑全书。
