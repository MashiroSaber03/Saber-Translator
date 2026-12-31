# 恢复与诊断

先找委托和上次停点，用最新工程、运行中任务和实际文件校正清单。上次写着「完成」也可能换了版本，没勾也可能已经保存。先核对再补做。只沿用同一次委托能核实的剩余授权，旧预算不带入新委托。

- [精翻](prepare.md#已有工程与页序)按页 ID 对最新版本和已审范围。已出图可能只做了底图或部分对白。
- [分析](analysis/save.md#开始或接手)分开查草稿待补页和已发布范围。存齐未发布就接着核实汇总。
- [续写](continuation/prepare.md#先看做到哪里)核对当前话、剧本、分镜、采用稿和排字版本。自动采用不表示已审，已有候选先比稿。

## 先查进度

- 任务用 `jobs status <job_id>` 查 `items[].steps`、`failedItems` 和具体错误。`jobs list` 看队列、Worker、等待原因和章节锁。历史用 `ops call listJobs --params '{"scope":"history"}'`。
- 即时操作用 `ops wait <operation_id> --timeout 90` 或 `getOperation`。流式问答和工坊助手要核对成功终态，断流片段不算完整结果。
- 需要日志时用 `jobs log <job_id> --output task.log`，只摘录必要的脱敏信息。服务中断在原地址查 `status`，仍不可达就保存进度和待改内容，报告阻塞。

## 按状态继续

| 现场 | 下一步 |
| --- | --- |
| 排队、运行、等待超时或断线 | 用原 ID 继续查询和等待。要暂停单项用 `pauseRunningJob`，不要暂停整个队列。 |
| `paused` | `resumePausedJob` 沿用原快照。用户明确要换渠道、原普通或高质量翻译仍有待译请求时，核对同模式新卡，再传 `{"useCurrentTranslationChannel":true}`。校验失败先修配置，保留原任务。 |
| `interrupted` | 确认 Worker 已恢复，再用 `continueInterruptedJob` 接续。 |
| `completed_with_errors` | 只重试失败项，执行 `jobs retry-failed <job_id> --input retry.json`。 |
| `failed` | 先排除原因，核对费用及后续编辑。确需整项重跑才用 `jobs retry-all <job_id> --input retry.json`。 |
| `cancelled` | 尊重取消。用户要求续做时先核对已存页，限定剩余范围。 |
| 缺成品 | 先查 `artifacts`，按 [delivery.md](delivery.md) 取回或重新导出。底图变更后只重做相应页的超分。 |

重试文件用 `{"strategy":"original"}` 沿用原快照，或 `{"strategy":"current"}` 采用当前设置。仅用当前设置重试文字或生图翻译失败项时可指定 `pageIds`，限该任务仍是最近失败记录的页。两种重试都会创建新任务，跟进新 `jobIds`。

## 防止漏页和覆盖

- **导入不全**。`books import` 中断时，按 `error.details` 返回的书、章节 ID 接续。扫描包也算任务项，用 `chapters pages` 对原相对文件名，确认缺页后只补缺页。`replacePageSource` 会重置此页编辑并影响分析，仅在明确要换原图时使用。
- **写入结果未知**。先读回目标。仅同一服务、操作、目标和完全相同的请求可复用 `--idempotency-key`。`idempotency_conflict` 先查原结果。不要重复触发生成、发消息或相对移动。
- **版本冲突**。`chapters revise` 部分失败时先看 `error.details.saved`。比较审稿旧值、当前值、拟改值。已达到目标就跳过。只有无关内容变了才按新版本重算位置和范围，重新预览。目标本身冲突时展示差异，不只换版本号强写。
- **保存了但取不到新图**。`pages image` 和 `chapters review` 会等当前版本出图。超时查 `getPageRenderStatus`。`awaiting_repair` 接着等原修复操作，`stale` 或 `rendering` 等到 `ready` 且 `renderedRevision == documentRevision`。失败先查原因，别重发已保存的改动。
- **权限或参数错误**。401/403 核对账号、权限、浏览器租约，404 核对实例和 ID，422 对照 `ops describe` 与模型能力，423 查持锁任务。仍有同一阻塞时说明已保留成果和未完成范围。

恢复后回到中断的那一步，核对受影响的结果。全章精翻的最终审阅仍覆盖每一页。
