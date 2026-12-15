# 出错后怎样继续

先记住服务、原任务或操作 ID、目标页和版本、请求是否已被受理。检查退出码及 `error.code`、`error.message`、`error.details`，不要在不同服务上重建同名项目来“恢复”。

## 先定位已有进度

- `jobs list` 默认看队列。历史用 `ops call listJobs --params '{"scope":"history"}'`。看 `queuePaused`、`workerOnline`、`waitingReason`、`blockedByJobId` 和章节锁。正在等待其他任务、低内存或 Worker 离线时，保留队列，先查已有服务。
- `jobs status <job_id>` 检查 `items[].steps`、`failedItems[].pageId`、`stepKind` 和错误信息。需要诊断时用 `jobs log <job_id> --output task.log`。当前版本没有快捷命令时调用 `downloadJobLog`。只摘录必要的脱敏错误，不上传整库、配置或原始日志。
- 即时操作用 `ops call getOperation --params '{"operation_id":"…"}'` 或 `ops wait <operation_id> --timeout 90`，看 `result` 和 `error`。SSE 问答和工坊助手必须以成功的最终结果为准，断流前打印的文字只算片段。
- 旧客户端没有 `pages image` 时，用 `getPageSummary` 核对版本和渲染状态，从所需资源 URL 末段取 ID，用 `export asset <id> --output <路径>` 下载。文件扩展名与实际格式保持一致。旧服务没有 `updatePageLayers` 时，只有普通页面字段能通过 `pages edit` 修改。

## 区分继续、重试和重新提交

| 现场 | 应对 |
| --- | --- |
| `queued`、`running`、`wait_timeout`、观察中断 | 查询原 ID 再等候。要暂停某项用 `pauseRunningJob`，传 `job_id`。暂停队列影响所有待执行任务，不能代替暂停当前任务。 |
| `paused` | 确认用户要继续后调用 `resumePausedJob`，默认沿用原快照。用户明确要切换且原普通或高质量翻译还有请求时，先保存并核对同模式的卡，再传 `{"useCurrentTranslationChannel":true}`。仍是同一个任务。校验失败就修配置，不能改为从头跑。 |
| `interrupted` | 确认 Worker 恢复，按服务允许的状态调用 `continueInterruptedJob`，传原 `job_id`。 |
| `completed_with_errors` | 只重试失败项用 `jobs retry-failed <job_id> --input retry.json`。沿用原快照传 `{"strategy":"original"}`。使用现有设置传 `{"strategy":"current"}`。只有使用当前设置的文字或生图翻译任务才支持再加 `"pageIds":["…"]`，限该任务仍为最近失败记录的页面。 |
| `failed` | 先修原因。确认整项适合重跑后用 `jobs retry-all <job_id> --input retry.json`（`retryFailedJob`），传 `{"strategy":"current"}` 或 `{"strategy":"original"}`。检查是否会重复扣费或覆盖后续编辑。两种重试都会创建新任务，跟踪新 `jobIds`。 |
| `cancelled` | 尊重取消。用户要求接着做时，重新检查已保存页面，限定剩余范围。 |
| 产物缺失或过期 | 先核对原任务与 `artifacts`，缺导出文件通常只需重导。旧超分图在底图变化后失效，仅重跑受影响页的超分。 |

## 导入失败、漏页和重页

- 扫描压缩包本身也算一个任务项，不能把失败项序号当页码。先用 `chapters pages` 对照相对文件名清点已落库页面。重试读取的是服务端保留的原压缩包，输入损坏或已过期时只上传修好的缺页，再核对页序和页面 ID。
- 页数相符仍怀疑重页时，下载可疑页的 `source`，比较画面或哈希。相同画面可能是原作重复页，别自动去重。
- 用户指定替换某页时先核对改稿和备份。换原图会重置该页的框、图层和成品，影响关联分析。用 `ops call replacePageSource --params '{"page_id":"…"}' --input replace.json --file file=correct.png`，文件内容 `{"baseSourceRevision":1}` 取最新 `sourceRevision`。读回原图，核对页 ID、页序和相邻页。

## 防止重复扣费或覆盖修改

- `request_unknown` 或写请求掉线时，先查目标资源有无落地。可幂等重放的写操作只能对**同一服务、同一操作、同一目标和相同请求内容**复用原 `--idempotency-key`，CLI 也可能在错误详情里给出该键。修改参数、换页或新意图用新键。没有幂等支持的创建、生成或发消息操作尤其要先读回。
- `revision_conflict` / 409 时保留本次意图，重读页面和图层。用原快照、当前值、拟改值三方比较。目标已达到就结束；仅无关字段变化时在最新版本重算范围和偏移、重新预览。目标文本、位置、父组或图层本身有冲突时展示差异再决定，不把旧请求只改版本硬写。相对移动尤其要避免执行两次。
- `idempotency_conflict` 表示不同请求用了同一个键，先找原结果。423 或活动操作冲突时查持锁任务，任务完成后重新读版本。不要手动改数据库、清锁或取消别人的任务。
- 译图没有更新时查 `getPageRenderStatus`，仅 `ready` 且 `renderedRevision == documentRevision` 时核收译图。`stale` / `rendering` 等待，`not_rendered` 查是否已有可画内容，`awaiting_repair` / `repair_failed` 查修复任务和掩膜，`render_failed` 查字体和对应错误。已写入的编辑不要重发。
- 401/403 核对服务地址、账号、许可和浏览器租约。404 查实例、所有权、ID 或操作是否挂载。422 对照 `ops describe`、模型能力、安装状态与版本。相同错误再次出现且条件没有变化时，停止重复请求，报告已保留成果、未完成范围和下一步。
