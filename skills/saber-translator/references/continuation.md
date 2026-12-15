# 续写工作台

- 用 `ops call getContinuationProject --params '{"book_id":"…"}'` 看 `ready`、`missing`、`activeRunId` 和 `project`。缺分析或时间线时按[原作检查](analysis.md)确认可用版本。没有工程时用 `syncContinuationAnalysis` 加空 JSON 对象初始化；已有工程先比较 `sourceRunId` 与当前分析，避免未获同意就替换创作依据。
- 在 `updateContinuationProject` 中使用 `project_id`、最新 `baseRevision` 和保留其他字段的完整 `config`。检查 `pageCount`、`styleReferencePages`、`sourcePage`、`direction` 与 `editableDialogue`。方向可以留空，想自己排字时保留独立对白。确认调用预算，特别是页数、出图、审片和返工。
- `ops call createContinuationRunJob --params '{"book_id":"…"}' --input run.json`。仅要故事或分镜时不要顺带启动生图。用户授权整话自动创作才用 `{"kind":"chapter"}`，等待完整任务，清点实际采用的页和未解决的问题。
- 逐步处理时，`script` 生成剧本，`updateContinuationScript` 修订，`pages` 制作分镜。核对角色、场景、造型、构图与对白读序。按需使用 `references` 和 `listContinuationForms` 核对原作参考，角色定妆照用 `character_sheet` 和 `formId`。每次作业完成重新读取工程及版本。
- 试画指定页用 `{"kind":"images","ordinals":[1],"compositionGuide":true}`。按页检查成品。只审片用 `review`，修正前先看采用版本与问题；局部重绘按接口传单页、对应 `version`、`redraw.box`、`redraw.instruction`。用 `activateContinuationPageImageVersion` 采用目标版本。避免将生成候选误报为已采用。对于 `repair` 先确认审片结果和再出图成本。
- 需要精修对白时 `openContinuationTypesetting`，核对返回的 `chapterId`、`pendingDialoguePages` 及 `pageId`，按[校对与排字](proofreading.md)处理，复看最终图。用 `{"kind":"export","format":"zip"}` 或 `pdf` 导出，下载任务产物，检查页数和顺序。
- 用户明确要下一话时，核对当前话已采用的结尾和未完成页。用 `startNextContinuationEpisode` 传当前 `projectId` 与 `baseRevision`，读回新的 `episode` 和工程 ID，再继续写。
