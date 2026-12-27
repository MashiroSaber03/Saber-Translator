# 漫画续写

## 确认从哪里接

`ops call getContinuationProject --params '{"book_id":"…"}'` 查 `ready`、`missing`、`activeRunId` 和 `project`。缺分析或时间线先读 [analysis.md](analysis.md)。无工程才用 `syncContinuationAnalysis` 初始化。已有工程比较 `sourceRunId`，保留用户选定的创作依据。

修改配置用 `updateContinuationProject`，传 `project_id`、最新 `baseRevision` 与完整 `config`。核对承接页、参考页、页数、方向和独立对白。方向可留空。确认出图、审片和返工在授权范围内。

## 按委托推进

```sh
ops call createContinuationRunJob --params '{"book_id":"…"}' --input run.json
```

| 目标 | 请求或操作 | 核对结果 |
| --- | --- | --- |
| 整话自动创作 | `{"kind":"chapter"}` | 完成后清点已采用页和未解决问题 |
| 只写故事、分镜 | `script`，修订用 `updateContinuationScript`，分镜用 `pages` | 人物、情节、构图和对白读序，不额外生图 |
| 原作参考与造型 | `references`、`listContinuationForms`，定妆用 `character_sheet` 和 `formId` | 人物、场景和服装与剧情一致 |
| 试画或审片 | `{"kind":"images","ordinals":[1],"compositionGuide":true}`，只审片用 `review` | 按页查看真实画面，按审片结果与预算决定是否 `repair` |
| 局部重绘 | `kind=images`，`ordinals` 指定一页，`redraw` 内填 `version`、`box` 和 `instruction` | 对照前后，`activateContinuationPageImageVersion` 采用选定版本 |

每次任务完成都读回工程和版本。生成候选与正式采用分开核对。

## 排字、导出与下一话

- 独立对白用 `openContinuationTypesetting`，核实 `chapterId`、`pendingDialoguePages` 和 `pageId`，按 [revision.md](revision.md) 精修并复看。
- `{"kind":"export","format":"zip"}` 或 `pdf` 导出，下载并核对采用版本、页数和顺序。
- 用户要求续下一话时，先核对已采用的结尾和未完成页。用 `startNextContinuationEpisode` 传当前 `projectId` 和 `baseRevision`，读回新 `episode` 与工程 ID。
