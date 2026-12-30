# 角色工坊

## 先定位角色或已有卡

`getStudioIndex` 按 `book_id` 查已有卡。`getStudioCandidates` 核对 `available`、`reason`、姓名、别名和相关页。已有增强时间线直接复用（包括 Agent 发布的分析），缺资料先看[漫画分析](analysis.md)。查人和建空稿无需重跑分析，另行生成或聊天才按需核对模型与授权。用户提供现成卡时用 `importStudioDocument`，保留原件。

## 生成与修改

```sh
ops call createStudioDocument --params '{"book_id":"…"}' --input card.json
```

创建只得到草稿。`candidateId` 取候选的 `characterId`，手建用 `title`。

| 类型 | 设置 | 生成后检查 |
| --- | --- | --- |
| 剧情卡 | `design.kind=story`，按需设置 `setting`、`playerRole`、`direction` | 用户身份、事件触发、拒绝和改道空间 |
| 人格卡 | `design.kind=personality`，`design.nameMode` 用 `original`、`custom` 或 `unbound`。自定义名写顶层 `title`，新身份和背景写 `design.direction` | 描述、开场、示例和世界书有无带入未选身份、背景与偏好 |

按授权决定 `usePages` 是否回看原作。人格默认纯粹人格，自选时 `design.facets` 传所需维度的完整集合。

- 纯粹人格涵盖 `temperament, reasoning, values, emotions, speech, social, conflicts`。
- 人格与习惯另加 `catchphrases, habits, interests, preferences`。
- 完整还原再加 `skills, appearance, identity, history, relationships`。

读 `getStudioDocument` 的 `revision` 和 `status.frozen_sections`。用 `generateStudioDocumentSection` 传 `document_id` 和 `{"baseRevision":1,"section":"full"}`，版本取实际值。已有卡只重做用户指定的部分，如 `greetings`、`identity`、`lorebook`。等 `ops wait` 后读回，手改用 `updateStudioDocument` 保留其余内容。

## 交付与聊天

- **导出**。用当前版本执行 `validateStudioDocument`，再用 `exportStudioDocument` 指定 `document_id` 和 `format`，支持 `v3`、`v2`、`png`、`worldbook`。核对文件、姓名、开场和世界书。只有实际导入目标客户端才报告导入通过。
- **只问工坊助手**。`streamStudioAgent` 传 `document_id` 和 `{"content":"…"}`，核对 `done` 与成功结果。临时问答不会自动改卡或存会话。
- **继续聊天**。先查 `getStudioChatState`。已有会话直接继续。新建用 `createStudioChatSession`、`baseIndexRevision` 和可选 `greetingId`。`createStudioChatMessage` 传 `session_id`、`baseSessionRevision` 和 `content`。等操作完成，再读 `getStudioChatSession` 确认真实回复。
- **重生成与记忆**。核对要改变的消息链，再用 `regenerateStudioChatMessage` 或 `editStudioChatMessageAndRegenerate`。中止用 `abortStudioChatOperation`。记忆和世界书诊断用 `previewStudioChatPrompt`，主动摘要用 `summarizeStudioChatSession`。导入时按接口取相应 `If-Match`，区分卡片、会话和索引版本。
