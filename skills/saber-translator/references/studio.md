# 角色工坊

## 生成与修改角色卡

1. `getStudioIndex` 用 `book_id` 找已有卡。`getStudioCandidates` 核对 `available`、`reason`、姓名、别名和相关页。候选需要已发布的增强时间线，缺失时回到[漫画分析](analysis.md)。用户给的是现成卡时用 `importStudioDocument`，保留导入件。
2. `ops call createStudioDocument --params '{"book_id":"…"}' --input card.json`。从候选创建时取 `items[].characterId` 作为 `candidateId`。手动创建用 `title`。创建的是草稿，生成内容是下一步。
   - 剧情卡可用 `{"candidateId":"…","design":{"kind":"story","setting":"…","playerRole":"…","direction":"…","usePages":true}}`。检查玩家身份、剧情推动条件和拒绝或改道的空间。
   - 人格卡可用 `{"candidateId":"…","title":"新名字","design":{"kind":"personality","nameMode":"custom","setting":"新的职业和世界背景"}}`。命名另有 `original`、`unbound`。默认提取纯粹人格。是否回看原作页由 `usePages` 决定，会影响模型成本。
   - 自由勾选时用 `design.facets` 传所需维度的完整集合。核心为 `temperament, reasoning, values, emotions, speech, social, conflicts`。人格与习惯再加 `catchphrases, habits, interests, preferences`。完整还原再加入 `skills, appearance, identity, history, relationships`。核对开场和示例是否混入未选身份、背景或具体喜好。
3. 读 `getStudioDocument` 的 `id`、`revision`、`status.frozen_sections`。用 `generateStudioDocumentSection`，参数 `document_id` 和请求体 `{"baseRevision":1,"section":"full"}`。已有卡只重做用户选的部分，如 `greetings`、`identity` 或 `lorebook`。等 `ops wait`，重新读取文档；手动保存用 `updateStudioDocument`，按契约保留完整的文档内容和未改动部分。
4. `validateStudioDocument` 用当前 `baseRevision` 校验。导出 `ops call exportStudioDocument --params '{"document_id":"…","format":"v3"}' --output card.json`，也支持 `v2`、`png` 和 `worldbook`。核对姓名、开场、世界书和文件格式。只有实际导入了目标客户端，才报告该客户端验证通过。

## 对话、记忆和重开

- 用户只想让工坊助手给意见时，用 `streamStudioAgent` 传 `document_id` 和 `{"content":"…"}`。这是临时问答，不会自动改卡或保存会话。等到 `done` 和 CLI 成功结果再交付，需要保存事件流时用 `--output`。
- `getStudioChatState` 查 `activeSession`、`activeChatOperationId` 和 `indexRevision`。继续原会话时不要重建。新开用 `createStudioChatSession` 和 `baseIndexRevision`，需要时指定 `greetingId`。
- `createStudioChatMessage` 用 `session_id` 与 `{"baseSessionRevision":3,"content":"…"}`。先等 `ops wait`，再读 `getStudioChatSession` 的最新版本和实际回复。重新生成用 `regenerateStudioChatMessage`，改前文再生用 `editStudioChatMessageAndRegenerate`，确认要改变的消息链。需要中止时用 `abortStudioChatOperation` 指定操作 ID。
- 诊断记忆或世界书用 `previewStudioChatPrompt`，按请求处理私密对话。主动摘要用 `summarizeStudioChatSession`。导入世界书或会话前检查对应接口的 `If-Match`，不要把卡片版本、会话版本和索引版本混用。
