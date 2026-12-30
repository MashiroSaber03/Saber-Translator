# 4　分镜、参考与草图

## 从剧本到画格

有定稿或草图先按它的读序、分格、动作与对白落到逐格数据，只补缺项。自行创作时按场面连着设计几页。跨话的戏把上话末页和本话开场放在一起看。关键一刻让读者先看见、跟人物一起发现，还是等反应过后才揭晓？用取景、格与格之间的变化和翻页来安排。连续动作可拆开或只画最传神的一瞬。若按整栏读完再换栏，或靠纵向留白控制节奏，按实际读序编格号，绘制时讲清读法。

按定稿逐格写分镜。用 `continuation status <book_id>` 取版本。`boards.json` 的三个顶层字段是 `baseRevision`（工程的 `revision`）、`scriptRevision`（剧本修订号）和 `pages`（分镜页数组），可按场面分批保存。

- 每页写 `ordinal`（从 1 起）、`storyText`（本页情节）、`continuityText`（前后衔接）、`characters`（出场者姓名数组）、`scene`、`readingOrder`（rtl 或 ltr）和按阅读顺序排列的 `panels`。`scene` 会交给画师，也决定共用哪些布景和道具参考。按画面实际环境命名，需要不同布景时分开，页内切景在对应格写明。
- 每格写 `action`、`frame`、`figures`、`dialogue`。把神态、景别、动作和画外发声写入 `action`，让画面不靠台词也能传情。反打时交代镜头朝向和人物身后的景物，连续动作让人看清变化前后的状态。
- `figures` 从远到近，每人写 `character`、`box` 和 `facing`（left、right、front、back）。`dialogue` 按读序，每句写 `speaker`、`text`、`direction`（horizontal 或 vertical）和 `box`。无人或无字时相应数组留空。
- 格框、人物、对白都用整页 0–1000 的 [左, 上, 右, 下]，对白避开脸和关键动作。配草图独立排字时，画内发言人沿用本格人物名或已绑定的别名。画外声和心声要与画内发言区分，未对应到本格人物的对白留无尾框。

**区分气泡和画面字。** 独立排字时，每条 `dialogue` 都会在草图上占一个气泡。直接落在画面上的标题、拟声和手写字按用途放。要随画生成，把原句、落点和笔势写在该格 `action`。准备后排，把格号、原句和位置记在 `continuityText`，`action` 只交代留白和动势。[排字时](lettering.md)从 `panels.md` 取回字稿。

```sh
ops call createContinuationStoryboards --params '{"project_id":"…"}' --input boards.json
```

只提交尚未创建的页，混入已有页会整批拒绝。已有分镜直接看校样并[按页修改](#按页保存)。Saber 根据分镜生成草图。

## 对照原图选参考

**画风。** 第一张画风参考决定横、竖或方形画幅，选符合本话版式的正文页。再按需补足不同景别和画法，留意抢眼的旁人、旧装和布景可能被带入。把[工程配置](story.md#更新配置)里的 `styleReferencePages` 调成实选数量，缺额会从承接处往前自动补。

用 `ops call updateContinuationReferences --params '{"project_id":"…"}' --input refs.json --output refs-saved.json` 保存工程 `baseRevision` 和按优先顺序排列的原页 `assetIds`。

**场景和道具。** 需要固定时在同一请求里给出完整 `sceneReferences`。每项写 `kind`（location 或 prop）、`scene`（同名页使用，留空则全话共用）、`name`（说明取什么）和 `assetId`。物品现在何处、在谁手里写进当前格的 `action`。

**人物。** 从校样 `project.json` 的 `characters` 查档案，按原页核对姓名与外观。遇到 `unlinkedCharacters` 先看是否只是称呼不同，用 `updateContinuationCharacter` 补别名。需要建档用 `createContinuationCharacter`，在 `payload.description` 里记辨认特征与原页。常驻人物关联造型，方便下次接手。新登场的人物可在 `action` 里交代外观，无需借用原作裁片。

**造型。** 从校样或 `ops call listContinuationForms --params '{"project_id":"…"}'` 查本话已有造型，合适就复用。延续同一场景时，对照承接处核对衣着和随身物。裁片保留可辨认的特征，避开旁人的脸和与当前造型冲突的旧装。换装页写 `"outfitChanges":{"人物名":"新衣的可见特征"}`，后续页沿用到下次变化。

用户提供定稿造型图可直接上传。需要原图裁片时，按 `source.json` 中的原图 `width`、`height` 换算像素，依次传左上角 X、Y 和宽、高。打开裁片核对后再绑定。

```sh
pages image <原页pageId> source --region X Y W H --output cast.png
ops call createContinuationForm --params '{"character_id":"…"}' --input '{"name":"造型名","payload":{}}'
ops call uploadContinuationFormReference --params '{"form_id":"…"}' --input '{"baseRevision":1}' --file file=cast.png
```

上传用造型的 `formId` 和当前 `revision`。不同服装分开保存。创建分镜或[按页修改](#按页保存)时，都能用 `characterFormIds` 将人物 ID 映射到选定的造型 ID。

## 绘制前看图

```sh
continuation proof <book_id> --with-references --output boards
```

`continuation status` 的 `needsReference` 提示缺图的人物，按本话需要补图。从 `references.md` 逐一打开已选图，对照逐格台本 `panels.md` 的换装说明核对造型。

对照 `script.md` 和台本，从 `review.md` 打开每页草图。P 是画格，字母对应人物。按格号和句序检查蓝框是否落在预期的画格、人物旁。

顺着视线读，能否看出动作变化、分清说话人、在恰当的时机看到重点？相似构图可用于停顿和对比，若只剩轮流说话，回看原作怎样画类似的戏。核对带框对白和画面字各有去处。

## 按页保存

`project.json` 含各页 ID、人物造型和历史版本。复制页码对应的 `0001.json` 等文件，保留 `baseRevision` 和完整 `payload`，修改相应字段。过期页按最新剧本修订，确认定稿后去掉 `staleReason` 并将 `status` 设为 `ready`。

```sh
ops call updateContinuationPage --params '{"page_id":"…"}' --input edited.json --output saved-page.json
```

改完给 `continuation proof` 加 `--pages <页码…>` 重新取校样复看。核对 `status` 中各页 `board` 都已就绪，进入[绘制](draw.md)。
