# 4　分镜、参考与草图

## 从剧本到画格

先从剧本挑出影响后页的主要人物，查已有造型和代表原页。把「长什么样」和「这一场穿什么」落实到[人物与造型](#对照原图选参考)，把「此刻怎么演」留给分镜。性格能解释他为什么这样做，不必写成每次出场都一样的神态。

有定稿或草图先按它的读序、分格、动作与对白落到逐格数据，只补缺项。自行创作时按场面连着设计几页。跨话的戏把上话末页和本话开场放在一起看。关键一刻让读者先看见、跟人物一起发现，还是等反应过后才揭晓？用取景、格与格之间的变化和翻页来安排。连续动作可拆开或只画最传神的一瞬。若按整栏读完再换栏，或靠纵向留白控制节奏，按实际读序编格号，绘制时讲清读法。

按定稿逐格写分镜。用 `continuation status <book_id>` 取版本。`boards.json` 的三个顶层字段是 `baseRevision`（工程的 `revision`）、`scriptRevision`（剧本修订号）和 `pages`（分镜页数组），可按场面分批保存。

- 每页写 `ordinal`（从 1 起）、`storyText`（本页情节）、`continuityText`（前后衔接）、`characters`（出场者姓名数组）、`scene`、`readingOrder`（rtl 或 ltr）和按阅读顺序排列的 `panels`。`scene` 会交给画师，也决定共用哪些布景和道具参考。按画面实际环境命名，需要不同布景时分开，页内切景在对应格写明。
- 每格写 `action`、`frame`、`figures`、`dialogue`。把景别、动作、神态和画外发声写入 `action`。关键反应落在谁身上，哪一瞬最传神？眼神避开、重心后移、旁人突然停手，或原作常用的夸张变形，都可以带出戏。按读者该看见的细节选镜头，反打交代朝向和身后景物。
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

**人物。** 从校样 `project.json` 的 `characters` 查档案，按原页核对姓名与外观。遇到 `unlinkedCharacters` 先看是否只是称呼不同，用 `updateContinuationCharacter` 补别名。需要建档用 `createContinuationCharacter`，在 `payload.description` 里记稳定辨认特征与原页。常驻人物关联造型，客串可直接在 `action` 里交代。

**造型。** 从校样或 `ops call listContinuationForms --params '{"project_id":"…"}'` 查本话已有造型，合适就复用。换装页写 `"outfitChanges":{"人物名":"新衣的可见特征"}`，后续页沿用到下次变化。

**选长期参考。** 优先用用户定稿或清楚的原作裁片。长图、多人图裁到看清脸型、眉眼、发束和标志物，旧装不符只取脸。若只看得到一次特殊动作或表情，找另一场能补足的角度或状态，用 [`continuation sheet`](review.md#人物对照) 合在一起。同一格放大两次仍只说明一种画法。

原图裁片按 `source.json` 的原图 `width`、`height` 换算像素，依次传左上角 X、Y 和宽、高。打开核对后再绑定。

```sh
pages image <原页pageId> source --region X Y W H --output cast.png
ops call createContinuationForm --params '{"character_id":"…"}' --input '{"name":"造型名","payload":{}}'
ops call uploadContinuationFormReference --params '{"form_id":"…"}' --input '{"baseRevision":1}' --file file=cast.png
```

上传会替换该造型的参考底图，用 `formId` 和当前 `revision`。不同服装分开保存。创建分镜或[按页修改](#按页保存)时，都能用 `characterFormIds` 将人物 ID 映射到选定的造型 ID。

## 需要补设定时

原创常驻人物、新造型或特殊形态缺少可复用画面时，才考虑在授权内补画。用已核实的原画或首稿，按缺口选自然状态的面部近景，或能交代体型、衣饰与背面的全身三视图。干净背景，避开当场的道具和姿态。与依据并看，年龄、五官、比例或画法变了就别拿它替代原画。

- 宿主绘制前用 `ops describe importContinuationFormImage --request-only` 核实支持候选入库。旧后端可留本地并随稿交接，或把确认的图上传到新造型，保留原资料。
- Saber 绘制用[共用任务](../continuation.md#共用操作)提交 `{"kind":"character_sheet","formId":"…"}`，取该造型的参考底图生成三视图。

宿主出图用第一条命令存为候选。两路都从 `listContinuationForms` 查看 `imageVersions`，缺本地图时按 `assetId` 导出。选定后用第二条，版本号和 `baseRevision` 换成实际候选版本及最新造型修订号。

```sh
ops call importContinuationFormImage --params '{"form_id":"…"}' --input '{"baseRevision":2}' --file file=design.png
ops call adoptContinuationFormImageVersion --params '{"form_id":"…","version":1}' --input '{"baseRevision":3}'
```

采用图优先于参考底图。切话后核对新造型与实际用图，旧话候选留在原话。

## 绘制前看图

```sh
continuation proof <book_id> --with-references --output boards
```

从 `review.md` 逐页打开草图与对应参考（旧版见 `references.md`）。校样缺项或 `continuation status` 提示 `needsReference` 时，主要人物回查补图，新人物或客串可用设计说明。标有「核对换装」时，以 `panels.md` 中该人物最近一次换装为准，旧图仍可参考长相。

对照台本连读草图，P 是画格，字母对应人物。核实随身物、动作衔接、蓝框归属和画面字去处。读者能否分清说话人，在恰当的时机看到重点？相似构图可用于停顿和对比，若只剩轮流说话，回看原作怎样画类似的戏。

## 按页保存

`project.json` 含各页 ID、人物造型和历史版本。复制页码对应的 `0001.json` 等文件，保留 `baseRevision` 和完整 `payload`，修改相应字段。过期页按最新剧本修订，确认定稿后去掉 `staleReason` 并将 `status` 设为 `ready`。

```sh
ops call updateContinuationPage --params '{"page_id":"…"}' --input edited.json --output saved-page.json
```

改完给 `continuation proof` 加 `--pages <页码…>` 重新取校样复看。核对 `status` 中各页 `board` 都已就绪，进入[绘制](draw.md)。
