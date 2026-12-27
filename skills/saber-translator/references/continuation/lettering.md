# 7　独立排字与成品复审

确认各页已采用。用原书和本话的 `episode` 打开排字章节，后续文字编辑和网页审稿使用这里返回的 `chapterId`。

```sh
ops call openContinuationTypesetting --params '{"book_id":"…"}' --input '{"episode":1}'
chapters review <chapter_id> --with-bubbles --output lettered
```

核对 `pendingDialoguePages`、`dialogue.jsonl` 和逐页分镜。空白底图对应原图栏，带字成品对应译图栏。旧图直接含字时避免重复叠字。底图更换后重新同步，检查原有排字是否还合适。不要在续写排字章节启动翻译。

按 `lettered/review.md` 逐页打开整图和近照，对照最终台词检查漏字、说话人、气泡归属、字号、断句和留白。按[整章改字](../revision.md#先落实整章对白)写 `changes.json`，缺字[原位补框](../lettering.md#原位补字和局部旁译)。

标题和拟声字从本地字体选字形，用[字效](../lettering.md#再做字效)和 [PhotoCraft 图层](../layers.md)处理。需要补线或遮挡时用[仿制和画笔](../retouching.md#需要精确取笔画补线或遮挡时)。这里只借用编辑工具，不启动识别、字体匹配或模型修复。

```sh
chapters revise <chapter_id> --review lettered --input changes.json
```

保存后重新取最新校样。从原作承接处连读整话带字画面，检查剧情衔接、对白语气、人物连续性和阅读节奏。记下最终文档版本。再修订时复看新版整页、近照和关联页。画面有错回[画面返修](review.md)，换图后再次核对排字。确认无待排对白和未出图的修改，再[交付](delivery.md)。
