# 7　独立排字与成品复审

确认各页已采用。用原书和本话的 `episode` 打开排字章节，后续文字编辑和网页审稿使用这里返回的 `chapterId`。

```sh
ops call openContinuationTypesetting --params '{"book_id":"…"}' --input '{"episode":1}'
chapters review <chapter_id> --with-bubbles --output lettered
```

核对 `pendingDialoguePages`、`dialogue.jsonl` 和逐页分镜。空白底图对应原图栏，带字成品对应译图栏。旧图直接含字时避免重复叠字。底图更换后重新同步，检查原有排字是否还合适。不要在续写排字章节启动翻译。

按 `lettered/review.md` 逐页打开全部整图和近照，对照最终台词检查漏字、说话人、气泡归属、字号、断句和留白。按[改字与排版](../revision.md)写改动，缺字补框，按需用[字效](../lettering.md)、[局部修底](../retouching.md)和 [PhotoCraft 图层](../layers.md)处理拟声字、标题及遮挡。

```sh
chapters revise <chapter_id> --review lettered --input changes.json
```

保存后重新取最新校样。从原作承接处连读整话带字画面，检查剧情衔接、对白语气、人物连续性和阅读节奏。记下最终文档版本。再修订时复看新版整页、近照和关联页。画面有错回[画面返修](review.md)，换图后再次核对排字。确认无待排对白和未出图的修改，再[交付](delivery.md)。
