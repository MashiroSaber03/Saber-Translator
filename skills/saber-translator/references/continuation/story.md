# 3　构思与剧本

## 先想一话，再定页数

尊重用户的走向和已有剧本。自由创作时，从结尾留下的可能性里选一条值得画的。想象人物各自会怎么做，别人如何接招，接下来又因此发生什么。变化可以很轻，读者应能从场面里感受到。新发展让它在这一话发生，别把它写成原作已有的经历。

按场面试排。哪些信息能一眼交代，哪些反应需要停一拍，哪里值得翻开下一页看？把只重复同一信息的讨论压紧，给真正发生的事、人物表演和有意味的静景留空间。

有指定页数就在篇幅内取舍。否则参照原作的常规话长、画格密度和对白量，结合上面的试排决定页数，简记理由。只有一话就看这一话，多话时区分加长首话、特别篇与常规篇。四格看段子，长条看滚动节奏。遵守用户预算，工程初始值和原稿页数都不限定新作。

## 更新配置

用 `continuation status <book_id>` 取 `revision` 和完整 `config`。写 `config.json`，外层为 `baseRevision` 和 `config`。按需改 `pageCount`、`direction`、`styleReferencePages`、`sourcePage`（原书页码）和 `editableDialogue`。新作优先独立排字。接手已有工程时，缩短篇幅会删除超出页数的分镜和画稿，仅在用户明确要求删减时缩短。

```sh
ops call updateContinuationProject --params '{"project_id":"…"}' --input config.json --output saved.json
```

## 写作与保存

把剧本写到 `script.md`。开头简记全话要沿用的称呼、关系、场景和表现方式。每页另起一行写「第 N 页」，写出能画出来的动作、说话人、对白原句、字效和必要的衔接。人物的打算、迟疑或反差能从画面读出时，省下解释它们的台词。

接手已有稿，用 `continuation proof <book_id> --output script` 读回 `script.md`，沿稿修订。

从承接处连读整话。人物知道这些事吗，会这样做吗？换个人说这句话还一样吗？让转折成立的条件，读者从哪一格能看出来？压紧重复的铺垫和解释。对上配置页数后，用 `continuation status` 的 `scriptRevision`（新稿为 0）保存新写或修改的稿子。

```sh
continuation save-script <project_id> --revision <scriptRevision> --input script.md
```

记下返回的版本，进入[分镜](boards.md)。改整份剧本会使已有分镜过期，局部调整直接改对应分镜或排字。
