# 3　构思与剧本

从上一幕的后果写起。围绕人物当下的动机，想清本话发生什么变化、由谁的选择推动、在哪里收束。尊重用户给定的走向和既有剧本。

明确指定页数就照做。未指定时先看原作一话通常有多长、每页容纳多少动作和对白、如何停顿和翻页。只有一话就参考这一话，样本多时区分常规篇和加长首话、特别篇。四格看段子数量，长条看滚动段落和停顿。结合本次故事容量、画面留白和生成成本决定篇幅，记一句理由。不要套工程默认值、固定比例或硬凑原作页数。

## 更新配置

用 `continuation status <book_id>` 取 `revision` 和完整 `config`。写 `config.json`，外层为 `baseRevision` 和 `config`。按需改 `pageCount`、`direction`、`styleReferencePages`、`sourcePage`（原书页码）和 `editableDialogue`。新作优先独立排字。接手已有工程时，缩短篇幅会删除超出页数的分镜和画稿，仅在用户明确要求删减时缩短。

```sh
ops call updateContinuationProject --params '{"project_id":"…"}' --input config.json --output saved.json
```

## 写作与保存

有用户剧本或自己已构思好的剧本，直接写 `script.json`，字段为 `baseRevision`（取 `scriptRevision`，未建为 0）及 `content`。开头写共用要求，每页用独立的「第 N 页」开头，写动作、说话人、原句、重要道具和换装。保存用：

```sh
ops call updateContinuationScript --params '{"project_id":"…"}' --input script.json
```

需要工作台起稿时，改用[续写任务](../continuation.md#共用操作) `{"kind":"script"}`，再用 `continuation proof <book_id> --output script` 读 `script.md`。不用两边各生成一次。

通读情节、人物反应、知情范围和对白，检查页数、节奏和结尾。先定稿再[拆分镜](boards.md)。改整份剧本会使已有分镜过期，排字阶段的小改动直接改对应文字。
