# 7　独立排字与精修

用原书 ID 和实际话号同步采用画稿。后续编辑和网页审稿用返回的排字 `chapterId`。换稿后检查原文字层的位置。标为「含字画稿」的页按成图审阅，别改其他版本的文字层。

```sh
ops call openContinuationTypesetting --params '{"book_id":"…"}' --input '{"episode":1}'
chapters review <chapter_id> --with-bubbles --output lettered
```

## 逐页看带字图

按 `lettered/review.md` 打开每页整图和文字近照。左为底图，右为成品。先读右图，再用 `panels.md` 核对说话人、音效和画面字。分批出图时，用底图文件名核对分镜页，用当前排字页码改稿，补页后重取校样。

- **读序与归属。** 从气泡读到尾尖、人物和反应，画外声会不会被当成画中人在说？`pendingDialoguePages` 只报未放入的文字。即使为空，也要找空泡、字压在人物或道具上、重复叠字。
- **读感。** 看气泡主体的留白，和同一场面比较字号、字重、横竖方向和语气。读实际换行，留意专名被拆开、末尾孤字和标点。整组位置看[框和整块对齐](../layers.md#普通文字与阅读顺序)，长短行列是否齐头再看 `inlineAlign`。

## 改对白或做局部精修

**直接画入的字。** 对照定稿逐句核字、顺序和发言人。错字局部修底后补字层，涉及画面才回[审画](review.md)重绘。先看已有字，不再整页叠排。

**独立对白。** 按[校样框号改稿](../revision.md#先落实整章对白)，框号以本轮 `dialogue.jsonl` 为准。待排句保存在原文栏，在原框补 `translatedText`，按实际画面给 `coords` 原图像素的左、上、右、下。换句或分行可直接写字符串。确实没框再补字。补字后回读新版 `dialogue.jsonl`，与画面读序不符时用 `readingOrder` 调整。

```sh
chapters revise <chapter_id> --review lettered --input changes.json
```

**修画面。** 先留[检查点](../layers.md#检查点与回退)。气泡尾、短线或网点可用[独立层补线、仿制和遮挡](../retouching.md#需要精确取笔画补线或遮挡时)。画面里重复出现的图像可从已核实的那页用 `pages image <page_id> source --region X Y W H --output part.png` 取无字裁片，在目标页置入、变形和遮挡。按[图层试稿](../layers.md#试排与保存)看合成效果再提交。需重绘回[审画](review.md)。

**画面字。** 按分镜核对随画生成的字和需要后排的字。用 `fonts list` 选本地字体，在[画面预留处建字层](../lettering.md#原位补字和局部旁译)。标题看构图、字距和层次，拟声和手写字顺着声源、力度和动势排。按需用[字形变换](../lettering.md#先排字形)和[描边等字效](../lettering.md#再做字效)拉开对比。已有合适的层就沿用。只用本地编辑工具，跳过翻译、模型修底和智能字体匹配。

保存出图后取新版校样，复看改过的整页、近照和关联页。更差就恢复原参数或同页检查点。确认采用版本、待排句和画面字已落实，带着最终校样去[连读和交付](delivery.md)。
