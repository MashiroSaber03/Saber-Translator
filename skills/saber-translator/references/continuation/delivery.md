# 8　连读、交付和接手

## 核对实际成品

用 `continuation status <原书ID>` 确认工程、话号、页序与采用版本。接手或改稿后取最新整话校样。本轮已有且未改动可沿用。核验已有文件直接用下方 `export check`。

```sh
chapters review <排字章节ID> --with-bubbles --output approved
```

按[共用操作](../continuation.md#共用操作)提交 `{"kind":"export","format":"pdf"}` 或 `zip`，在完成任务的 `artifacts` 取 `assetId`。

```sh
export asset <asset_id> --output final.pdf
export check final.pdf --review approved --output printed
review link <排字章节ID>
```

- ZIP 同样检查。`--review` 用整话校样，按文件顺序核对续写 PDF 或无损图片包的原尺寸画面。`differentPages` 为空表示逐页相符。若有差异，先查缺页、顺序和版本。`--max-side` 只改变预览尺寸。
- **放下剧本，按读者看到的画面连读。** 从承接处接到 `printed` 第一页，按顺序读完每页。能否看懂谁做了什么、是谁在说话、翻页后的反应为何成立？有问题回到[审画](review.md)或[排字](lettering.md)。改后复看新版和相关段落，再核对新文件。

记下本话工程、排字章节、审稿入口和成品。多话或交接时按读到的最终版本更新[连载笔记](story.md#连载笔记)。台词或画面变了，别把剧本里的旧意思、猜测或未画出的情节记成事实。约定范围内还要画就[继续下一话](#继续下一话)，否则[整单交付](#整单交付)。

## 按反馈返修

```sh
review feedback <排字章节ID>
```

1. `/review/<chapter_id>` 指向排字章节。用 `continuation` 中的 `sourceBookId`、`projectId` 和 `episode` 核对原书和话号。若工作台已切到下一话，在意见指向的章节内编辑并按[章节导出](../delivery.md#导出成品)交付。
2. 按当前页码取 `chapters review <chapter_id> --pages <页码…> --with-bubbles --with-checkpoints --output feedback`，核对 `pageId`。`pageChanged` 表示留言后改过，先看最新图，跳过已解决的内容。只改相关处。
3. 复看受影响的页和衔接，按上文核验整话。若改动影响后文，核对后续成品并更正当前工程的连载笔记，超出委托的改动先说明。换新文件名交付，保留意见和审稿链接。

## 继续下一话

从最新带字成品承接，未排字才看采用画稿。`continuation source` 的 `previous.json` 记录切话时的剧本和结尾，`previous.png` 只有末页画稿。切话后有返修，按排字章节 ID 用 `chapters review` 回看改过的页。查旧话引用的原作用 `continuation source <旧工程ID> --output earlier`。

实际制作下一话时，先查最新话号，已有新稿就接手。当前话任务结束且每页都有采用稿，用 `ops call startNextContinuationEpisode --params '{"book_id":"…"}' --input next.json --output next-draft.json`，文件含当前 `projectId` 和工程 `baseRevision`。确认新话号、工程 ID 和继承的造型，再回[剧本](story.md)。换戏或重登场，已有资料不够就按笔记找回[原作段落](source.md#带着什么去写)，对照表现方式和人物依据。

## 整单交付

多话按顺序连读成品，尤其看看换话时人物知道什么、动作和情绪接不接得上，有没有反复交代或跳过必要的变化。最后停在约定的地方。长稿沿用逐话通读结果，连看接缝和远处的呼应。若不同场面逐渐同一版式、语气或画法，和原作比一段，看是否损失了戏。

按话号整理。要合订时，按读序列出本次核过的各话，如 `export merge-pdf 01.pdf 02.pdf --output 合订.pdf`，用 `export check 合订.pdf` 核对页数和顺序。返修后用最新分话文件重合。

附约定的成品、各话审稿链接、原书续写工作台 `/insight/continuation?book=<原书ID>` 和未解决的问题。告诉用户可逐页留言，保存后通知你返修。
