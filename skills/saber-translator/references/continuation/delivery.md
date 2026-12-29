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
- **放下剧本，按读者看到的画面连读。** 从原作结尾接到 `printed` 里的第一页，按顺序读完每页。能否看懂谁做了什么、是谁在说话、翻页后的反应为何成立？看不懂的地方回到[审画](review.md)或[排字](lettering.md)。改后复看新版和相关段落，再核对新文件。

交付用户要求的文件，附审稿链接、原书续写工作台 `/insight/continuation?book=<原书ID>` 和未解决的问题。告诉用户可在网页上对照底图和成品逐页留言，保存后通知你返修。

## 按反馈返修

```sh
review feedback <排字章节ID>
```

1. `/review/<chapter_id>` 指向排字章节。用 `continuation` 中的 `sourceBookId`、`projectId` 和 `episode` 核对原书和话号。若工作台已切到下一话，在意见指向的章节内编辑并按[章节导出](../delivery.md#导出成品)交付。
2. 按当前页码取 `chapters review <chapter_id> --pages <页码…> --with-bubbles --with-checkpoints --output feedback`，核对 `pageId`。`pageChanged` 表示留言后改过，先看最新图，跳过已解决的内容。只改相关处。
3. 复看受影响的页和衔接，按上文核验整话。换新文件名交付，保留意见和审稿链接。

## 继续下一话

切换前读完本话结尾。查历史话引用的原作，可用 `continuation source <旧工程ID> --output earlier`，分镜和画稿写入仍用当前话。有排字章节就看最新带字成品，否则看采用画稿。`previous.png` 只含末页画稿，不含独立排字和图层精修。`previous.json` 保存切换时的结尾，之后若返修了上一话，回看改过的页再承接。

用 `ops call startNextContinuationEpisode --params '{"book_id":"…"}' --input next.json --output next-draft.json`，文件含当前 `projectId` 和工程 `baseRevision`。确认新话号与工程 ID，回[读原作](source.md)看继承的结尾和造型。
