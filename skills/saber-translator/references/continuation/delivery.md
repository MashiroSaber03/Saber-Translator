# 8　交付、意见返修与下一话

用 `continuation status <原书ID>` 确认当前话与已审的版本相同，采用页与计划页一一对应。检查已有文件时直接从 `export check` 开始，对照排字章节的最新带字图。需要新导出才按[共用操作](../continuation.md#共用操作)提交 `{"kind":"export","format":"pdf"}` 或 `zip`，取完成任务 `artifacts` 里的 `assetId`。

```sh
export asset <asset_id> --output final.pdf
export check final.pdf --output printed --max-side 1200
review link <排字章节ID>
```

PDF 直接按顺序打开 `printed` 里的编号图片，页数和纸张尺寸看同一条命令的输出。`--max-side` 只控制校样长边，省略时为 1800 像素，无需另找工具重复渲染。ZIP 用 `export check final.zip` 核对文件顺序和尺寸。

核对实际页数、采用画面、对白及返修页。只交用户要求的成品，附审稿链接、未解决问题和后续可接手的工程信息。说明网页对照的是本话底图和带字成品，可以按页填写意见，保存后再通知 Agent。

## 反馈返修

按审稿链接里的章节 ID 读取意见。接手当前话也可从 `continuation status <原书ID>` 查 `typesettingChapterId`。先用 `review feedback <排字章节ID>` 按 `pageId` 核对留言对应的画面与版本。对白回[排字](lettering.md)，画面回[审阅](review.md)。仅改涉及的页，复看受影响的连续段落，换文件名交付完整新版。保留原工程、校样、采用记录和用户意见。

## 继续下一话

用户委托下一话时，先核对当前话每页的采用版本和最终对白，实际阅读结尾。用 `ops call startNextContinuationEpisode --params '{"book_id":"…"}' --input next.json --output next-draft.json`，文件包含当前 `projectId` 和工程 `baseRevision`。确认新话号与工程 ID，回[读原作](source.md)看继承的已采用结尾与造型。复用已有分析。不要把未采用稿、待修改的预案当作前情。
