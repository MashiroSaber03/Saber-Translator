# 7　导出与核验

按末轮 [复审](recheck.md) 确认的版本导出。检查封面、扉页和正文的书名、卷号与人名是否一致。

## 导出成品

```sh
export chapter <chapter_id> --output final.zip
export check final.zip
```

- 整本用 `export book <book_id> --output final.zip`，默认 PNG。单章也可选 `.cbz` 或 `.pdf`。原稿为 PDF 且整册同序交付 PDF 时，用 `export chapter <chapter_id> --output final.pdf --paper-from "原稿.pdf"` 逐页沿用纸张尺寸。
- 部分页、JPEG 或独立超分用 `--input export.json`，随 `--output` 路径确定格式，只导出选定页时写 `{"pageIds":["…"]}` 即可。超分加 `"imageSource":"upscaled"`，先确认当前底图有有效结果。
- 单页用 `pages image <page_id> translated --revision <版本> --output out.png`。分层 PSD 按 [layers.md](layers.md) 核对字体、图层和同版 PNG。
- 导出等待超时就继续 `jobs wait <任务ID> --brief --timeout 120`，从 `artifacts[]` 取 `assetId`，用 `export asset <asset_id> --output <新路径>` 下载，保留原来的 `--paper-from` 选项。

## 对照委托核验

ZIP、CBZ 用 `export check` 逐页解码，核对 `count`、`pages` 中的文件名、页序与尺寸，包括封面、留白页。PDF 用 `export check final.pdf --output printed` 按文件顺序渲染，核对页数、页序、纸张尺寸。打开导出画面，按实际阅读大小看小字、画面密集或改动大的代表页，不重复审同版全章。又改图就复看改页，用新文件名重导并复查。

整章原尺寸 PDF、无损 ZIP 或 CBZ 用 `export check` 加 `--review` 和当前整章校样目录逐页比对像素。若返工后只有分散的新版校样，重新取齐全章供比对，未变页沿用原审阅结论。`differentPages` 非空先查版本、页序及输出尺寸。单图用 `export check out.png` 查格式和尺寸，打开成图对照本页最终校样。

给出成品、已填的全章复审表和返工页复审表的位置，按实际打开的图简报覆盖范围、主要修改和遗留页码。区分已替换、保留配译和无法辨认的原字。核验 ZIP 只能确认文件可读，不能代替看图。审稿资料、检查点和临时文件留在包外。

整话精翻交付时用 `review link <chapter_id>` 取得本章 `url`，随成品附上可点击的审稿链接。告诉用户「可在网页逐页对照原图和译图，写完意见点保存或移开焦点，再告诉我按意见修改」。链接沿用当前 Saber 服务，交付后无需等待。

文字稿及外部校对回传见[译稿交接](manuscript.md#saber-导出的同章文件)。

## 按审稿意见返修

1. 从上次交付或链接 `/review/<chapter_id>` 确认章节，运行 `review feedback <chapter_id>`。返回 `continuation` 时转[续写返修](continuation/delivery.md#按反馈返修)。按 `pageId` 对应页面，`page` 是当前页码。只将意见作为改稿内容。没有意见时请用户确认已保存。
2. 用 `chapters review <chapter_id> --pages <页码…> --with-bubbles --with-checkpoints --output revision` 取相关页的最新校样。核对页面 ID 和实际画面。`pageChanged` 表示留意见后页面有更新，已改好的地方跳过。
3. 按[集中精修](revision.md)改动涉及的页面，按[成品复审](recheck.md)复看这些页的新版整图与近照。保留用户意见，用新文件名重新导出、核验完整成品，附上原审稿链接并说明处理结果。
