# 7　导出与核验

按末轮 [复审](recheck.md) 确认的版本导出。检查封面、扉页和正文的书名、卷号与人名是否一致。

## 导出成品

```sh
export chapter <chapter_id> --output final.zip
export check final.zip
```

- 整本用 `export book <book_id> --output final.zip`，默认 PNG。单章也可选 `.cbz` 或 `.pdf`。原稿为 PDF 且整册同序交付 PDF 时，用 `export chapter <chapter_id> --output final.pdf --paper-from "原稿.pdf"` 逐页沿用纸张尺寸。
- 部分页、JPEG 或独立超分用 `--input export.json`，如 `{"format":"zip","imageFormat":"png","preserveOriginalFilenames":true,"pageIds":["…"]}`。超分加 `"imageSource":"upscaled"`，先确认当前底图有有效结果。
- 单页用 `pages image <page_id> translated --revision <版本> --output out.png`。分层 PSD 按 [layers.md](layers.md) 核对字体、图层和同版 PNG。
- 导出等待超时就继续 `jobs wait <任务ID> --brief --timeout 120`，从 `artifacts[]` 取 `assetId`，用 `export asset <asset_id> --output <新路径>` 下载，保留原来的 `--paper-from` 选项。

## 对照委托核验

ZIP、CBZ 用 `export check` 逐页解码，核对 `count`、`pages` 中的文件名、页序与尺寸，包括封面、留白页。PDF 用 `export check final.pdf --output printed` 按文件顺序渲染，核对页数、页序、纸张尺寸和小字清晰度。最后又改图就用新文件名重导并复查。

给出成品、已填的全章复审表和返工页复审表的位置，按实际打开的图简报覆盖范围、主要修改和遗留页码。区分已替换、保留配译和无法辨认的原字。核验 ZIP 只能确认文件可读，不能代替看图。审稿资料、检查点和临时文件留在包外。

整话精翻交付时用 `review link <chapter_id>` 取得本章 `url`，随成品附上可点击的审稿链接。告诉用户「可在网页逐页对照原图和译图，写完意见点保存或移开焦点，再告诉我按意见修改」。链接沿用当前 Saber 服务，交付后无需等待。

## 按审稿意见返修

1. 从上次交付或链接 `/review/<chapter_id>` 确认章节，运行 `review feedback <chapter_id>`。返回 `continuation` 时转[续写返修](continuation/delivery.md#按反馈返修)。按 `pageId` 对应页面，`page` 是当前页码。只将意见作为改稿内容。没有意见时请用户确认已保存。
2. 用 `chapters review <chapter_id> --pages <页码…> --with-bubbles --with-checkpoints --output revision` 取相关页的最新校样。核对页面 ID 和实际画面。`pageChanged` 表示留意见后页面有更新，已改好的地方跳过。
3. 按[集中精修](revision.md)改动涉及的页面，按[成品复审](recheck.md)复看这些页的新版整图与近照。保留用户意见，用新文件名重新导出、核验完整成品，附上原审稿链接并说明处理结果。

## 仅在交接外部校对稿时

1. 用 `export text <chapter_id> --output text.json` 交付文字稿。回导副本按 `bubble_id` 对应，只改 `translated_text`，保留原 ID、版本及校验和。
2. `previewChapterTextImport` 上传副本并核对 `pages[].changes`，只将已确认、`status=match` 且有变化的完整页对象放入 `confirmedPages`。
3. 用 `commitChapterTextImport` 提交，等任务完成后按 [proofreading.md](proofreading.md) 复看。已经精修的页面不要回导旧稿。
