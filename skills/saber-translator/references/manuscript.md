# 接手已有译稿

先看稿件和代表页，确认要照稿嵌字、校对还是补译。只嵌字就保留措辞、标点与有意分行。局部缺译按委托补齐，未获授权时保留原字或留待确认，别让消字擦掉未接手的原文。

## Saber 导出的同章文件

`export text <chapter_id> --output text.json` 可交接文字。回传文件应保留原 ID、版本和校验和，只改约定字段，如 `translated_text`。先预览同一文件，核对变化字段和冲突，再提交确认的页。

```sh
chapters import-text <chapter_id> text.json
chapters import-text <chapter_id> text.json --pages 2 5 --apply
```

需要逐条看变化时用 `ops call previewChapterTextImport --params '{"chapter_id":"…"}' --file file=text.json --output preview.json`。`image_translation` 表示当前成品是整图，旧文字层不能代表当前画面。省略 `--pages` 表示整份，冲突页先按最新画面核对差异，勿强改版本。提交后按[任务结果](first-pass.md#等待与接续)接着做。

## 另有干净底图

新工程同时有带字原稿和干净图时，[导入](prepare.md#导入)带字原稿，保留网页审稿左侧的原字。逐页核对页序、尺寸和裁切。对齐的干净图在排字前用 [`place` 图层](layers.md#试排与保存)置入，`center` 取画布中心，`scale` 为百分比。例为 1200×1800 的同尺寸底图。

```json
{"baseRevision":1,"edits":[{"op":"place","name":"干净底图","center":[600,900],"scale":100}]}
```

用读取的实际版本，`pages edit-layers <page_id> --input edits.json --image clean.png --brief` 保存。用新版校样核对原图和干净图，勿盖住旧工程的文字层。只有干净图才直接作原稿导入。

## 其他来稿

用宿主的文档阅读能力查看文本、表格或图文对照，保留工作表、页眉与段落的对应。读不了原格式时请用户另存为可读文本。跨工程稿、普通 JSON 和非标准稿都按内容对照。

1. 先从文件名、封面、页码和有辨识度的台词定位，抽查中段、末段和缺页处。读[原稿和框](self-translation.md#取原稿和框)，用原句、发言人和位置匹配。缺一行时重新找下一处能对上的内容，别让后面全错位。
2. 一句跨泡按语意和原顺序拆排，多句一框先分清发言人。多出的行回查手写字、小注、漏框或译者备注。不能可靠定位的单列说明。
3. 直接按[本轮框号嵌字](self-translation.md#按框写稿)。已有干净底图就按原作定位，缺框用 `add` 放字，不重复检测消字。带字后对照用户稿与原作[逐页审阅](proofreading.md)。
