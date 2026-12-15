# 校对与视觉排版

## 先分清用户的委托

- “看看哪里有问题”只读，给页码、框号、原句、建议和理由。需要演示时先做临时预览。
- “你帮我校对、排好、导出”由 Agent 看图和核文，在授权范围内直接修正确定的问题。原图看不清、人物指代或双关无法消歧时保留原稿并标出疑点。
- “用 Saber 的 AI 校对”先检查校对轮次、视觉模型和已有译文，按指定页提交 `proofread`。等新版本后再做下面的目检。避免为同一批内容重复付费。

## 一次完整校对

1. 记录书、章节、页码与 ID、`documentRevision`、原译文和目标范围。整章改稿先用 `export text` 备份，图层改动按需备份原工程。用 `getBookTranslationConstraints` 读术语和不翻译项。依 `readingOrder` 或默认框序连读上下文，同一个词区分人名、称呼、拟声词。跨框对白合起来理解，按原框 ID 回填。
2. 每页取 `pages get <page_id>`，用 `pages image <page_id> source --output original.png` 及 `pages image <page_id> translated --revision <n> --output before.png` 下载原图和当前成品。确认实际查看了图片，有疑问再看 `clean` 底图。无法查看时只报告文本检查，说明视觉部分未验证。
3. 对照原文、画面和已保存译文，标出漏译、重复、否定和数字误读、人物称谓错位、错框、漏框。原文识别错时先定位到原图；需要重读某个框时用 `createPageOperation`，例如参数 `{"page_id":"…"}`、请求体 `{"kind":"bubble_ocr","baseRevision":7,"bubbleId":"…"}`，再 `ops wait`。单框取色、翻译用 `bubble_color`、`bubble_translate`。这些操作会写回，读回新版本再编辑。
4. 先看整页阅读节奏，再放大可疑气泡。核对是否压边、断句割裂、遮脸、行列错向、颜色对比不足、遮盖未消干净。区分原字残留、译文字形和拟声词。必要时下载 `getPageTranslatedTextOverlay`，参数用 `page_id` 和 `revision`。参考[图层指南](layers.md)的墨迹边界和预览。原图坐标用左上为原点，2× 成品上的测量要除以实际比例。旋转框、描边和斜向文字不能只凭矩形相交判定溢出。
5. 先保住语义与角色说话方式，按词组和呼吸断行，再微调字号、行距和位置。避免为容纳一句长译文缩小整章文字。对话框的阅读顺序和图层叠放独立。按用户要求保留竖排数字、漫画标点和局部强调。
6. 只改授权且确认的框，同页可一次提交。提交后读回新版本，取对应 `translated` 成品复看改动处和相邻内容。反复不改善、遇到冲突或有不确定的内容时，依据[恢复指南](recovery.md)停下相应修改，保留其他已核实成果。报告实际覆盖页数、修改位置和遗留疑点。

## 写回方式

常规文字和几何改动用 `pages edit <page_id> --input changes.json`。每条变更在同一批内用唯一 `clientMutationId`，不把整个旧文档发回去。

```json
{
  "baseRevision": 7,
  "mutations": [
    {"op":"patch","clientMutationId":"line","bubbleId":"<框 ID>","fields":{"translatedText":"等一下，\n还有一件事。"}},
    {"op":"patch","clientMutationId":"size","bubbleId":"<另一框 ID>","fields":{"fontSize":28,"lineSpacing":1.1}}
  ]
}
```

- 真实换行在 JSON 字符串中写成 `\n`。局部替换混排文字优先用 `replace` 和 `style` 图层操作。不要沿用旧文本的 `richText` 字节长度，也不要把普通编辑侧栏的显示上限当成画布字号。
- `coords` 是 `[左,上,右,下]`。只需要改阅读顺序时，传 `{"baseRevision":7,"mutations":[],"readingOrder":["<框2>","<框1>"]}`，包含所有现存气泡 ID 各一次。恢复自动顺序传 `null`。
- 字号适配用 `ops call calculatePageTextFit --params '{"page_id":"…"}' --input fit.json`，文件含当前 `baseRevision` 和 `bubbleIds`。按 ID 核对返回的 `items[].fontSize`，经确认再 patch。测量只给建议；整框改字号会改变局部字号，混排时先看选区。
- 一页没有文字图层时，先检查 `getPageSummary` 的 `isImageTranslation`。生图翻译的字已在成品像素内，修改旧文字层可能替换整张成品。若为普通页缺框，优先按需检测，或用 `ops describe createPageBubble --request-only` 补单框，避免为一个漏框重做整章。
- 交付时写明实际复核的文字和版面，附新成品或文件路径。如用户只让校对，不改书籍全局术语表或模型配置。
