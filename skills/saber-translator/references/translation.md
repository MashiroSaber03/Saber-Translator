# 从目录到交付

## 先找到正确的页面

1. `books list` 读 `items`，`chapters list <book_id>` 读 `chapters`，按书名、章节名、页数及原文件名消除同名歧义。接着已有工作就复用同一章，避免再次导入。
2. 新建时分别用 `books create --input book.json` 和 `chapters create <book_id> --input chapter.json`，两个文件都以 `{"title":"…"}` 起步。导入前检查目录中是否包含翻译成品或多个章节。目录导入会递归打包支持的图片，需分章时按各章目录分别导入。
3. `chapters import <chapter_id> <目录或压缩包>`，按返回的 `jobIds` 逐个等候。保留原相对文件名，默认使用已保存的文字样式，确有需要再传 `--style <文件>`。用 `chapters pages <chapter_id>` 读取 `items`。有 `nextCursor` 就用 `ops call listChapterPages --params '{"chapter_id":"…","cursor":123}'` 继续，或用 `"all":1`。按 `ordinal` 核对顺序和 `logicalSourcePath`，用户的页码转成页面 `id`。
4. 用新版 CLI 的 `ops call getTranslationBootstrap --params '{"bookId":"…","chapterId":"…"}'` 核对该章设置记忆、书籍术语表、不翻译规则、当前任务和目标语言。两项都不传会进入快速工作区。旧客户端未对该接口脱敏，只用 `getBookTranslationConstraints` 和 `settings get` 分别查询。检查是否已有手工改稿、已完成页或生图结果，避免覆盖用户劳动。

## 选择处理路径

使用 `jobs submit <种类> <chapter_id> --input request.json`。下例的 ID 换成真实 ID。只处理部分页面时限制 `pageIds`，整章才省略它。不同种类的请求结构不同。

| 请求 | 种类 | 请求体 |
| --- | --- | --- |
| 只检测 | `detect` | `{"pageIds":["…"]}` |
| 仅去字，保留可继续编辑的底图 | `remove-text` | `{"pageIds":["…"],"executionMode":"sequential"}` |
| 独立 2×，优先当前干净图，否则原图 | `upscale` | `{"pageIds":["…"]}` |
| 普通翻译，跳过完成页 | `translate` | `{"config":{"mode":"standard","skipCompleted":true},"pageIds":["…"]}` |
| 图文联合高质量翻译 | `translate` | `{"config":{"mode":"hq"},"pageIds":["…"]}` |
| 对已有译文按保存的轮次做 AI 校对 | `translate` | `{"config":{"mode":"proofread"},"pageIds":["…"]}` |
| 图生图直接翻译，成品为整图 | `translate` | `{"config":{"mode":"image"},"pageIds":["…"]}` |

- 指定翻译后在 2× 底图排字时给普通或高质量任务的 `config` 加 `"upscale2x":true`。需要并行时用 `executionMode:"parallel"`。多章/多书用 `createTranslationJobBatch`，传 `config` 和 `chapterIds` 或 `bookIds` 二选一，核对返回的 `skipped`。
- 开跑前确认[模型和服务](custom-translation.md)满足相应路径。首次批处理可先在授权范围内试一页，核对语言、漏框、修复和样式，再处理剩余页。高质量任务保留相邻页的上下文，避免逐页拆散整批。
- 逐个检查 `jobs wait` 的 `items`、`failedItems` 和 `progress`，对照提交页数。部分失败时按[恢复与诊断](recovery.md)只处理受影响页。校对见[视觉排版](proofreading.md)。

## 用户要你自己翻译时

读 `pages get <page_id>` 和 `pages image <page_id> source --output source.png`。结合原图、上下页、说话人、书内术语和目标语言，按 `readingOrder` 中的气泡 ID 或默认 `ordinal` 阅读。对缺少可靠原文的框先核图，必要时用已授权的单框 OCR。没有检测结果且用户允许，先检测；要消除原字时单独检查干净图与修复范围。

逐框保存原文和译文的 ID 对照。按[校对与视觉排版](proofreading.md)写入 `translatedText`，只在用户要求校正原文时改 `originalText`。这样可以由 Agent 自己完成翻译，保留用户排版和术语。别再提交一次整章翻译覆盖它。若用户只要翻译稿或不允许写回，交付按页、按框标识的对照稿即可。

## 交付文件

- 单页看最终译图用 `pages image <page_id> translated --revision <文档版本> --output out.png`。单页分层 PSD 用 `pages psd <page_id> --output page.psd`。文本备份用 `export text <chapter_id> --output text.json`。回导先用 `previewChapterTextImport` 检查匹配和差异，再用 `commitChapterTextImport` 传确认的页面。
- 批量用 `export chapter <chapter_id> --input export.json`，例如 `{"format":"zip","imageFormat":"png","preserveOriginalFilenames":true}`。可选 `cbz`、`pdf` 或指定 `pageIds`。下载独立超分图加 `"imageSource":"upscaled"`，底图变更后先核对 `upscaledUrl` 是否仍有效。
- 等导出任务完成，从任务的 `artifacts[]` 按类型取 `assetId`，用 `export asset <asset_id> --output <新路径>` 下载。核对压缩包条目、页数、顺序和样张，PDF 核对实际页数。只下载成品时不要重复翻译或超分。
