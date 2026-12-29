# 3　按约定制作初稿

有稿先[核对稿件](manuscript.md)，你负责翻译的部分走[看图自译](self-translation.md)。不同来源分开处理，接手时先看[工程进度](prepare.md#已有工程与页序)。

## Saber 批量初翻

整章普通翻译用下方命令。高质量在第一条加 `--input '{"config":{"mode":"hq"}}'`，沿用本章批大小和相邻页设置。Saber 完成检测、OCR、翻译、修底、排字和保存。

```sh
jobs submit translate <chapter_id>
jobs wait <任务ID> --brief --timeout 120
```

## 按委托选择的其他任务

用 `jobs submit <种类> <chapter_id> --input request.json`。只做部分页时，在请求顶层写 `"pageIds":["页面ID", "…"]`。整章才省略。普通、高质量和消字都能沿用已检测的框。批量翻译会重做 OCR，需要保留校订原文或已有译文时按框接手。

| 目的 | 种类 | 请求体示例 |
| --- | --- | --- |
| 分批翻译选定页 | `translate` | `{"pageIds":["…"],"config":{"mode":"standard"}}` |
| 按已配轮次做 AI 校对 | `translate` | `{"config":{"mode":"proofread"}}` |
| 直接生成带字整图 | `translate` | `{"config":{"mode":"image"}}` |
| 只检测 | `detect` | `{"pageIds":["…"]}` |
| 消字并保留框 | `remove-text` | `{"pageIds":["…"]}` |
| 只超分干净图或原图 | `upscale` | `{"pageIds":["…"]}` |

普通或高质量翻译需要 2× 底图时给 `config` 加 `"upscale2x":true`。`skipCompleted` 跳过本版已出译图的页。半译页可能已出图，先按框检查。多章可用 `createTranslationJobBatch`，传 `config` 和 `chapterIds` 或 `bookIds`，核对 `skipped`。

## 等待与接续

对返回的每个 `jobIds` 等待完成，用 `jobs status <任务ID> --brief` 查进度、实际并行方式和 `counts`。失败、跳过或超时先[查任务](recovery.md)。不重复提交或擅自改用其他渠道。

有临时设置时，任务结束后重读 `chapters info`，仅恢复自己改过且值未再变化的项。消字后去[按框写稿](self-translation.md#按框写稿)。带字初稿就绪后统一[逐页校对](proofreading.md)，无需再跑模型校对。
