# 3　Saber 批量初翻

整话精翻默认提交一次普通翻译。用户指定高质量翻译时，第一条命令加 `--input '{"config":{"mode":"hq"}}'`，保留已设批大小与相邻页上下文。

```sh
jobs submit translate <chapter_id>
jobs wait <翻译任务ID> --brief --timeout 120
```

Saber 完成检测、OCR、翻译、修底、排字和保存。对 `jobIds` 里的任务分别等待，中途查进度用 `jobs status <任务ID> --brief`。整章任务结束后核对 `counts`、失败和跳过页。缺页或超时读 [recovery.md](recovery.md)。缺授权或渠道时报告阻塞，不改成整章去字手译。

有临时配置时，任务结束后重读 `chapters info`，确认没有其他改动再按 [本章设置](configuration.md) 恢复原值。

整章译图就绪后取[逐页校样](proofreading.md)。抽查发现的错识、误擦先记页码，结合全章校样决定改法。精翻由你看图校对，无需再跑 AI 校对或并行试多个付费模型。

## 按委托选择的其他任务

用 `jobs submit <种类> <chapter_id> --input request.json`。只做部分页时加 `pageIds`，填真实页面 ID。整章才省略。

| 目的 | 种类 | 请求体示例 |
| --- | --- | --- |
| 只补未完成页 | `translate` | `{"config":{"mode":"standard","skipCompleted":true}}` |
| 用设置中的轮次校对现有译稿 | `translate` | `{"config":{"mode":"proofread"}}` |
| 图生图直接翻译为整图 | `translate` | `{"config":{"mode":"image"}}` |
| 只检测 | `detect` | `{"pageIds":["…"]}` |
| 只去字 | `remove-text` | `{"pageIds":["…"]}` |
| 只超分当前干净图或原图 | `upscale` | `{"pageIds":["…"]}` |

- 翻译、校对、检测和去字默认沿用本章的并行设置。简报的 `progress.executionMode` 显示实际模式。需要临时覆盖时，翻译用 `config.executionMode`，单独去字用顶层 `executionMode`。
- 普通或高质量翻译需要 2× 底图时，给 `config` 加 `"upscale2x":true`。补翻时 `skipCompleted` 只跳过当前版本已有完整译图的页，全部完成就不用再提交。
- 多章或多书可用 `createTranslationJobBatch`，传 `config` 和 `chapterIds` 或 `bookIds` 二选一，检查 `skipped`。按页数、批大小和校对轮次控制费用。
- 仅当用户明确指定你自译时，按原图、`readingOrder` 或默认框序，结合上下页和术语翻译。只要文字稿就交付逐页逐框对照稿，需要写回时读 [revision.md](revision.md)。
