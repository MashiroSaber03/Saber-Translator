# 2　检查本章设置

```sh
chapters info <book_id> <chapter_id>
ops call getBookTranslationConstraints --params '{"book_id":"…"}'
```

先看 `chapter.settingsMemory` 的覆盖项，缺项沿用 `defaults`。核对目标语言、普通翻译 `translation` 或高质量翻译 `hqTranslation` 的模型卡、术语、禁译项和 `activeJobs`。

## 按正文选 OCR

| 正文 | 优先选择 | 何时调整 |
| --- | --- | --- |
| 日文，特别是竖排和假名 | 已装的 `manga_ocr` | 混排或个别框识别不准时，再对问题框重读。 |
| 中文、英文及常规拉丁字母 | 清晰正文或资源紧时用 `paddle_ocr` | 变形、小字、混排且设备有余量时考虑 `paddleocr_vl`。 |
| 韩文、俄文等基础字库不覆盖的文字 | `paddleocr_vl` | 资源紧时顺序跑。没有合适的本地模型时，仅用获授权的视觉 OCR。 |

选 VL 时指定 `paddleOcrVl.sourceLanguage`，如 `korean`、`russian`、`english`。混合识别限 `manga_ocr` 与 `48px_ocr` 互补，选 Paddle 或主副相同时关闭本章 `hybridOcr.enabled`。需要判断设备余量或切换模型时读 [connection.md](connection.md)。

## 核对已导入的页面

选一张正文用 `pages get <page_id>`，从 `pageStyleDefaults` 核对实际继承的样式和修底方式。`newPageStyle` 只表示新页默认值。核对 `textDetector`、掩膜 `preciseMask` 和 `parallel`。常规修底适用已装的 LaMa 漫画，复杂背景留到精修时[局部处理](retouching.md)。自动断句沿用全局开关 `aiLineBreaks`，不写入章节记忆。

## 必要时调整本章

设置合适就直接读 [translation.md](translation.md)。需要调整时注意 `updateChapterSettingsMemory` 会替换整份章节记忆。以当前 `chapter.settingsMemoryRevision` 作 `baseRevision`，在原记忆上合并所需改动，保留其他字段，不复制全局设置或凭据。以下仅示范原记忆为空、混合识别已关闭的情况。

```json
{"baseRevision":1,"payload":{"ocrEngine":"manga_ocr"}}
```

```sh
ops call updateChapterSettingsMemory --params '{"chapter_id":"…"}' --input chapter-settings.json
```

记录临时调整前的值及保存后的版本，复读本章确认，再进入 [批量初翻](translation.md)。提交任务时冻结这些设置，OCR 和修底方式不写入任务的 `config`。
