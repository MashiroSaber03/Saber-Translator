# 2　检查翻译配置

看新稿用 `models bindings local translation` 同时查处理设置和普通翻译卡。高质量把 `translation` 换成 `hqTranslation`，自行翻译只需 `local`。已有章节加 `--chapter <book_id> <chapter_id>` 看本章实际绑定。已知工作方式就只查它用到的[模型](connection.md#核对模型卡)。

按会执行的步骤检查。单独消字只在 `removeTextWithOcr` 开启时执行 OCR，留意是否会发送图片给在线服务。已校对过原文或要求不识别时，确保本章 `removeTextWithOcr` 关闭。只用已有底图排字不需要检查检测、OCR 或修复模型。

## 开工时核对章节

```sh
chapters info <book_id> <chapter_id>
ops call getBookTranslationConstraints --params '{"book_id":"…"}'
```

核对目标语言、术语、禁译项和 `activeJobs`。按 `models bindings … --chapter` 返回的实际设置决定用哪些模型。`chapters info` 的 `defaults` 是默认值，`chapter.settingsMemory` 是本章覆盖项。

## 按正文选 OCR

| 正文 | 优先选择 | 何时调整 |
| --- | --- | --- |
| 日文，特别是竖排和假名 | 已装的 `manga_ocr` | 混排或个别框识别不准时，再对问题框重读。 |
| 中文、英文及常规拉丁字母 | 清晰正文或资源紧时用 `paddle_ocr` | 变形、小字、混排且设备有余量时考虑 `paddleocr_vl`。 |
| 韩文、俄文等基础字库不覆盖的文字 | `paddleocr_vl` | 资源紧时顺序跑。没有合适的本地模型时，仅用获授权的视觉 OCR。 |

选 VL 时指定 `paddleOcrVl.sourceLanguage`，如 `korean`、`russian`、`english`。混合识别限 `manga_ocr` 与 `48px_ocr` 互补，选 Paddle 或主副相同时关闭本章 `hybridOcr.enabled`。48px 的安装 ID 是 `ocr_48px`。

## 核对已导入的页面

选代表页用 `pages get <page_id>`，从 `pageStyleDefaults` 核对实际字体和修底方式。不同来源或样式分开看。`newPageStyle` 只表示新页默认值。常规修底可用已装的 LaMa 漫画，复杂背景按需[局部处理](retouching.md)。沿用掩膜、并行及全局断句设置。

需要检测时，`textDetector` 的 `default`、`ctd`、`yolo` 对应 `detector_default`、`detector_ctd`、`detector_yolo`，后两者也用 Default 掩膜。启用辅助检测或细化时另看 `detector_yolo` 或 `saber_yolo`。需要超分才看 `upscaleModel`。缺项按[本地模型管理](connection.md#设备和本地模型)处理。

## 必要时调整本章

设置合适就进入[制作初稿](first-pass.md)。`updateChapterSettingsMemory` 会替换整份章节记忆。以当前 `chapter.settingsMemoryRevision` 作 `baseRevision`，在原记忆上合并所需改动，保留其他字段，不复制全局设置或凭据。以下仅示范原记忆为空、混合识别已关闭的情况。

```json
{"baseRevision":1,"payload":{"ocrEngine":"manga_ocr"}}
```

```sh
ops call updateChapterSettingsMemory --params '{"chapter_id":"…"}' --input chapter-settings.json
```

记录临时调整前的值及保存后的版本，复读本章确认。提交任务时冻结这些设置，OCR 和修底方式不写入任务的 `config`。
