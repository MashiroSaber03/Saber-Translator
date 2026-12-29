# 5　按本轮审阅表精修

## 先落实整章对白

从本轮 [审阅表](proofreading.md) 归并出 `changes.json`，键为页码和该轮框号 `n`。能对应原字的框，即使 OCR 全错也在原框改，保留原文和定位。仅明确需要订正原稿时用 `originalText`。误框用 `{"op":"delete"}`，被擦的画面另行取回。

逐框写差异。只改译文或分行用字符串，换字体、字号或颜色只加需要的字段。单纯移动整组字时省略 `inlineAlign`，需要改变长短行列的对齐方式时再改对应的框。

```json
{
  "2": {
    "1": "等雨停了，\n我们再走吧。",
    "4": {"translatedText": "小声点…", "fontSize": 22}
  }
}
```

漏框用 [`add`](self-translation.md#按框写稿)。一框误合多句时保留一处、调整 `coords` 并补其余框。多框误拆时保留正确框并扩大范围，删多余框。只改文字和框不会重新擦底，先对照[修底](retouching.md)检查原字和画面。

新增框保存后再用新校样核对读序。如果新补的半句在文字稿里落到页末，`readingOrder` 按读序列出该页保留的全部框号。比如只有三个框，第 3 框应接在第 1 框后面，就写 `{"2":{"readingOrder":[1,3,2]}}`。可以和改字一起提交，框号仍用改前这份校样，图层叠放不变。

接手已有成果首次改稿前用 `export text <chapter_id> --output before-text.json` 留底。下例的 `review1` 换成本轮目录。

```sh
chapters revise <chapter_id> --review review1 --input changes.json
```

- 从 `saved` 读出新版本。增删后按 `bubbleId` 追踪，重新取校样再用框号。冲突查 [恢复](recovery.md)。
- 调框用 `coords:[左,上,右,下]`，按原图像素填写。只平移用 `position` 的 `x`、`y`。用 `chapters revise --help` 查全部可改字段，混合格式和局部换字见 [文字与图层](layers.md)。测量用 `calculatePageTextFit` 传 `baseRevision` 和 `bubbleIds`。
- 整图生图翻译的字在像素中，改旧文字层不会替换成品。

## 逐页补漏和精修

密集正文可按中文调整分栏和断句，图注和留言留在所指位置。

| 问题 | 先读哪份、怎么做 | 试稿看哪里 |
| --- | --- | --- |
| 有字没框，漏译 | [原位补字](lettering.md)，对白按整句分到各泡，分开不同发言或图注 | 能否顺着画面直接读懂谁在回应谁 |
| 原字残影、误擦、图案受损 | [局部修底](retouching.md)，先分清原字与译字 | 干净图里还有没有残笔，周围线条能否接上 |
| 标题、手写字、成组音效 | [艺术字](lettering.md)，先定字形走势，再配字效 | 连读全词，比较大小、倾角、遮挡和动势 |
| 局部格式、位置、变形、叠放 | [图层试排](layers.md)，用当前版本和图层 ID | 留白、轮廓和相邻文字 |

确需重新识别单框时，用 `createPageOperation` 传 `{"kind":"bubble_ocr","baseRevision":7,"bubbleId":"…"}`。用户指定用 Saber 普通翻译服务补某个已有原文的框时，用同一接口的 `bubble_translate`。等 `ops wait` 完成后取新版。单页按 ID 改用 [pages edit](layers.md)。

同一处需要修底和排字时，先留检查点，等修底完成再用新版本排字。相似难页先在代表区域试一次原位处理，对照原图确认底纹、文字和读序再沿用做法。同页的独立修改合并预览，选定后提交同一份请求。

按最后一次保存结果记下改动页码和 `documentRevision`，进入 [成品复审](recheck.md)。
