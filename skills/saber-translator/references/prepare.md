# 1　看稿与准备

看封面、代表性正文和难排画面，辨认语种、读序、正文与装饰字。留意颜色、箭头和位置怎样区分人物或串联对白。有工程先[核对已有成果](#已有工程与页序)，有译稿先看对应关系和允许润色的范围。

新翻译按[实际配置](configuration.md)、篇幅和能否看清原文推荐做法。用读者的语言讲清差别，例如长篇且服务已配好时可以这样问。

> 这本对白多，我建议用你配好的翻译服务批量出初稿，我再逐页对照精修，速度快些，会用到服务商额度。也可以由我直接看图翻，Saber 去字排版，主要花当前会话额度。你想用哪种？

按实际情况改写。只要文字稿就不用去字。确定开工后沿[精翻清单](translation.md)继续。

## 导入

需要用 Saber 处理图片或用户要求建工程时才导入。新委托每话只导一份，不接手同名旧稿。目录会递归导入图片，工作文件和成品放在原稿目录外。

```sh
books import "单张图片、原稿目录、PDF 或压缩包" --title "书名" --chapter "篇名"
jobs wait <导入任务ID> --brief --timeout 120
```

PDF 可直接导入。原稿有密集小字时，先看一页在默认 144 dpi 下能否辨认。确需更高分辨率，可用宿主的 `pdftoppm` 按合适分辨率转成顺序图片后导入该目录。记下原 PDF 路径供[导出](delivery.md)保留纸张尺寸。

导入自动继承项目的文字样式。只有用户指定整章样式时才用 `--style` 覆盖，局部排版在[精修](revision.md)时处理。

记录 `bookId`、`chapterId` 和 `jobIds`，逐个等完。多章仅首章建书，后续用 `chapters create <book_id> --input '{"title":"篇名"}'` 和 `chapters import <chapter_id> "下一章目录"`。中断按 [恢复指南](recovery.md) 接续。

## 已有工程与页序

已知书籍时用 `chapters list <book_id>` 找章节，`chapters pages <chapter_id> --brief` 核对页码 `ordinal` 和原文件名 `logicalSourcePath`。长篇用 `--start 21 --limit 10` 分段查，`nextCursor` 之后还有页。页号从 1 开始，任务请求的 `pageIds` 用 `id`。看未翻译的原画用 `chapters review <chapter_id> --source-only --pages 1 2 --output sample`，页码以空格分开。

结合 `detectionState`、`hasClean` 和 `pages get <page_id> --brief` 看已有框、原文和译文。`previewIsClean` 表示预览仍是底图，`ready` 只说明出图完成。核实手工改过、半译或整图翻译的页，划清哪些页能批处理，哪些只补缺项。按[本次入口](translation.md#从哪里开始)接手。
