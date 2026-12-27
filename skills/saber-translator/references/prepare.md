# 1　看稿与导入

用 `status` 核对服务和本地模型。打开封面、几页正文和一处难排画面，辨认语种、读序、正文和装饰字。留意哪些颜色、箭头或位置用来区别人物、说明图片或串联对白。连接或模型有问题读 [connection.md](connection.md)。

## 导入

每话只导入一份原稿。目录会递归导入图片，工作文件和成品放在原稿目录外。为新委托新建书，不接手同名旧稿。

```sh
books import "原稿目录、PDF 或压缩包" --title "书名" --chapter "篇名"
jobs wait <导入任务ID> --brief --timeout 120
```

PDF 可直接导入。原稿有密集小字时，先看一页在默认 144 dpi 下能否辨认。确需更高分辨率，可用宿主的 `pdftoppm` 按合适分辨率转成顺序图片后导入该目录。记下原 PDF 路径供[导出](delivery.md)保留纸张尺寸。

导入自动继承项目的文字样式。只有用户指定整章样式时才用 `--style` 覆盖，局部排版在[精修](revision.md)时处理。

记录 `bookId`、`chapterId` 和 `jobIds`，逐个等完。多章仅首章建书，后续用 `chapters create <book_id> --input '{"title":"篇名"}'` 和 `chapters import <chapter_id> "下一章目录"`。中断按 [恢复指南](recovery.md) 接续。

## 已有工程与页序

接手已有工程按指定 ID，或用 `books list`、`chapters list <book_id>` 定位，保留现有译稿和手工排版。两种来源都用 `chapters pages <chapter_id>` 核对数量、`ordinal` 和 `logicalSourcePath`。分页时用 `ops call listChapterPages --params '{"chapter_id":"…","all":1}'`。新稿进入 [配置](configuration.md)，已有初稿进入 [逐页审阅](proofreading.md)。
