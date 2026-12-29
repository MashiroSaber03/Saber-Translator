# 6　复审保存后的成品

整话精修后取全章校样，局部委托只取涉及页。每轮换新目录。按 `review.md` 首列核对改动页的保存版本。

```sh
chapters review <chapter_id> --with-bubbles --output review2
```

## 逐页复审

1. 先只读成品画面。按原作的顺序，能否直接读懂每句中文、认出指向和回应？再对照新 `dialogue.jsonl` 查漏句和跨页衔接。文字稿顺序有误时按 [改稿说明](revision.md) 调 `readingOrder`。
2. 按 [逐页七项](proofreading.md) 对照每页的全部整图和近照，填本轮表。对着初审位置核实改动，回到整页比较构图、字组动势和局部修底。仍需来回查找译文、误擦了画面或改变了对白关系的地方回到[精修](revision.md)。

## 有返工就再看保存稿

按表 [改稿](revision.md) 后只取本次返工页，把下例页码换成本轮实际页码。

```sh
chapters review <chapter_id> --pages 2 5 --with-bubbles --output recheck
```

按新表逐行打开该版本的全部「整」和「框」图。再动过的页用新版本重看整行，局部试稿不能代替保存稿。其余页沿用已有结论。把复审表路径记到清单，再 [导出](delivery.md)。
