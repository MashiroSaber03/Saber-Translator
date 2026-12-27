# 1　创作准备

先核对要续的原作、从哪里接、用户给定的设想、篇幅、语言、交付格式及需要停下来确认的节点。用户只交原稿时，沿用原作读序和表现形式，对白用委托语言。只依据用户提供或授权的资料，不搜索原作后续剧情。

按[导入说明](../prepare.md#导入)导入文件夹、压缩包或 PDF，多话保持章节与页序。用 `chapters pages <chapter_id>` 核对原稿总数、顺序。已有书用 `books list`、`chapters list <book_id>` 定位原书，避免把排字用的续写副本当原作。续写不用翻译配置、OCR 或去字。

```sh
continuation status <book_id> --settings book-settings.json
```

查看 `ready`、`missing`、已有工程与已采用页。`settings.selected` 是本书实际选项，`cards` 是可选模型卡。检查视觉分析与审片用的 vlm、剧本分镜用的 chat、有原图或草图的绘制和重绘用的 imageEdit。无任何参考的纯文生图才用 imageGen。

沿用能用的配置。旧渠道没有绑定卡时先核对[设置](../connection.md#核对模型卡)。需要补选且已有唯一符合能力、已获授权的卡，可以直接用。若选择涉及未授权的服务或费用，先确认。不要为探测而试画。

`book-settings.json` 仅是本书完整配置的副本。确需切换时只修改对应项，如 `imageEdit` 填入图生图卡的 `{"provider":"供应商","onlineModelId":"卡 ID"}`，保留其余配置和版本。用 `settings apply --input book-settings.json` 保存，换新文件名复查。不要修改全局设置或索要密钥。

进入[读原作](source.md)。
