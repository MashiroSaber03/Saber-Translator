# 1　创作准备

先核对要续的原作、从哪里接、用户给定的设想、篇幅、语言、交付格式及需要停下来确认的节点。用户只交原稿时，沿用原作读序和表现形式，对白用委托语言。只依据用户提供或授权的资料，不搜索原作后续剧情。

新委托按[导入说明](../prepare.md#导入)导入提供的文件夹、压缩包或 PDF，多话保持章节与页序。用 `chapters pages <chapter_id>` 核对原稿总数、顺序。用户指定已有书或工程时，用 `books list`、`chapters list <book_id>` 定位原书。同名旧续作和排字副本不能当作本次原稿。续写不用翻译配置、OCR 或去字。

```sh
continuation status <book_id> --settings book-settings.json
```

先看 `ready`、`missing`、已有工程与采用页。只核对委托会用到的模型。

- 已有资料。带原画、草图或裁片绘制与重绘用 `imageEdit`（图生图）。仅在没有任何图像输入时才用 `imageGen`。只改剧本、分镜、排字或导出，无需绘制。
- 缺原作分析。现有分析流程需要 `vlm` 读图、`chat` 汇总、`embedding` 建索引。只缺时间线就只需 `chat`。

按 `settings.selected` 的 `onlineModelId` 对照 `cards` 的能力和密钥状态。单有供应商名不能确认已绑定。缺卡先核对[设置](../connection.md#核对模型卡)。只有一张符合能力且获授权的卡可直接选用，涉及未授权的服务或费用先确认。不试画探测。

`book-settings.json` 仅是本书完整配置的副本。确需切换时只修改对应项，如 `imageEdit` 填入图生图卡的 `{"provider":"供应商","onlineModelId":"卡 ID"}`，保留其余配置和版本。用 `settings apply --input book-settings.json` 保存，换新文件名复查。不要修改全局设置或索要密钥。

进入[读原作](source.md)。
