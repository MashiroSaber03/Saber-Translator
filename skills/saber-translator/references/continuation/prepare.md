# 1　创作准备

先核对要续的原作、从哪里接、用户给定的设想、篇幅、语言、交付格式及需要停下来确认的节点。用户只交原稿时，沿用原作读序和表现形式，对白用委托语言。只依据用户提供或授权的资料，不搜索原作后续剧情。

已有原书链接或 ID 就直接用，只有书名时用 `books list` 定位。新原稿按[导入说明](../prepare.md#导入)导入文件夹、压缩包或 PDF。用 `chapters list <book_id>`、`chapters pages <chapter_id>` 核对原书章节、页数和顺序，排除同名旧续作和排字副本。续写不用翻译配置、OCR 或去字。

```sh
continuation status <book_id>
```

查看 `ready`、`missing`、已有工程和采用页。只写剧本、改字或导出时跳过绘制准备。

## 选择绘制方式

用户指定了渠道或模型就按指定执行。未指定时，优先用能接收参考图并返回可读取图片文件的宿主工具。宿主缺少所需能力时用已授权的 Saber 生图服务。指定方式不可用、额度不足或需要新的付费授权时，保留成果，请用户确认后再换。

宿主绘制前看 `canImportArtwork`。为真且原作资料齐全时，无需配置 Saber 模型。旧 CLI 没有此字段时，用 `ops describe importContinuationPageImage --request-only` 核实。若为假或接口缺失，先告知用户更新并重启当前连接的 Saber 后端，单独更新 Skill 无法导入画稿。等接口可用或用户选定其他渠道后再画。

## 需要 Saber 模型时

用 `continuation status <book_id> --settings book-settings.json` 核对本次需要的模型。

- Saber 绘制。带原画、草图或裁片的绘制与重绘用 `imageEdit`（图生图）。仅在没有任何图像输入时才用 `imageGen`。
- 新建工程缺资料。原作分析用 `vlm` 读图、`chat` 汇总、`embedding` 建索引。单独补时间线只用 `chat`。

按 `settings.selected` 的 `onlineModelId` 对照 `cards` 的能力和密钥状态。单有供应商名不能确认已绑定。缺卡先核对[设置](../connection.md#核对模型卡)。只有一张符合能力且获授权的卡可直接选用，涉及未授权的服务或费用先确认。不试画探测。

`book-settings.json` 仅是本书完整配置的副本。确需切换时只修改对应项，如 `imageEdit` 填入图生图卡的 `{"provider":"供应商","onlineModelId":"卡 ID"}`，保留其余配置和版本。用 `settings apply --input book-settings.json` 保存，换新文件名复查。不要修改全局设置或索要密钥。

进入[读原作](source.md)。
