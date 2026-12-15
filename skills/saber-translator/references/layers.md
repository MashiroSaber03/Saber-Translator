# 操作画布和图层

## 查看、试排、确认

1. `pages get <page_id>` 读文本、业务字段及 `documentRevision`。`pages layers <page_id>` 获取同版本图层，第一行最靠上，`parent` 表示上级组。按 `bubbleId` 关联文字框，图层操作用数值 `id`，不能用框号、图层行号或气泡 UUID 代替。检查父组显隐、图层锁和原图大小。
2. `bounds` 是原图像素的 `[x,y,宽,高]`，空层可能为 null；文字框的 `coords` 是 `[左,上,右,下]`。画布原点在左上，向右和向下为正。原图和画布尺寸固定。要在 2× 预览中向左移 12 像素，在本页移动 -6。
3. `pages layers <page_id> --layer <id>` 读单层的特效栈和 `visualBounds`。后者是开启此层、脱离剪贴关系后，含描边、阴影、蒙版的可见范围。核对画面遮挡要看合成图。要比较方案，用同一个版本分别写 A、B 两份 `edits`，各用一次 `pages preview <page_id> --input edits.json --output draft.png`。预览为原尺寸，不保存。加 `--region 30 60 480 230` 看这一区域，加 `--layer <id>` 单看某层或组的透明底图。省略 `--input` 看当前稿，可用 `--revision` 固定版本。
4. 用户只要预览时交付草稿即可。确认后用 `pages edit-layers <page_id> --input edits.json --idempotency-key <本次唯一键>` 提交选定的原请求。同一批按顺序执行，失败不提交，成功只递增一次版本。使用返回的 `document.documentRevision` 运行 `pages image <page_id> translated --revision <新版本> --output final.png`。增删、复制或重排后重读图层和阅读顺序。冲突处理见[恢复指南](recovery.md)。

示例中 11 是已核对的文字层，原文为“等等我”。把“等等”换成“请等”，给新文字着色，再将整层向左移。替换真实 ID、版本和对应文字区间。

```json
{
  "baseRevision": 6,
  "edits": [
    {"op":"replace","layerId":11,"range":[0,2],"text":"请等"},
    {"op":"style","layerId":11,"range":[0,2],"color":"#94322B","size":26},
    {"op":"move","layerId":11,"dx":-4,"dy":0}
  ]
}
```

## 选择操作

查 `ops describe updatePageLayers --request-only` 获取当前契约。一批 1–64 项，后面的操作以此前操作后的内容为准。`layerId:"last"` 指向**本批最近创建或复制**的图层。下一批要用读回的真实 ID。

| 操作 | 用途 |
| --- | --- |
| `replace` | 文字层按 Unicode 码点、从 0 起、左闭右开替换。换行也占一个位置。相同起止位置是插入，空字符串可删字。对同一原文改多处可从末尾向前。 |
| `style` | 选区样式或整层样式。支持 `size`、`color`、`tracking`、`fauxBold`、`fauxItalic`、`underline`、`verticalOrientation`。竖排方向可选 `auto`、`combined`、`upright`。省略 `range` 作用于整层。 |
| `set` | 按需给 `name`、`visible`、`opacity`、`fill`、`blend`、`clipped`。透明度和填充 0–1。隐藏不等于删除或从翻译上下文移除。 |
| `move` / `transform` | 移动传整数 `dx` 和 `dy`，注意链接图层可能跟随。变换绕内容中心，传百分数 `scaleX`、`scaleY` 或角度 `rotate`。改文本框宽高、方向用普通页面的 `coords`、`textDirection`。 |
| `reorder` | `layerId` 移到 `target` 层的 `above`、`below` 或组的 `into`，用 `position` 指定。只想改变取文顺序时改 `readingOrder`。 |
| `create` / `duplicate` / `delete` | 新建具名 `raster` 或 `group` 层，复制指定层可传新名称。优先隐藏要比较的旧层。删除组会影响子层，删除文字层会删除对应框。修复背景仅允许显隐或复制。 |
| `paint` | 画到新的独立像素层，如 `{"op":"paint","newLayer":"补线","points":[[20,30],[80,32]],"color":"#282828","size":3,"hardness":1}`。已有像素层改用 `layerId`，局部擦除用 `erase:true`。二者不能同时指定。 |
| `place` | 把用户提供的素材作为嵌入式智能对象放置，如 `{"op":"place","center":[620,880],"scale":70,"name":"标识"}`。预览和提交都要传相同的 `--image logo.png`，每批一张 PNG、JPEG 或 WebP，最大 128 MiB，按 EXIF 方向放置。 |
| `command` | 调用本页可用的 PhotoCraft 命令，如 `{"op":"command","command":"type.warpText","layerId":11,"params":{"style":"arc","bend":12}}`。 |
| `effect` | 按当前效果序号和类型只改一项，如 `{"op":"effect","layerId":11,"index":1,"kind":"stroke","params":{"size":4}}`。 |

## 发现 PhotoCraft 命令

`pages commands <page_id>` 列出此版本开放的命令。用 `pages commands <page_id> --layer 11 --filter stroke` 查参数、可用状态和禁用原因。查某一类如 `--filter type.`。状态表示此刻选中该层的条件，依赖选区或复制缓冲的操作要在同一批先创建选区或复制。

- `scope` 为 `canvas`、`create` 时不填目标。为 `text`、`pixel`、`shape` 或 `layer` 时在操作外层填 `layerId`。原生命令文档中提到的 `layer`、`layers` 不放进 `params`。字体改用 `fontId`。只提交页面命令，文件不传服务端路径。
- 文字变形与特效见[封面与艺术字](lettering.md)，选区、图层蒙版、补线与去字见[拟声字与局部修复](retouching.md)。只想改译文、OCR、阅读顺序或框坐标时走[普通编辑](proofreading.md)。

## 回退与交付

修复底图或大幅改版前，用 `pages checkpoint <page_id> --output before.zip` 一次备份工程、页面字段、阅读顺序、检测状态和掩膜。核对返回的 `documentRevision` 与准备修改的版本一致。底图修复中先等它完成。备份超过 128 MiB 或当前是整张生图翻译时，不能生成这个备份，先告知用户，再决定是否继续。

用户要回到该稿时，用 `pages restore <page_id> before.zip --revision <当前版本>` 把同页同一原图版本的备份保存成新版本。会替换整页编辑，先核对有没有其他人改过。只撤一层时优先隐藏、反向调整或还原原参数。恢复后按新版本重新下载译图核对。

用 `pages psd <page_id> --output final.psd` 下载分层文件。再次读取页面确认版本稳定，核对文字仍可编辑，查看全页与原尺寸细节。不要把本地恢复 ZIP 当成 PSD 交付。

交付可改字的 PSD 时，按 `pages get` 里的字体 ID（含局部文字）对照 `ops call listEditorFonts`，列出所用字体和字重，附一张成品 PNG 作对照。Saber 和对方的 Photoshop 可能缺字体或个别字形。换字体时把书名、署名和版标都检查一遍，复核字距、弧度及装饰位置。默认不附带字体文件。
