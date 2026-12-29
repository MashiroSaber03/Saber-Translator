# PhotoCraft 图层

局部文字格式、艺术字、选区和图层操作共用这里的预览与提交方法。普通对白、字号和位置优先按 [revision.md](revision.md) 改。

## 试排与保存

**1. 定位。** 读同一版本的文字和图层。用 `bubbleId` 关联两者，改图层用数值 `id`。第一行在最上面，注意父组显隐和锁定。

```sh
pages get <page_id> --brief
pages layers <page_id> --brief
```

坐标按原图像素，向右、向下为正。图层 `bounds` 是左、上、宽、高。普通框用 `chapters revise` 改 `coords`（左、上、右、下），图层试稿移动用 `move`。2× 译图上的位移要折回原图尺度。

**2. 准备修改。** 局部换字看下方示例。字形按 [lettering.md](lettering.md)，修底按 [retouching.md](retouching.md)。修底或大改前先保存检查点。

**3. 试排。** 把改动放到 `edits.json`，使用最新 `documentRevision` 作为 `baseRevision`。在同一区域对比左侧原作和右侧试稿，范围要包含周围留白、相邻文字和特效。

```sh
pages preview <page_id> --input edits.json --region X Y W H --compare --output proof.png
```

每次换新文件名，成功后打开试稿。去掉 `--region` 和 `--compare` 看整页。用 `--revision <版本>` 代替 `--input` 看已存版本。单看某层用 `--layer <id>`，查看选区用 `--selection`，两者都不与 `--compare` 混用。**只要预览就停在这里。**

**4. 保存与核对。** 只提交选中的同一份请求。同一批按顺序执行，成功后版本递增一次。按返回的新版本看实际出图，核对改动和周围画面。整话精翻在本轮改完后进入 [复审](recheck.md)。

```sh
pages edit-layers <page_id> --input edits.json --brief
pages image <page_id> translated --revision <新版本> --output final.png
```

## 局部换字示例

假设文字层 11 为“等等我”，把前两个字换成“请等”并着色，再整层左移。`range` 从 0 起，左闭右开，按 Unicode 码点计，换行也占一位。后续操作按替换后的文字取范围。

```json
{
  "baseRevision":6,
  "edits":[
    {"op":"replace","layerId":11,"range":[0,2],"text":"请等"},
    {"op":"style","layerId":11,"range":[0,2],"color":"#94322B","size":26},
    {"op":"move","layerId":11,"dx":-4,"dy":0}
  ]
}
```

## 按需查命令

`pages commands <page_id> --layer <id> --filter type.` 查当前图层可用的文字命令、参数和禁用原因。换筛选词查其他命令。查编辑批次结构用 `ops describe updatePageLayers --request-only`。

| 目标 | 操作与易混处 |
| --- | --- |
| 局部格式 | `style` 可调字号、颜色等，省略 `range` 作用于整层。局部换字体用 `type.setStyle` 的 `params.fontId` 和 `params.range`。竖排方向 `verticalOrientation` 可选 `auto`、`combined`、`upright`。 |
| 移动和变换 | `move` 是增量，链接层可能跟随。`transform` 可缩放或旋转。改框宽高用 `coords`。 |
| 显隐与叠放 | `set` 调整显隐、填充、混合。`reorder` 改图层顺序，只改取文顺序用 `readingOrder`。 |
| 新建或复制 | `create`、`duplicate` 创建的最近一层在本批可用 `layerId:"last"`。下批重读 ID。`delete` 删除文字层也会删对应框。 |
| 补画与置入 | `paint` 画到独立像素层。`place` 置入素材，`scale` 是 1–400 的百分数，预览和提交传同一张 `--image`。 |
| 原生命令 | `op:"command"` 的 `layerId` 放在 `params` 外，作用域为 `canvas`、`create` 时省略。字体用 `fontId`。依赖选区的操作在同批先建选区。 |
| 单项特效 | 用 `pages layers <page_id> --layer <id>` 看 `effects` 和 `visualBounds`。用 `effect` 指定 `index` 和 `kind`，保留其他效果。 |

每批 1–64 项。增删、复制、重排后重读图层和阅读顺序。冲突按 [recovery.md](recovery.md) 处理。

## 普通文字与阅读顺序

[按框改稿](revision.md) 只提交与校样不同的字段。含 `mixedStyles` 的局部修改用选区换字或 `style`，整层统一样式时省略 `range`。

- `position` 相对当前框偏移，向右、向下为正，保存后重新读坐标。近照图头的 x、y 是字层中心相对原文检测框的偏差。气泡和检测框可能不同心，位置看气泡留白。
- `blockAlign` 决定整块位置，取 `top/center/bottom` 与 `left/center/right` 的组合，如 `top-right`。旧稿的 `center` 只居中一个方向。
- `inlineAlign` 决定长短行列各自齐头、居中或齐尾，对应 `start`、`center`、`end`。

按 ID 直接改单页用 `pages edit <page_id> --input page.json --brief`，请求结构用 `ops describe updatePageDocument --request-only` 查。每项的 `clientMutationId` 在本批唯一。下例调整一个框的边界。

```json
{"baseRevision":7,"mutations":[{"op":"patch","clientMutationId":"box","bubbleId":"<框 ID>","fields":{"coords":[80,40,160,220]}}]}
```

只改读序也用 `pages edit`。从本页最新校样 JSON 取 `documentRevision` 和 `bubbles[].bubbleId`。`readingOrder` 按阅读顺序放全页每个框的 ID 各一次，传 `null` 恢复自动顺序。图层叠放不变。

```json
{"baseRevision":8,"mutations":[],"readingOrder":["<前句 ID>","<补句 ID>","<后句 ID>"]}
```

## 检查点与回退

- 修底或大改前用 `pages checkpoint <page_id> --output before.zip`，核对版本。已有同版检查点可复用。整图生图翻译或备份超过 128 MiB 时，先说明备份限制。
- 只撤一处优先还原原参数。整页回退用 `pages restore <page_id> before.zip --revision <当前版本>`，仅限同页同原图，会覆盖该页后续修改。先核对其他人的编辑，恢复后按新版本验图。

## 交付 PSD

`pages psd <page_id> --output final.psd` 导出，`export check final.psd` 核对格式和尺寸。对照同版 PNG 和文字层，用 `pages get`、`fonts list` 核实字体与字重，附 PNG 和缺字说明。能读文件不代表 Photoshop 已重排验证。
