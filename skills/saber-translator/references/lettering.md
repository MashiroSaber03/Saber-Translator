# 封面与艺术字

按[图层操作](layers.md)读取页面、图层和版本。新书先按[书库指南](translation.md)导入。已有标题层就用原 ID 修改。只有原图时，先看原尺寸，辨认主标题、副题、作者名、卷号和装饰是否需要翻译。尤其要区分人物前后的两段字，原作刻意遮住的部分要保留遮挡关系。

## 先做字形，再做装饰

1. 按目标语重排词组，确定视线先落在哪里。量原字墨迹外框、倾角、轴线和留白，选相近粗细、收笔和字面的字体。用 `ops call listEditorFonts` 找实际字体 ID，优先选已有的字库。遇到缺字或英文字母宽度不合适，换字形再调字距。
2. 需要去掉原字时按[局部修复](retouching.md)操作。要先看样不改稿时，在单次预览里用独立像素层模拟必要的遮挡，告知用户哪些仍需修底。实际修复会保存新版本。
3. 同一基线的文字保留为一个可编辑文字层，局部用 `type.setStyle`。只有分别旋转、穿插人物或差异很大时才拆层。`box` 是段落框，`x`、`y` 是点文字的基线起点。先给足空间，再依照墨迹定位。下面用一批建立一个示例标题并轻微抬高第二个字。把示例版本、坐标、字号和字体 ID 换成实测值。

```json
{
  "baseRevision": 7,
  "edits": [
    {"op":"command","command":"type.create","params":{"name":"主标题","text":"潮声","box":[80,100,540,260],"fontId":"<字体 ID>","size":140,"color":"#204CB3","align":"center"}},
    {"op":"command","command":"type.setStyle","layerId":"last","params":{"range":[1,2],"baselineShift":6,"horizontalScale":94}},
    {"op":"command","command":"type.warpText","layerId":"last","params":{"style":"arc","bend":14}},
    {"op":"command","command":"layer.layerStyle.replace","layerId":"last","params":{"effects":[
      {"kind":"stroke","params":{"size":3,"position":"outside","color":"#142449"}},
      {"kind":"stroke","params":{"size":9,"position":"outside","color":"#FFFFFF"}},
      {"kind":"dropShadow","params":{"angle":120,"distance":8,"size":4,"opacity":60,"useGlobalLight":false}}
    ]}}
  ]
}
```

## 选择变形

- 整层倾斜、压扁用 `transform` 的 `rotate`（顺时针度数）、`scaleX`、`scaleY`（百分数）。切变用单独的 `matrix:[a,b,c,d,tx,ty]`，按页面坐标把点变为 `[ax+cy+tx,bx+dy+ty]`，要围绕指定点变换时补平移。
- 拱形、波浪、张力感用 `type.warpText` 的 `arc`、`wave`、`bulge` 或 `rise`。`bend`、`horizontalDistortion`、`verticalDistortion` 范围为 -100 到 100，先小幅尝试。设 `style:"none"` 取消。
- 需要字沿弯曲轮廓走时，先在同批执行 `path.set`，如 `{"path":{"subpaths":[{"closed":false,"knots":[[80,280],[360,210],[680,260]]}]}}`。再让文字层执行 `type.attachToPath`，`start` 是沿路径起点偏移。用 `type.setPathPlacement` 调整，`type.detachFromPath` 解除。工作路径会被替换，已有重要路径先备份。
- 真正的近大远小用 `{"op":"transform","layerId":11,"quad":[[120,100],[700,70],[660,320],[150,260]],"asSmartCopy":true}`。四点从左上顺时针排列。此操作保留并隐藏源文字层，显示独立智能对象，普通编辑再改源字不会联动这份副本。改稿时恢复原文字层、撤去旧副本并重新变换。需要直接可改的字优先用前面三种方法。

## 定制字形和装饰

- 先区分「尽量保留原笔画」和「以后能用文字工具改整句」。前者可沿用不变的原画，用独立形状补笔；后者先去掉整句原字，保留真正的文字层，装饰另做。两者都要时分开留稿，清楚标出哪些能直接改字。
- 用 `shape.create` 的 `kind:"path"` 添加矢量装饰。曲线节点格式见 `pages commands <page_id> --filter path.set`。接手已有形状时读 `pages layers <page_id> --layer <id>` 返回的 `shape`，可查看实际路径、填色和描边。只改颜色就用 `shape.edit` 传 `{"fill":"#345577"}`。调整轮廓时才按当前 `shape.path` 修改锚点和控制柄。

## 复用或微调效果

- 先取 `ops call listEditorLayerStyles`，用 `style.presets.apply` 的 `{"preset":"<返回的名称>"}` 套用整组效果。用户授权视觉模型时可用 `ops call imitateLayerStyle --file reference=reference.png`，把结果中的 `recipe` 作为 `params.recipe` 放入同一预览。配方按字号百分比缩放，原生特效用像素，不要混用。
- 原生的 `layer.layerStyle.replace` 会重建整组效果。按 `pages commands <page_id> --layer <id> --filter layerStyle.` 查参数。外描边显式填 `position:"outside"`，避免默认内描边吃掉笔画。多层描边检查细边有没有被粗边盖住。参考图只在笔画有渐变时才加 `gradientOverlay`，需要局部阴影方向时关掉 `useGlobalLight`。
- 用户说“只把外边加粗”时先读 `pages layers <page_id> --layer <id>` 的 `effects`，用 `effect` 指定 `index` 和 `kind` 保留其他设置。复制同尺寸的整组特效，在同批先对源层调用 `layer.layerStyle.copyLayerStyle`，再对目标层调用 `layer.layerStyle.pasteLayerStyle`。改变大小后再检查边宽。
- 交付前并排看原图与成品。缩到书架大小检查标题主次，放到原尺寸检查笔画、英文字距、遮挡边缘和原字残影。确认普通编辑读回的新文字和原来无关的框都正确，按用户要求附分层 PSD。
