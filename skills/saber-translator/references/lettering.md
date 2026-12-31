# 封面、艺术字与拟声字

## 标题和拟声字

先看字在画面里做什么。标题牵引视线，音效带出动作，招牌贴着物体。优先原位按中文长度重排，保留主次、动势和字旁的装饰与表情符号。

- **封面和标题**。把完整译名按读序分好行列，比较原作字组的占位、边缘走势和首尾大小。原画里的字只有在词序、位置都相符时才沿用。区分卷号、署名和装饰性外语副标。
- **拟声字**。先找声源，再选读者能听出这个动作的短词。看前后格，区分人声、物体声和画面状态。成组看远近、停顿与方向。笔画不清就放大，仍不确定时保留原字并标疑点。
- **光影与遮挡**。分清实心笔画、硬轮廓、柔光、投影和底图残色。出现误擦、残字或文字穿插人物时先看[修底与遮挡](retouching.md)，确认底图再排字。

书名和人名依次沿用用户指定、书内术语、已确认的译名。暂译要说明，保留作者和来源标识。

## 原位补字和局部旁译

漏字按原作用途补在原处。手写留言沿用颜色、倾角、笔迹和指向。字画交叠先看[局部修底与遮挡](retouching.md)。能复用题花或同形字就局部换字，难以安全分离的原字可就近顺势配译。缩回整页看，读者能否一眼找到中文，原画动作是否还成立。

普通补框可用[按框写稿](self-translation.md#按框写稿)的 `add`。单独做字效时，用[图层试排和保存](layers.md) 的 `edits` 补字，以下是一项，位置和字体换成实际值。

```json
{"op":"command","command":"type.create","params":{"name":"音效","text":"咔嚓","box":[30,120,110,42],"fontId":"<字体 ID>","size":28,"color":"#202339"}}
```

**续接对白时**，连着看相邻气泡，按中文的停顿分配整句。短泡也要读得通，别照搬原文的字数拆开一个词。沿用同句的字号、方向和字重试排。

## 先排字形

用 `fonts list --filter <字体名>` 找笔形、粗细和收笔接近且不缺字的字体。按整组原字的占位和动作方向试排中文。已有层沿用原 ID。同一基线用一层，分行错落、穿插或走势不同的字组可分别排。

| 原作特征 | 先怎么做 | 看哪里 |
| --- | --- | --- |
| 整排倾斜、压扁 | `transform` 的 `rotate` 用角度，`scaleX` 和 `scaleY` 用百分数。纵向拉长到 1.5 倍写 `scaleY:150`。切变用 `matrix` | 轴线、宽高和字距 |
| 逐字高低、大小不同 | `type.setStyle` 按 `range` 调 `baselineShift`，`horizontalScale` 和 `verticalScale` 也用百分数 | 字与字之间的节奏 |
| 弧形、起伏、渐缩 | `type.warpText`。拱形用 `arc`，波浪用 `wave`，鼓起用 `bulge`，渐缩可用 `rise` 配方向畸变 | 首尾字高比例和两条边的走向 |
| 沿复杂曲线 | 同批 `path.set` 后用 `type.attachToPath`，以 `type.setPathPlacement` 调位置 | 起笔、末字和弯曲处是否挤压 |
| 四角透视 | `transform` 的 `quad` 从左上顺时针给四点，文字用 `asSmartCopy:true` | 保留隐藏源文字层，智能副本不会跟着源字改动 |

## 再做字效

用 `pages image <page_id> source --sample X Y W H` 分别从实心笔画、边缘取色，可重复 `--sample`。返回区域 RGB 中位数。

- 硬边用 `stroke`，外描边指定 `position:"outside"`。柔光用 `outerGlow`，投影用 `dropShadow`。别用多道硬边代替光晕。
- 渐变用 `gradientOverlay`，核对起止色和方向。形状装饰另放 `shape.create` 的 `path`，改已有形状用 `shape.edit`。
- 微调一项用 `effect`，整组重做才用 `layer.layerStyle.replace`。同款样式可在同批复制与粘贴图层样式。
- 复用预设用 `ops call listEditorLayerStyles`，无需页面参数。`style.presets.apply` 可传 `preset`，也可在获准视觉模仿时把 `imitateLayerStyle` 返回的 `recipe` 放进 `params.recipe`。配方尺寸按字号百分比，原生特效按像素。

以下只演示一个批次里怎样组合新建文字、逐字调整、整体变形和光效。已有标题层省去第一项，把 `last` 换成实际图层 ID。`box` 是段落框，点文字的 `x`、`y` 是基线起点。

```json
{
  "baseRevision":7,
  "edits":[
    {"op":"command","command":"type.create","params":{"name":"主标题","text":"潮声","box":[80,100,540,260],"fontId":"<字体 ID>","size":140,"color":"#204CB3","align":"center"}},
    {"op":"command","command":"type.setStyle","layerId":"last","params":{"range":[1,2],"baselineShift":6,"horizontalScale":94}},
    {"op":"command","command":"type.warpText","layerId":"last","params":{"style":"arc","bend":14}},
    {"op":"command","command":"layer.layerStyle.replace","layerId":"last","params":{"effects":[
      {"kind":"stroke","params":{"position":"outside","size":3,"color":"#142449"}},
      {"kind":"outerGlow","params":{"color":"#95eaff","blend":"normal","size":9,"spread":4,"opacity":90}}
    ]}}
  ]
}
```

## 对照试稿再保存

用 [layers.md](layers.md) 的 `--region … --compare` 试排。从合成图按实际读序连读整组字（含底图和其他图层），和完整译名对照。再缩回阅读大小看整组动势。大小变化、行数或弯曲方向失真时先改字形，再看光影、接缝和遮挡。压住副题时调位置和字距。

## 需要以图匹配字体时

先查已有样式。同款字选一个代表，不逐泡调用。获准使用决策模型才走以下步骤。

1. `ops call getFontMatchConfiguration` 查 `profiles.active`。有任务先接续。有缺项时看 `profiles` 中的 `pending`、`failed` 和 `estimatedRequests`，用户同意建档和调用量后才用 `ops call buildFontProfiles --input build.json`，传 `{"action":"update","revision":"<档案版本>"}`。跟进任务后重读版本。
2. 从原图选完整笔画并排除气泡线。移动过的框优先参考同一原图的 `sourceRegion.coords`。用 `pages image <page_id> source --region X Y W H --output ref.png` 裁图。
3. `ops call startFontMatch --input match.json --file reference=ref.png`，传当前档案 `revision`，允许不完整档案时才加 `partial:true`。任务成功后用 `fonts preview <job_id> --text "实际译文" --output samples` 比较候选、缺字和字重，再用选中的 `fontId` 试排。
4. 只有明确委托维护档案才做 `retry`、`rebuild` 或 `clearFontProfiles`。切换模型后查相应档案，模型配置见 [connection.md](connection.md)。
