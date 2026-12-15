# 拟声字与局部修复

先按[图层操作](layers.md)看原图、当前合成和底图。在图上定位每处字，记下原字、含白边的完整区域、倾斜方向、配色、遮挡对象以及附近可借用的纹理。区分音效、角色语气、背景招牌和旁边的效果线。只看局部容易把一组不同位置的字看漏，先通览全页。

要证明其他位置没动，改稿前先用 `pages preview <page_id> --revision <版本> --output before.png` 留下原尺寸基准，改完用相同命令取新版本。两者在同一坐标系逐像素比较。直接拿外部软件解码的 JPEG 和成品比，会混入解码差异。不要叠一层整页原图来消除这种差异，它会盖住以后对底图的修复。

## 去掉旧字

1. 已有可编辑文字层优先改它本身。字与底图合在一起时，先做 `pages checkpoint`。若用户只要求预览，先用独立层试稿。修复任务完成就会写回。
2. 框线附近沿字外沿套索，排除眼睛、发丝、格线和必须保留的图案。同一底图的多个区域可合在一次修复。用下面这样的批次调用 `pages preview <page_id> --input area.json --selection --output mask.png`。得到原图尺寸的二值灰度选区，可直接用于局部修复。先查看掩膜，它要包括原字的描边和阴影，同时避免吃掉旁边的细线。

```json
{
  "baseRevision": 6,
  "edits": [
    {"op":"command","command":"select.lasso","params":{"points":[[200,80],[315,64],[350,180],[260,200]]}},
    {"op":"command","command":"select.rect","params":{"x":380,"y":155,"width":53,"height":72,"ellipse":true,"mode":"add"}},
    {"op":"command","command":"select.modify.expand","params":{"radius":2}}
  ]
}
```

3. 用 `ops describe createPageRepairOperation --request-only` 选方法。按当前底图做局部修复可用 `ops call createPageRepairOperation --params '{"page_id":"…"}' --input repair.json --file mask=mask.png`。文件示例 `{"base_revision":6,"target":"mask","method":"lama_manga"}`。使用已安装且适合画面的方式，纯色用填色，有纹理时先保留周边线条。`ops wait <operation_id>` 完成后重读版本、取回底图，复查原字白边、重复纹理、错色与断线。只修一个现有框可用 `{"target":"bubble","bubble_id":"…","base_revision":6}`，无需上传掩膜。仅整页从原图重做才用 `page_mask`。
4. 上述临时选区用 0 保留、255 修复。页面长期保存的手动掩膜另走 `getPageMasks` 与 `savePageUserMask`，先读原 `userMask` 并保留未改区域。原尺寸单帧 8 位灰度 PNG，0 强制保留、127 沿用自动、255 强制修复。上传 `--file mask=mask.png` 和请求体 `{"base_revision":6}`。别把局部二值选区误存成全页手动覆盖。

## 补线与遮挡

颜色易分离时，先用 `select.rect` 或 `select.lasso` 圈住目标，再执行 `select.colorRange`，例如参数 `{"points":[[244,110]],"fuzziness":25,"mode":"intersect","sampleAllLayers":true}`。只取相连区域可用 `select.magicWand`，如 `{"x":244,"y":110,"tolerance":20,"sampleAllLayers":true,"mode":"intersect"}`。用 `--selection` 检查同色画面是否被误选。扩张选区后再看一次外沿。

要沿现有可编辑文字做选区，给文字层执行 `type.createSelection`。这会取字形本身。另有外描边或投影时，根据实际边宽扩张或补画选区。

有规则纹理时可以先用独立的修补层试几个方案，减少来回重做底图。仿制印章的 `source` 是对应首个落笔点的采样位置。取样选 `currentAndBelow`，一批可以接多笔。换纹理或走向时重新找采样点，避免把未消的字也采进去。下面只覆盖一小段，位置按实际画面取值。

```json
{
  "baseRevision": 7,
  "edits": [
    {"op":"create","name":"修补"},
    {"op":"command","command":"paint.cloneStamp","layerId":"last","params":{"source":[170,96],"points":[[240,96],[255,100]],"size":20,"hardness":65,"opacity":100,"sampleLayer":"currentAndBelow"}},
    {"op":"paint","layerId":"last","points":[[228,105],[270,110]],"size":2,"color":"#352A45","hardness":0.85}
  ]
}
```

- 原生仿制和修复画笔的硬度、不透明度是百分数。便捷 `paint` 操作用 0–1。`pages commands <page_id> --filter paint.` 查仿制、修复、模糊、渐变等参数。
- 让新字被人物遮住时，在同批建立选区，再对文字层调用 `layer.layerMask.hideSelection`。只显选区用 `revealSelection`。柔边用 `select.modify.feather`，蒙版可用 `layer.layerMask.enabled` 对比开关。生成蒙版会自动取消选区，无需再调 `select.deselect`。仅用选区限制笔刷时，在继续画到范围外之前取消选区。
- 用 `pages preview <page_id> --input edits.json --region X Y W H --output detail.png` 看细节，同时看整页。提交前确认未把试验性的色块或标线写进成品。

## 还原字的动作感

先在原图上读懂声音、表情和先后关系。目标语选贴近语境的短词，保留远近、强弱、字间停顿和旋转方向。按[艺术字指南](lettering.md)处理字形、描边和渐变。不要为每个字都做同一个等大的水平框。相同音效可复用效果与字体，分别调整位置和大小。先看去字底图，再看有字成品，最后用 `pages layers --layer` 检查墨迹与原画的实际位置。
