# 局部修底与遮挡

**先分清问题在哪一层。** 对照同一区域的原图、干净图和合成图。用 `pages image <page_id> clean --region X Y W H --output clean.png` 看干净图。按 [图层](layers.md) 留检查点，同版已有备份可复用。

## 按画面选做法

| 看到什么 | 怎么处理 | 完成后看什么 |
| --- | --- | --- |
| 干净图正常，只有译字不对 | 普通对白回 [revision.md](revision.md)，艺术字读 [lettering.md](lettering.md) | 不动底图，核对文字层和相邻文字 |
| 图案、眉眼、网点或署名被擦 | 精确选中受损部分，用 `restore_source` 从原图取回 | 没把附近原字一起还原 |
| 残留旧字、白边或色晕 | 连同描边、投影和光晕选取，局部用 `lama_manga`。只在整块同色时用 `solid`，避开渐变和轮廓 | 去掉译字看底图，放大选区四周查色块和接缝 |
| 字已去掉，但出现断线或纹理错位 | 规则纹理用仿制或补线。复杂背景按下方条件考虑 FLUX.3 | 线条接得上，纹理连续，人物结构不变 |
| 新字应穿过人物后方 | 对文字层加前景蒙版 | 发丝、轮廓完整，字和光效都被正确遮挡 |

## 选区与修复

`pages repair` 会写回底图。加 `--wait 60` 等到完成，按 `result.documentRevision` 查看新版干净图，确认后再排字。同页还有修复时用新版本。超时或只拿到 `pending` 时用 `ops wait <操作ID> --timeout 60` 续等，不重复提交。只要预览就只看选区或独立层试稿。

**矩形内可全部处理**，直接传原图坐标。同页同方法重复 `--region` 合并区域。白底对白移字后露出的灰影，先看气泡内部是否均匀，局部取色用 `solid` 清除，别碰边线。

```sh
pages repair <page_id> --revision <版本> --method restore_source --region X Y W H --wait 60
```

**笔画紧贴人物或边框**，用套索勾选，排除必须保留的细线。以下 `area.json` 演示同批建立选区并扩张，按原图实测坐标和外沿决定范围。

```json
{
  "baseRevision":7,
  "edits":[
    {"op":"command","command":"select.lasso","params":{"points":[[200,80],[315,64],[350,180],[260,200]]}},
    {"op":"command","command":"select.modify.expand","params":{"radius":2}}
  ]
}
```

```sh
pages preview <page_id> --input area.json --selection --output mask.png
```

打开原尺寸掩膜，白色 255 是要修的地方，黑色 0 保留。核对描边、光晕和前景，再提交选定方法。

```sh
pages repair <page_id> --revision 7 --method lama_manga --mask mask.png --wait 60
```

- 纯色填补用 `--method solid --fill-color "#edf0f5"`。临时选区只传给本次修复。持久手动掩膜另用 `getPageMasks`、`savePageUserMask`，其中 127 表示沿用自动，保留未改区域。
- 掩膜覆盖完整但复杂背景仍明显糊坏时，查 `models list` 和设备余量。已装且能承受耗时才用 `--method flux3 --mask mask.png`。按整页推理，仅合入白区，同页尽量合并。不为一处残字调大全书掩膜。
- 对照原图检查干净图和合成图，特别看选区外沿的细线、饰物与标识。漏笔只补外沿。若来回擦除、还原仍损伤原画，从同页检查点取回可用版本，改用贴笔画的选区或[保留原字配译](lettering.md)，别反复扩大矩形。

## 需要精确取笔画、补线或遮挡时

**从原图取笔画。** 原字已被擦掉一部分时，裁出原图局部，用 `--image ref.png` 置回原位。`{"op":"place","center":[120,80],"scale":100}` 的 `center` 是这块裁图在原稿上的中心坐标，`scale` 是百分比。仅在预览中用 `select.rect` 或套索限范围，再用 `select.colorRange` 的 `mode:"intersect"` 与 `sampleAllLayers:true` 取笔画。仅取相连区域可用 `select.magicWand`。核实后只提交选区，不保存临时原图层。

**补线和网点。** 独立透明层放在修复背景上方、译字下方。选邻近同亮度纹理，先对准线条或网点周期再短笔仿制。`source` 对应首个落笔点，`currentAndBelow` 避开上方译字。下例的 8 是修复背景层 ID。

```json
{
  "baseRevision":8,
  "edits":[
    {"op":"create","name":"修补"},
    {"op":"reorder","layerId":"last","target":8,"position":"above"},
    {"op":"command","command":"paint.cloneStamp","layerId":"last","params":{"source":[170,96],"points":[[240,96],[255,100]],"size":20,"hardness":65,"opacity":100,"sampleLayer":"currentAndBelow"}}
  ]
}
```

**遮挡。** 勾完整前景轮廓，延伸到新字和特效范围之外，对文字层用 `layer.layerMask.hideSelection`。沿现有文字取选区可用 `type.createSelection`，需另计描边和阴影。

按 [layers.md](layers.md) 对照局部和整页。底图确认后，按 [lettering.md](lettering.md) 处理字形，或回 [revision.md](revision.md) 继续本轮改稿。
