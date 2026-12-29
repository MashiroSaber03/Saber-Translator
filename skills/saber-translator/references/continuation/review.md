# 6　审画与返修

```sh
continuation proof <book_id> --output art
```

## 先读画面，再核对意图

用 `art/review.md` 打开图稿。接手时若缺参考图，取校样加 `--with-references`。分批看过的页沿用记录，后页出来后补看衔接。

1. **读者看到什么。** 按读序看完每页采用图。把动作和结果放在一起看，能否看出变化的原因？关键物件再次出现时，翻回去对照内容和归属。留意切回时无故复原或重复的动作。
2. **和预想差在哪。** 看对照图、`panels.md` 和原作参考。逐格核对动作、表情、身份和造型，放大看接触处的手脚、物件和遮挡。沿气泡尾巴找实际声源，再对照说话人、画外声和句序。读者会认错人、漏看动作或误解因果的地方要处理。分格有变化但读得清、画得好就保留。

草图来自当前分镜。查旧稿看 `project.json` 的 `imageVersions[]` 和本次绘制记录。Saber 绘制时留存的 `guideUrl`、`artDirection` 和 `referenceAssetIds` 可用来追查偏差。原参考用 `export asset <asset_id> --output ref.png` 取。

## 选影响范围小的办法

- 先看已有版本。对白、落字或能用图层解决的局部问题，记到[排字与精修](lettering.md)，不必重画。
- 画错一处，在**当前采用版**上框出局部。相互依赖的动作错了，框到整格。按整页 0–1000 写左、上、右、下，说明改什么、保留什么。接手返修时先[确定绘制方式](prepare.md#选择绘制方式)。
- 多格关系或整页基础错误，先[改分镜或参考](boards.md)，再沿用本话画法只画该页。修改分镜不会替换已采用的画面。

**宿主局部修改。** 编辑采用稿原图，取回同构图的完整一页。按[画稿导入](draw.md#导入现成画稿)附上采用版号和选区，Saber 只合入框内画面，沿用原版的排字方式。要把含字稿换成可排字的空泡稿，按[入稿](draw.md#导入现成画稿)导完整一页。选区边缘尽量落在留白或不变的背景上。若边缘残留原笔画，先用同一文件调整选区重新导入。

```sh
ops call importContinuationPageImage --params '{"page_id":"…"}' --input '{"baseRevision":7,"version":1,"box":[220,300,620,680]}' --file "file=edited.png"
```

**Saber 局部重绘。** 走[绘制任务](draw.md#用-saber-生图服务)，填入选区和修改要求。

```json
{"kind":"images","ordinals":[2],"redraw":{"version":1,"box":[220,300,620,680],"instruction":"补全手中道具，保留手势和背景"}}
```

## 看结果再采用

```sh
continuation proof <book_id> --pages 2 --versions 2 --output comparison
```

换成实际页码和候选版本。先看整页，局部有变化时打开表中的局部对照，左为采用版、右为候选。原问题解决了没有，接缝、人物和相邻画格有无退步？确实更好才切换。采用历史稿也用同一命令，填 `continuationPageId`、目标版本和校样里的页修订号。

```sh
ops call activateContinuationPageImageVersion --params '{"page_id":"…","version":2}' --input '{"baseRevision":7}'
```

换稿后重取该页，连看受影响的前后页，更新记录。仍有影响阅读的问题，先查原因，有更好的办法再改。否则保留较好版本，说明取舍。记录理由和次数。每页局部与整页重绘合计最多五次，续做累计，用户预算更紧时从其要求。网页自动返工余额另计。审完转[独立排字](lettering.md)。
