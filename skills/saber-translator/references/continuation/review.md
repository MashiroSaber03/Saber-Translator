# 6　逐页审阅和返修

```sh
continuation proof <book_id> --output art
```

在 `art/review.md` 逐页填写检查结果，记下通过、疑点或修改位置及办法。原画没有对白时看预留气泡，台词和字效在排字后检查。

校样草图来自当前分镜。查旧稿时看 `project.json` 中对应的 `imageVersions[]`。整页画法 `artDirection`、按输入顺序保存的 `referenceAssetIds` 和草图 `guideUrl` 均来自当时的整页绘制，局部重绘沿用这份记录，早期画稿可能缺项。用 `export asset <asset_id> --output ref.png` 查看原参考。

1. 按顺序打开每页实际画面，结合分镜与草图，核对动作、出场人物、表情、跨格关系、说话人和气泡读序。疑点看原尺寸图。
2. 对照原作及已选参考，检查人物身份、造型、画风和重要道具。连读相邻页，检查空间、换装和物品交接。读得懂且自然的镜头、站位变化可以保留。
3. 自己判断问题是否影响阅读。已有审片记录仅供参考，`review` 为空是纯绘制的正常结果。纯文字问题留给[排字](lettering.md)。

## 改对地方

先比较可用的历史稿。需要局部重画时，用[纯绘制](draw.md)指定一页和**当前采用的图片版本**。框住问题区域，选区使用整页 0–1000 的左、上、右、下，指令说明要改什么、保留什么。

```json
{"kind":"images","ordinals":[2],"redraw":{"version":1,"box":[220,300,620,680],"instruction":"补全手中道具，保留手势和背景"}}
```

整页关系错误先[改分镜或参考](boards.md)，再沿用本话画法只重画该页。改分镜不会自动替换已采用画面。

每次重绘前明确想改善什么，记下版本、原因和本次委托累计尝试。整页和局部合计每页最多重绘五次，用户预算更紧时从其要求。续做时接着计数，网页自动返工的剩余次数与这里的手动绘制分开。没有更好的改法就停在较优版。

## 看新版再采用

```sh
continuation proof <book_id> --pages 2 --versions 2 --output comparison
ops call activateContinuationPageImageVersion --params '{"page_id":"…","version":2}' --input '{"baseRevision":7}'
```

示例里的页码、候选版本都换成实际值。`page_id` 用 `continuationPageId`，`baseRevision` 用本轮校样的页修订号。实际比较新旧图，检查有没有引入新问题，满意才执行采用。重新取该页和受影响的相邻页确认结果，更新清单。仍有问题就针对原因调整，成本不允许或无法改善时保留较优版并说明。全部审完进入[独立排字](lettering.md)。
