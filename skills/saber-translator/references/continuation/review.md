# 6　逐页审阅和返修

```sh
continuation proof <book_id> --output art
```

在 `art/review.md` 逐页填写检查结果，记下通过、疑点或修改位置及办法。表中草图来自当前分镜，可能与旧画稿绘制时不同。需核对当时的草图时，用 `imageVersions[].guideUrl` 末尾的 ID 执行 `export asset <asset_id> --output guide.png`。原画没有对白时看预留气泡，台词和字效在排字后检查。

1. 按顺序打开每页实际画面，结合分镜与草图，核对动作、出场人物、表情、跨格关系、说话人和气泡读序。疑点看原尺寸图。
2. 对照原作及已选参考，检查人物身份、造型、画风和重要道具。连读相邻页，检查空间、换装和物品交接。读得懂且自然的镜头、站位变化可以保留。
3. 看 `project.json` 中对应页的 `imageVersions[].review` 和已尝试的候选，根据画面决定改法。纯文字问题留给[排字](lettering.md)。

## 改对地方

有更合适的历史画面就先比较。局部错误用[续写任务](../continuation.md#共用操作)指定一页和要修改的**图片版本**。选区使用整页 0–1000 的左、上、右、下，指令说明要改什么、保留什么。

```json
{"kind":"images","ordinals":[2],"redraw":{"version":1,"box":[220,300,620,680],"instruction":"补全手中道具，保留手势和背景"}}
```

整页关系错误先[改分镜或参考](boards.md)，再对该页用 `images`。改分镜不会自动替换已采用画面。缺少审片或要审某一候选才用 `{"kind":"review","ordinals":[2],"version":2}`。有明确的未处理重大问题且剩余次数足够，可用 `{"kind":"repair","ordinals":[2]}`。

## 看新版再采用

```sh
continuation proof <book_id> --pages 2 --versions 2 --output comparison
ops call activateContinuationPageImageVersion --params '{"page_id":"…","version":2}' --input '{"baseRevision":7}'
```

示例里的页码、候选版本都换成实际值。`page_id` 用 `continuationPageId`，`baseRevision` 用本轮校样的页修订号。实际比较新旧图，检查有没有引入新问题，满意才执行采用。重新取该页和受影响的相邻页确认结果，更新清单。仍有问题就针对原因调整，成本不允许或无法改善时保留较优版并说明。全部审完进入[独立排字](lettering.md)。
