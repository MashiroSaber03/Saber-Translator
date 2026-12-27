# 2　分析原图，读懂承接位置

先看 `continuation status <book_id>`。`ready` 为真就直接读工程资料，不调用智能问答或重建概览和索引。当前工程绑定旧分析时沿用它，除非用户要求更新。

新书没有分析才运行：

```sh
ops call createInsightAnalysisJob --input '{"bookId":"…","scope":"full"}'
jobs wait <job_id> --brief --timeout 180
ops call getInsightRun --params '{"run_id":"…"}' --output analysis.json
continuation status <book_id>
```

核对发布状态、失败页和缺页。有部分结果时按[分析指南](../analysis.md)补缺。全书任务已包含分层汇总和时间线，完成后仍缺时间线才用 `ops call rebuildInsightTimeline --input '{"bookId":"…"}'` 并等待。

资料就绪且没有工程才用 `ops call syncContinuationAnalysis --params '{"book_id":"…"}' --input '{}' --output draft.json` 建立草稿。记下 `projectId`。用户指定从中间某页接起时，先按[更新配置](story.md#更新配置)保存 `sourcePage`，只读截止该处的资料。

```sh
continuation source <project_id> --output source
```

## 从资料找回画面

读 `book.md` 的导读和逐页资料。单话短稿按顺序通读原图。长书从人物档案的 `key_moments`、事件和页码定位典型场面，连读前后镜头及结尾。

可直接看本次原稿，或在取资料时加 `--pages <页码…>`。通读可加 `--max-side 800` 取缩略图，细节看原尺寸图或局部裁片。`source.json` 给出原页和图片 ID，已取页的 `width`、`height` 始终是原图像素尺寸。

人物和事件线索可查 `ops call getInsightTimeline --params '{"bookId":"…"}' --output timeline.json`。仅在版本与工程 `sourceRunId` 一致、范围不越过承接点时使用。分析有矛盾时看原图中的动作、气泡指向和前后反应，存疑处留白。

## 带着什么去写

- **人物**。同一个人独处、面对不同对象或遇到意外时，先做什么，嘴上如何说，实际又怎么做？找能解释选择的具体场面。
- **讲法**。顺着读序看一段戏怎样用景别、动作间隔、无字格和翻页传递信息。留意笑点、紧张感或情绪余韵究竟落在哪一格。
- **画法**。放大看正文中同一人物的近景、远景和表情变化，再看一幅典型环境。用几句能照着画的话记下最有辨识度的处理，例如脸和五官的比例、线条粗细、明暗与用色、何处简化或留白。记下对应原页，绘制时用作 `artDirection`。封面、彩插和正文画法不同时按当前画面选。
- **承接点**。跳过广告、附录和预告，分清已经发生的事、人物各自知道的事与尚未兑现的意向。有已采用的上一话时一起看 `previous.json` 和 `previous.png`。

把会左右本话的依据和页码简记在工作清单中。读完再进入[剧本](story.md)决定走向和篇幅。
