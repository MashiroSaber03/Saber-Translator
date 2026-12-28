# 2　分析原图，读懂承接位置

先看 `continuation status <book_id>`。已有 `projectId` 就沿用工程绑定的分析，直接读下方 `continuation source`。旧工程只缺时间线也能读原稿。除非用户要求更新，不切换分析版本。

还没有工程时，`ready` 为真可直接建草稿。没有原作分析才运行：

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

单话短稿对照 `book.md` 按顺序通读原图。长书先看导读，搜索人物档案的 `key_moments` 和关键事件，按页码连读相关镜头及结尾。分析缺页或与画面矛盾时以原图为准。

可直接看原稿，或按需取图，页码用空格分隔。去掉 `--max-side` 可取原尺寸图。

```sh
continuation source <project_id> --pages 1 2 3 --max-side 800 --output previews
```

`source.json` 给出原页和图片 ID，已取页的 `width`、`height` 是原图尺寸。长条除整页预览外，有 `segments` 就按顺序看分段图。接缝略有重叠，`y` 是该段在原图上的起止位置。

人物和事件线索可查 `ops call getInsightTimeline --params '{"bookId":"…"}' --output timeline.json`。仅在版本与工程 `sourceRunId` 一致、范围不越过承接点时使用。

## 带着什么去写

- **人物**。同一个人独处、面对不同对象或遇到意外时，先做什么，嘴上如何说，实际又怎么做？找能解释选择的具体场面。
- **讲法**。顺着读序看一段戏怎样用景别、动作间隔、无字格和翻页传递信息。留意笑点、紧张感或情绪余韵究竟落在哪一格。
- **画法**。对照同一人物的近景、远景、表情和一幅典型环境。用几句能照着画的话记下比例、线条、明暗用色、简化和留白，绘制时用作 `artDirection`。封面、彩插和正文按当前画面选。记下对应原页，排字时回看对白、标题和音效怎样融入画面。
- **承接点**。排除广告和预告，核实附录是否接续正篇。分清已经发生的事、人物各自知道的事与尚未兑现的意向。有已采用的上一话时一起看 `previous.json` 和 `previous.png`。

把会左右本话的依据和页码简记在工作清单中。读完再进入[剧本](story.md)决定走向和篇幅。
