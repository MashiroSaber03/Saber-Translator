# 2　读懂原作与承接位置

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

单话短稿先按顺序通读原图，用 `book.md` 查漏。长书先看导读，查人物档案的 `key_moments` 和关键事件，找一段能看出作品特色的戏，连读相关原页和承接处。核对谁做了什么时以画面和原句为准。

可直接看原稿，或按需取图，页码用空格分隔。去掉 `--max-side` 可取原尺寸图。

```sh
continuation source <project_id> --pages 1 2 3 --max-side 800 --output previews
```

`source.json` 给出原页和图片 ID，已取页的 `width`、`height` 是原图尺寸。长条除整页预览外，有 `segments` 就按顺序看分段图。接缝略有重叠，`y` 是该段在原图上的起止位置。

人物和事件线索可查 `ops call getInsightTimeline --params '{"bookId":"…"}' --output timeline.json`。仅在版本与工程 `sourceRunId` 一致、范围不越过承接点时使用。

## 带着什么去写

- **作品**。挑一段让你想往下读的戏。作者怎么把事情引出来，人物各自想做什么，谁的做法改变了局面？看他们面对不同对象时，嘴上怎么说，实际怎么做。
- **讲法**。顺着读序看人物和读者分别在什么时候明白了什么。留意景别、动作间隔、无字格或翻页怎样让笑点、紧张感或余韵落在那一格。
- **画法**。对照同一人物的近景、远景、表情和一幅典型环境。用几句能照着画的话记下比例、线条、明暗用色、简化和留白，绘制时用作 `artDirection`。封面、彩插和正文按当前画面选。记下对应原页，排字时回看对白、标题和音效怎样融入画面。
- **承接点**。排除广告和预告，核实附录是否接续正篇。分清已经发生的事、人物各自知道的事与尚未兑现的意向。有已采用的上一话时一起看 `previous.json` 和 `previous.png`。

在工作清单里简记关键原页、承接事实和这部作品让人想读下去的地方。把这些带到[剧本](story.md)选题。
