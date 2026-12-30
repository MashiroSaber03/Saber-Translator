# 2　读懂原作与承接位置

按准备时查到的工程状态和已选来源取一条路。只交文字且无需工程，直接看用户给的原稿做下方[创作判断](#带着什么去写)。

## 已有工程或正式分析

有 `projectId` 就读绑定资料。旧工程仅缺时间线也能读取，不为此重跑。没有工程且 `ready` 为真，用 `ops call syncContinuationAnalysis --params '{"book_id":"…"}' --input '{}' --output draft.json` 建稿。

只在用户要求改用最新正式分析时同步已有工程。阅读笔记工程先看 `canSwitchToAnalysis`。用上面的命令，把空请求换为核对过的工程 ID 和版本，如 `{"projectId":"…","baseRevision":3}`。从中途接起先在[工程配置](story.md#更新配置)设原作 `sourcePage`，笔记用段末页，需要时先拆段。

`continuation source <project_id> --output source` 会写 `book.md` 和原页索引。`sourceKind=reading` 是工程阅读笔记，另有可复用的 `reading.json`。`analysis` 用正式分析，有疑问可查 `ops call getInsightTimeline --params '{"bookId":"…"}' --output timeline.json`，只用与 `sourceRunId` 相符且不越过承接点的记录。

短稿按序通读原图，用资料查漏。长书在本地文件中从导读、人物名或事件定位页码，分段读取，连读代表段落及承接处。取原图用 `continuation source <project_id> --pages 1 2 3 --max-side 1000 --output previews`。

## 自己读图并保存

按委托范围连续看原图。已有清晰原件可直接看，下方命令不带 `--pages` 和 `--max-side` 只取索引。指定从中间接起时加 `--through N` 截止到那一页。`--pages` 只选这批要看的图，不改变索引范围。

`continuation originals <book_id> --pages 1 2 3 --max-side 1000 --output originals`

长稿按连续场景或章节分批读，每段写完就留一段笔记，再带着关键人物、未决事件及原页号接读。用 `notes.json` 保存[下方要点](#带着什么去写)，从第 1 页起按序写到承接页。`endPage` 为每段最后的原书页码，短稿可整话一段。正文写具体判断与能回查的页码，区分事实与推测。把会用到的人物和原页线索写在同级 `characters`，供分镜和后续接手复用。

```json
{"sections":[{"endPage":12,"text":"事件、人物选择、原页依据、画法和节奏……"}],"characters":{"人物名":"原页、辨认特征、关系和当前状态……"}}
```

`continuation save-reading <book_id> --source originals --input notes.json` 建稿后记下 `projectId` 和返回的人物 ID。只补缺少的档案，已有角色沿用工作台修改。更正姓名或译名时在[原档案](boards.md#对照原图选参考)保留旧称作别名。沿用看过的图，无需跑分析或生成时间线。

改笔记先用 `continuation source` 读回，以该目录和修改后的 `reading.json` 保存，沿用读取时的版本。若 `missing` 提示 `originals`，从[校样](boards.md#绘制前看图) `project.json` 的 `outdatedReading` 取回旧笔记，仅供核对。原稿有变或扩读时，用 `continuation originals` 重取索引，重新核对后用新目录保存，附 `--project-id <工程ID> --revision <工程版本>`。删页后覆盖当前全稿，仍要从中途接起时在承接页分段。

## 选择 Saber 分析

只在约定由 Saber 补资料时走这里。有部分结果先按[分析指南](../analysis.md)补缺。全新书用下面的命令。

```sh
ops call createInsightAnalysisJob --input '{"bookId":"…","scope":"full"}'
jobs wait <job_id> --brief --timeout 180
ops call getInsightRun --params '{"run_id":"…"}' --output analysis.json
```

查发布状态、失败页和缺页。全书分析已含分层汇总和时间线，仍只缺时间线才用 `ops call rebuildInsightTimeline --input '{"bookId":"…"}'` 并等待。回到[正式分析](#已有工程或正式分析)建稿。

## 从原页核实

`source.json` 按原书页序给出页面与图片 ID，已取页的 `width`、`height` 是原图尺寸。去掉 `--max-side` 可取原尺寸。长条有 `segments` 时按序看分段，`y` 为原图起止位置，接缝略有重叠。人物和事件有疑问回看相邻画格和原句。

## 带着什么去写

- **作品**。挑一段让你想往下读的戏。作者怎么把事情引出来，人物各自想做什么，谁的做法改变了局面？看他们面对不同对象时，嘴上怎么说，实际怎么做。
- **节奏**。这段在全作什么位置？有连续几话可看，比较一件事或一段关系用了多久、在哪些场面才有变化。只有一话，分清已见的讲法和对后续的猜测。
- **讲法**。顺着读序看人物和读者分别在什么时候明白了什么。留意景别、动作间隔、无字格或翻页怎样让笑点、紧张感或余韵落在那一格。
- **画法**。对照同一人物的近景、远景、表情和典型环境。用几句能照着画的话记下比例、线条、明暗用色、简化和留白。封面、彩插和正文按当前画面选。记下对应原页，排字时回看对白、标题和音效怎样融入画面。
- **承接点**。排除广告和预告，核实附录是否接续正篇。分清已经发生的事、人物各自知道的事与尚未兑现的意向。有续话时以[最新采用的结尾](delivery.md#继续下一话)为准。

把关键原页、承接事实和本作看点带到[剧本](story.md)。已有定稿就带到分镜。
