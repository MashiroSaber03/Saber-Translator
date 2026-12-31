# 自己分析并保存正式成果

## 开始或接手

`analysis status <book_id>` 中 `missingPages`、`movedPages` 指当前原稿对照已发布页。

- 已有 `draft` 先核对委托范围、`runId`、`revision`、`pendingPages`。若 `outdated`，先[恢复](#冲突或中断)。否则[按页取文](reading.md#按需取页)，接着做未完成部分。
- 无草稿时 `analysis begin <book_id>` 按当前页序复用有效页，只补缺失或换图的页。重排或删页后核对衔接、页码引用与总结。若要纠正原有页，加 `--input '{"scope":"page","pageNumbers":[3,5]}'` 或 `--input '{"scope":"chapter","chapterIds":["…"]}'`。明确全量重做才用 `{"scope":"full"}`。
- `savedCount` 已含 `reusedCount`，剩余范围看 `pendingPages`。写入用本草稿的 `runId` 和刚取得的 `revision`（填入 `baseRevision`）。连续保存可直接沿用上批回执。存稿不改变正式版。

## 逐页记录，批量保存

按[连续读图](reading.md)理解前后文。每页写一条真实叙述，讲清这页做了什么、发生了什么变化和依据。跨页不要把整段梗概复制到每页。封面、附录或过场如实描述。只在有信息时写关键事件、承接要点或疑点。

`analysis save <book_id> --input pages-batch.json`。下例仅示意字段，`pages` 可放多页。重要性用 `high`、`medium` 或 `normal`。

```json
{"runId":"…","baseRevision":1,"pages":[
  {"page_number":3,"page_summary":"本页叙述","key_events":[{"summary":"本页发生的关键变化","importance":"medium"}],"continuity_notes":"与前后的关联","warnings":[{"code":"speaker","message":"尚待核实的说话人"}]}
]}
```

更正本次范围内的页用最新版本重新提交该页完整记录。复用页发现矛盾，按授权纠正原页或明确列出待改页码，别只改汇总就说已全部纠正。跨批证据与阶段总结保留在工作文稿。交接前核对进度和未决项。

## 汇总与发布

`analysis status <book_id>` 确认草稿已存齐。`targetCount` 小于全书 `pageCount` 时只提交 `runId` 和 `baseRevision`，发布所选页，明确范围。覆盖全书（含复用页）时合并旧资料和新发现，核实因果、别名和重要转折的原页，再用 `analysis publish <book_id> --input book.json` 发布。

```json
{
  "runId":"…","baseRevision":2,
  "story_summary":"全书剧情及发展，含实际结局或当前停点",
  "no_spoiler":"不揭底的简介",
  "sections":[{"endPage":4,"summary":"起始段概要"},{"endPage":9,"summary":"后一段概要"}],
  "events":[{"summary":"事件及影响","page_numbers":[3,4]}],
  "characters":[{"name":"原作称呼","aliases":["别名"],"first_page":3,
    "description":"身份、关系、动机与变化","related_page_numbers":[3,4],
    "key_moments":[{"page":4,"summary":"选择与后果"}]}]
}
```

`sections` 依章节或自然段从第一页连续写到末页，和读图批次无关，极短篇可省。时间线按最早引页排列。`page_numbers` 只标事件实际呈现页。回忆保留揭示页，在叙述里交代发生时间和早先呼应。回读核对因果与顺序。人物同名慎辨，同人异名合记，`first_page` 是首次出现页。无对应内容的 `events` 或 `characters` 才用空数组，只有人物没有事件时保留人物指南，不生成时间线。不要为通过发布编造内容。

保留发布用的 `book.json`。日后局部纠错可从与当前版本相符的这份文稿接手，更新受影响的总结和引用，换上新草稿的版本字段。查返回的 `wholeBook`、`timeline`，复查当前 `activeRunId`、缺页和[实际发布资料](../analysis.md#按问题取资料)。需要分阶段停下时保留草稿与交接材料。

## 冲突或中断

连接中断先查状态，已成功的操作不重复。版本冲突读新稿再合并，后台占用就等任务结束。`outdated` 时不要套用旧页码。

- 仅原稿或页序变化，核对后用 `analysis recover <book_id> --input version.json`，文件只填旧稿的 `runId` 和 `baseRevision`。同页同图的记录沿用，换图重新看。接着用返回的新稿版本和 `pendingPages`，复核挪动处的衔接与页码引用。
- 正式版本也已更新时不能自动覆盖。用 `getInsightRun` 查旧目标，`getInsightPage` 加 `runId` 回看，保留有用文稿。只有获准放弃旧草稿才用 `ops call discardInsightDraft --params '{"book_id":"…"}' --input version.json`，再按现状重建。
