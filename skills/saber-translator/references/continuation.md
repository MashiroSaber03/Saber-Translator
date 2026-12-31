# 用 Saber 续写漫画

按[创作准备](continuation/prepare.md)确定委托范围。由你创作、审阅和决定返工，不启动整话自动任务。用户要分步确认时，保存并交到约定的停点。

全单记范围、已交话号和下一步，按话分目录。接手时用工程和已存校样核实进度，按需读对应指南。

自己制作新画时，两条渠道共用同一份校样。剧本落库后先做[分镜与参考](continuation/boards.md)，看过草图和原作参考再画。沿校样行记录用图、版本、审阅和取舍，换批时保留记录。已有成画按实际委托接手，不倒填制作记录。

| 阶段 | 分项待办 | 留给下一步 |
| --- | --- | --- |
| 1 [创作准备](continuation/prepare.md) | 核对委托和素材 · 选定路线 · 导入或接手 | 原书 ID、承接点、交付范围、故事目标、渠道和预算 |
| 2 [读原作](continuation/source.md) | 复用工程或正式分析，按需补读 · 对照原页核对人物和承接点 | 工程 ID、关键原页、承接事实、作品的看点与画法 |
| 3 [写剧本](continuation/story.md) | 接手定稿或安排这段故事 · 试排本话 · 通读并保存 | 本话看点、篇幅理由、剧本和版本 |
| 4 [分镜和参考](continuation/boards.md) | 逐格设计 · 看原图选参考、裁图绑定 · 连读草图并修订 | 分镜、参考图、修订页 |
| 5 [绘制](continuation/draw.md) | 接收已有画稿 · 分批绘制入库 · 核对首次露脸再沿用 | 可复用的画面、来源、页码、版本及用量 |
| 6 [审画与返修](continuation/review.md) | 逐页连读 · [单看人物](continuation/review.md#人物对照) · 决定修哪里、择稿复看 | 逐页记录、采用版本、待精修处 |
| 7 [排字与精修](continuation/lettering.md) | 打开排字章节 · 逐页看带字图 · 校对白、修画面、排字效并复看 | 排字章节 ID、最终校样 |
| 8 [连读和交付](continuation/delivery.md) | 核对导出 · 连读与返修 · 续下一话或交付 | 每话成品、工程和审稿入口、接续资料 |

只交文稿或分镜见[分话写作](continuation/story.md#写作与保存)。有剧本未分镜从第 4 步开始，有画稿待审修从第 6 步开始，只改字从第 7 步开始。已有成品、网页意见或要续下一话，见[交付与接手](continuation/delivery.md)。

## 共用操作

以下命令省略 `saber --json`。书 ID 指**原书**，工程 ID 指**当前话**。每次提交续写任务都带上这两个 ID，`run.json` 按各步骤填写。

```sh
ops call createContinuationRunJob --params '{"book_id":"…","projectId":"…"}' --input run.json
jobs wait <job_id> --brief --timeout 180
continuation status <book_id>
```

Saber 返回 `jobIds` 时逐个等到完成。超时用 `jobs status <job_id> --brief` 查进度，继续等原任务。失败或中断先核对工程和任务类型，再看[恢复指南](recovery.md)。重试沿用原快照，分镜、参考或配置已改就按新稿只提交缺页。接手时不重试自动创作和审片任务。

写操作使用打开该稿时的版本。冲突时重读最新稿再合并改动。校样和 `--output` 回执每轮用新路径。
