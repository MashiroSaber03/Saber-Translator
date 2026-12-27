# 5　按分镜绘制

用 `continuation status <book_id>` 核对本话计划、分镜和各页 `active`、`versions`。缺分镜或参考先回[分镜和参考](boards.md)。有画稿先看，能沿用的页不再画。

按[共用操作](../continuation.md#共用操作)提交纯绘制，`ordinals` 填本次实际待画的页码，按读序一次提交。省略页码会连已画的页一起重画。

```json
{"kind":"images","ordinals":[1,2,3]}
```

保留构图草图和已设定的排字方式。等待期间查原任务，中断时先用 `jobs list`、`jobs status <job_id>` 和工程状态确认已完成的页。失败先排查原因，只补仍需绘制的页。

首张画面自动采用，已有采用稿时新图是候选。记录实际出图版本，转到[逐页审阅](review.md)。只委托试画时，审完试画页就交付。
