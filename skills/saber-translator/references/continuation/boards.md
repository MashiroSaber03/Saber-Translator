# 4　分镜、参考与草图

新剧本先用[续写任务](../continuation.md#共用操作) `{"kind":"pages"}` 拆成逐页分镜。接手时只对缺失或需重新设计的页传 `ordinals`，这个任务会改写指定页。检查 `continuation status <book_id>` 的 `board`，不要拿过期分镜绘制。

## 核对参考

- 画风参考选能代表正文线条、上色和构图的原页。看实际选中的 `styleAssetIds`，必要时从 `source.json` 选画面。用 `ops call updateContinuationReferences --params '{"project_id":"…"}' --input refs.json --output refs-saved.json`。文件包含工程 `baseRevision`、按优先顺序排列的 `assetIds`。固定场景或道具时一并提交完整 `sceneReferences` 列表，项为 `kind`（location 或 prop）、`scene`、`name`、`assetId`。未改场景列表可省略。
- 从原图核对 `characters` 的姓名、别名和外貌。若档案混淆人物，先用 `updateContinuationCharacter` 修正本话的 `payload.description`，缺人用 `createContinuationCharacter`。已有合适造型就复用，缺参考或换装时再提交 `{"kind":"references"}`。
- 指定造型可用 `listContinuationForms` 查，`createContinuationForm` 新建。要修正错误裁图，用 `pages image <原页ID> source --region X Y W H --output cast.png` 取原图像素裁片，再用 `uploadContinuationFormReference` 传 `form_id`、`--file file=cast.png` 和含 `baseRevision` 的输入。需要定妆才用 `character_sheet` 和 `formId`，看图后用 `adoptContinuationFormImageVersion`。参数见 `ops describe <接口名> --request-only`。

## 绘制前看图

```sh
continuation proof <book_id> --with-references --output boards
```

从 `references.md` 打开图片，对照原页辨认人物、服装、场景及道具。认错人、裁掉关键特征或取图反复失败时，直接从原图裁片替换。按 `review.md` 打开各页草图。对照剧本，检查镜头能否连起来、人物动作和气泡是否读得顺。草图里的 P 是画格，字母对应人物，蓝框编号表示格号和句序。

`project.json` 含各页 ID、人物造型和历史版本。复制页码对应的 `0001.json` 等文件，保留 `baseRevision` 和完整 `payload`。改 `panels` 中的动作、格框、人物或对白，使用 `readingOrder` 指定 rtl / ltr。矩形为整页 0–1000 的左、上、右、下。每句独立对白要有位置框。改造型用 `characterFormIds` 将人物 ID 映射到造型 ID。同场景沿用名称，换装发生时写 `outfitChanges`。

```sh
ops call updateContinuationPage --params '{"page_id":"…"}' --input edited.json --output saved-page.json
```

改完用 `--pages <页码…>` 重新取校样复看，确认后进入[绘制](draw.md)。
