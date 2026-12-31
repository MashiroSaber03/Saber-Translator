# 连接服务、查询接口与模型配置

已有服务和配置能完成委托时，沿用现状。只读当前需要的部分。

## 连接

| 使用方式 | 命令与核对项 |
| --- | --- |
| Windows 源码版 | 在项目根目录运行 `.\venv\Scripts\python.exe -m saber_cli --json status`。 |
| 打包版 | 用安装目录的 `saber.exe --json status`。已在启动器打开后端时直接连接。 |
| Docker | 沿用相同 Compose 项目及 GPU 覆盖文件。可直连就用宿主客户端。用 `docker compose exec -T saber saber --json status` 时文件路径在容器内，`docker compose cp` 用于传入原稿和取回成品。 |
| 公网账号 | `saber --server https://<host> auth login <username>`，密码用交互终端或私密 `--password-stdin`。查 `auth whoami` 与 `status`。公网模型密钥和过期租约由浏览器管理。 |

服务不通先核对地址、数据目录和启动状态。确认需要启动且服务已停止，才用启动器、`saber serve` 或原有的 `docker compose up -d --wait`。不要另开空库。版本不明时按 `ops describe` 核对本次要用的接口，存储版本号不能代表功能。

## 查命令或接口

```sh
ops list --tag pages
ops describe <operationId> --request-only
ops call <operationId> --params '{"page_id":"…"}' --input change.json
```

- 查快捷命令用 `--help`。查底层接口名先用 `ops list --tag pages` 等按组查，再用返回的 `operationId`。路径和查询参数用 `--params`，版本头可用 `--headers '{"If-Match":7}'`。`--params`、`--headers` 和 `--input` 都可直接传 JSON 文件路径，前两者也接受旧写法 `'@params.json'`。上传文件用 `--file FIELD=PATH`。
- 查退出码与 `ok`、`data` 或 `error`。后台任务用 `jobs wait <job_id> --brief --timeout 120`，即时操作用 `ops wait <operation_id> --timeout 60`。有多个 ID 就分别跟进。超时按 [recovery.md](recovery.md) 处理。

## 设备和本地模型

`status` 的 `installedModels` 是文件状态。看 `profile`、功能权限和调度限制。需要判断大模型资源且确认为本机 NVIDIA 时用 `nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv`。远端或容器以服务端为准。缺显存信息不能据此断定能跑或不能跑。

需要核对指定字体时用 `fonts list --filter "字体名或完整字体ID"`。接手精细编辑可用 `pages layers <page_id> --brief` 实际读取代表页，区分内核缺失和版本冲突。正常途径已验证过就不追加探测。

## 补齐本地模型

1. 缺项或需看进度时用 `models list <id> ...`，不知 ID 再列全部。按 `sizeBytes` 和 `partialBytes` 说明用途、大致下载量及已有替代方式。安装还需要解压空间。公网普通账号请管理员处理。
2. 获准后只装缺项，`models install <id> ...`。已装但怀疑文件损坏用 `models verify <id> ...`，只校验不下载，不例行扫描整库。
3. 两者共用服务端的安装任务。用 `models list <id> ...` 跟进 `task.modelIds`、进度及 `results`，不走 `jobs wait`。已有任务先等，别取消他人的下载。完成后确认目标项成功且 `installed` 为真。文件就绪不保证设备能加载。
4. 中断先查状态，获准的下载可对未完成项用原命令续传。失败先看原因，空间不足先处理空间，来源不可用可按授权换 `--source github` 或 `--source modelscope`。尊重主动取消。只在确认是本次任务且用户要停止时用 `models cancel`。

## 核对模型卡

用 `models bindings <用途> ...` 只查需要的绑定。不加范围为全局，翻译可加 `--chapter <书ID> <章节ID>`，分析和绘制可加 `--book <原书ID>`。看 `scope`、卡、`operation`、服务商和 `hasKey`。只有服务商名不代表已绑定在线卡，本地服务和浏览器凭据按实际连接判断。凭据已保存不等于额度、连通性已验证。准备时不发试译或试画。

| 功能 | 所需能力与绑定 |
| --- | --- |
| 页面处理 | `local` 看检测、OCR、消字和超分的选择。未指定章节时含新页样式，已有页面用 `pages get` 看实际修底方式 |
| 翻译 | `translation` 用 text、vision 或 translation。`hqTranslation` 和 `proofreading` 各轮用 vision。`imageTranslation` 用 imageToImage |
| 在线 OCR | `aiVisionOcr` 用 vision，`baiduOcr` 用 ocr |
| 分析 | `vlm` 用 vision，`chat` 用 text 或 vision，`embedding` 用 embedding。只在实际使用重排时查 `reranker` 的 rerank |
| Saber 绘制 | `imageEdit` 用 imageToImage，`imageGen` 用 textToImage |
| 字体匹配 | `font_matching.payload.provider` 选决策卡或 `valen`。本地配置 `Valen-0.8B`、`Valen-2B` 或 `Valen-Decision-1.5-4B-Q8`，对应 `valen_08b`、`valen_2b`、`valen_1_5_4b_q8`。建档与匹配见 [lettering.md](lettering.md) |

没绑定或需要换卡时，先用 `ops call getSettings --params '{"domains":"online_models"}'` 找同能力的现有卡，按卡 ID 和连接 ID 核对。已有卡只差绑定时，向用户说明可沿用哪张、只需改哪个范围。没有合适的卡再谈换方案或配置新服务。

## 用户要求新增或切换卡时

优先用网页管理密钥。只有获授权且有安全凭据来源时才在本地用 CLI。密钥通过私密标准输入注入，不放进命令行、聊天、文件或日志。

1. **核对选择**。切换已有卡只改功能绑定。新增时按需用 `fetchModelCatalog` 查模型，`runConnectionTest` 的路径参数 `kind` 用 `online_model`，测试同一能力和连接，核对 `data.success`。测试也可能计费。
2. **准备改动**。用 `ops describe saveSettingsTransaction --request-only` 查结构。新卡写入 `online_models.payload.models`，包含独立 `id`、`modelName`、`operation`、`extraBody` 和 `connection`。新增预填来自 `providerDefaults`。只改一张卡的地址或密钥时保留卡 ID，分配新连接，不改其他卡。凭据编辑用 `credentialEdits`，域为 `online_model_connection`，`provider` 为连接 ID。
3. **绑定并保存**。按卡 ID 绑定，切离本地服务时移除同一选择的 `provider`。调用参数沿用对应卡的 `providerSettings`。用 `settings apply --input -` 一次保存变更行，保留该行其他字段，使用最新 `baseRevision`，新行用 0。
4. **读回确认**。核对目标绑定、凭据摘要和其他卡。已创建的任务换渠道见 [recovery.md](recovery.md)。
