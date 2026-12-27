# 连接服务、查询接口与模型配置

已有服务和配置能完成委托时，沿用现状。只读当前需要的部分。

## 连接

| 使用方式 | 命令与核对项 |
| --- | --- |
| Windows 源码版 | 在项目根目录运行 `.\venv\Scripts\python.exe -m saber_cli --json status`。 |
| 打包版 | 用安装目录的 `saber.exe --json status`。已在启动器打开后端时直接连接。 |
| Docker | 沿用相同 Compose 项目及 GPU 覆盖文件。可直连就用宿主客户端。用 `docker compose exec -T saber saber --json status` 时文件路径在容器内，`docker compose cp` 用于传入原稿和取回成品。 |
| 公网账号 | `saber --server https://<host> auth login <username>`，密码用交互终端或私密 `--password-stdin`。查 `auth whoami` 与 `status`。公网模型密钥和过期租约由浏览器管理。 |

服务不通先核对地址、数据目录和启动状态。确认用户要启动且服务已停止，才用启动器、`saber serve` 或原有的 `docker compose up -d --wait`。不要另开空库。

## 查命令或接口

```sh
ops list --tag pages
ops describe <operationId> --request-only
ops call <operationId> --params '{"page_id":"…"}' --input change.json
```

- 查快捷命令用 `--help`。查底层接口名先用 `ops list --tag pages` 等按组查，再用返回的 `operationId`。路径和查询参数用 `--params`，版本头可用 `--headers '{"If-Match":7}'`。参数和头也可传 `'@params.json'`、`'@headers.json'`，`--input` 文件名不加 @。上传文件用 `--file FIELD=PATH`。
- 查退出码与 `ok`、`data` 或 `error`。后台任务用 `jobs wait <job_id> --brief --timeout 120`，即时操作用 `ops wait <operation_id> --timeout 60`。有多个 ID 就分别跟进。超时按 [recovery.md](recovery.md) 处理。

## 设备和本地模型

`status` 可查已装模型和调度限制，不能反映剩余显存。确认是本机 NVIDIA 时用 `nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv`。远程看服务端条件，余量未知先顺序跑。

`models list` 查 ID、大小、`installed` 和下载任务。只在获授权时用 `models install <id> ...` 补缺项。再看 `models list` 中的 `task` 与 `installed`，下载不走 `jobs wait`。OCR、修底选择回 [configuration.md](configuration.md)。

## 核对模型卡

用 `settings get` 按域找功能的 `onlineModelId`，在 `online_models.payload.models` 按卡 ID 定位。用 `connection.id` 找凭据摘要，核对 `hasKey` 和版本。同名卡也可能使用不同连接。

| 功能 | 所需能力与绑定 |
| --- | --- |
| 普通翻译 | `text`、`vision` 或 `translation`。翻译域 `translation.onlineModelId` |
| 高质量翻译 | `vision`。`hqTranslation.onlineModelId`，保留批大小与提示词 |
| AI 校对 | `vision`。`proofreading.enabled` 与每轮 `rounds[].onlineModelId` |
| 生图翻译 | `imageToImage`。`imageTranslation.onlineModelId`，提示词留空时沿用目标语言 |
| 视觉 OCR 和分析 | 用 `vision`。分析的聊天、向量、重排、文生图和图生图分别检查 |
| 字体匹配 | `font_matching.payload.provider` 选决策卡或 `valen`。本地配置 `Valen-0.8B` 或 `Valen-2B`，对应 `valen_08b`、`valen_2b`。建档与匹配见 [lettering.md](lettering.md) |

## 用户要求新增或切换卡时

优先用网页管理密钥。只有获授权且有安全凭据来源时才在本地用 CLI。密钥通过私密标准输入注入，不放进命令行、聊天、文件或日志。

1. **核对选择**。切换已有卡只改功能绑定。新增时按需用 `fetchModelCatalog` 查模型，`runConnectionTest` 的路径参数 `kind` 用 `online_model`，测试同一能力和连接，核对 `data.success`。测试也可能计费。
2. **准备改动**。用 `ops describe saveSettingsTransaction --request-only` 查结构。新卡写入 `online_models.payload.models`，包含独立 `id`、`modelName`、`operation`、`extraBody` 和 `connection`。新增预填来自 `providerDefaults`。只改一张卡的地址或密钥时保留卡 ID，分配新连接，不改其他卡。凭据编辑用 `credentialEdits`，域为 `online_model_connection`，`provider` 为连接 ID。
3. **绑定并保存**。按卡 ID 绑定，切离本地服务时移除同一选择的 `provider`。调用参数沿用对应卡的 `providerSettings`。用 `settings apply --input -` 一次保存变更行，保留该行其他字段，使用最新 `baseRevision`，新行用 0。
4. **读回确认**。核对目标绑定、凭据摘要和其他卡。已创建的任务换渠道见 [recovery.md](recovery.md)。
