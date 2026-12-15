# 连接 Saber 和选择模型

## 先确认用的是哪套服务

- 源码版从仓库根目录运行项目虚拟环境里的 Python，如 Windows 的 `.\venv\Scripts\python.exe -m saber_cli --json status`。打包版使用安装目录的 `saber.exe`。已在启动器启动后端时，直接连接同一端口。确认本机服务确实停止、用户希望启动时，可从启动器启动或用 `saber serve` 前台运行，回到另一个终端连接。核实端口、数据目录，避免误开空库。
- Docker 复用部署的 Compose 项目、工作目录及覆盖文件，含 GPU 版。先检查 `docker compose ps`，需要启动时用 `docker compose up -d --wait`。宿主机客户端能直连就用宿主机路径。若用 `docker compose exec -T saber saber`，输入、输出都在容器内，例如把目录复制到新的临时路径 `docker compose cp ./manga saber:/tmp/input-01`，导入 `/tmp/input-01`，交付时 `docker compose cp saber:/tmp/output-01.zip ./output-01.zip`。
- 公网账号用 `saber --server https://<host> auth login <username>`，密码走交互终端或私密 `--password-stdin`。会话按服务地址分开。用 `auth whoami` 和 `status` 确认账号及权限。公网模型密钥在浏览器里管理，租约过期时由持有密钥的浏览器重新连接。

## 先看已保存的配置

- `models list` 查看本地模型 ID、体积、`installed` 和下载任务。按当前检测、OCR、自动颜色和修复设置补缺。默认检测细化、Manga OCR、自动文字色和 LaMa Manga 的常见组合为 `detector_default saber_yolo manga_ocr ocr_48px lama_manga`。换检测器时留意掩膜仍需默认检测模型。用 `models install <id> ...` 安装缺项，默认自动选源。跟踪 `models list` 中 `task` 和具体模型的 `installed`，下载任务不走 `jobs wait`。
- `settings get` 中按 `domain` 查 `settings`、`providerSettings` 和 `credentials`。用 `online_models.payload.models` 内的卡片 ID 关联功能的 `onlineModelId`，再用卡的 `connection.id` 找凭据摘要。确认 `hasKey` 和版本。相同供应商、模型名或显示名可能对应不同卡和密钥。
- 普通翻译可用 `text`、`vision` 或 `translation`。高质量翻译、AI 校对、视觉 OCR 和漫画视觉分析用 `vision`。生图翻译用 `imageToImage`。漫画分析的聊天、向量、重排、文生图和图生图槽位分开核对。配置已满足请求时不改全局设置。

## 本地新增或绑定卡片

优先让用户在现有网页管理密钥。已获授权且有安全凭据来源时，可按以下流程走 CLI。密钥只能在进程内注入私密标准输入，避免出现在命令行、临时文件、日志和聊天里。

1. 对兼容服务商使用实际供应商 ID，例如 `custom`。选填的模型列表查询用 `ops call fetchModelCatalog --input -`，传 `provider`、`domain`、`baseUrl` 和 `secret`。连接测试用 `ops call runConnectionTest --params '{"kind":"online_model"}' --input -`，传卡片的 `provider`、`operation`、`model`、`baseUrl` 和 `secret`，检查 `data.success`。测试也可能计费。
2. 查 `ops describe saveSettingsTransaction --request-only`，从已读设置构造一次 `settings apply --input -`。仅提交要变更的行，每行保留完整的其他字段，使用当前 `baseRevision`，新行用 0。
   - 新增时在 `online_models` 的 `payload.models` 追加 `{"id":"<新卡 UUID>","modelName":"<模型>","operation":"text","extraBody":{},"connection":{"id":"<新连接 UUID>","provider":"custom","baseUrl":"<基础地址>"}}`。更新该供应商的新增预填 `payload.providerDefaults.custom`，保留其他预填和旧卡。只切换已有卡就跳过新增和凭据编辑。
   - 沿用已确认的供应商预填时，可直接复用那份 `connection`，无需读出或重新提交密钥。新连接需凭据时在 `credentialEdits` 中用 `domain=online_model_connection`、`provider=<新连接 UUID>`、`baseRevision=0`、唯一 `clientRef`，私密注入 `secret.api_key`。
   - 只改一张卡的地址或密钥时，保持卡 ID 不动，给该卡分配新的连接和凭据，保留其他卡和 `providerDefaults` 原样。旧连接可能仍被其他卡或已排队任务引用。只改显示名或模型名时保留原连接。
   - 按下表保存功能绑定。调用选项按已有对应功能和卡 ID 的 `providerSettings` 行保存，勿重复填地址和密钥。
3. 重新读取设置，核对绑定、凭据摘要及其他卡未变。切换已创建任务的渠道见[恢复指南](recovery.md)。

## 翻译服务绑定

下表路径相对于 `translation` 域的 `payload`。用卡片 UUID 绑定，切离本地服务时移除同一选择中的 `provider`。

| 用途 | 保存位置与检查项 |
| --- | --- |
| 普通翻译 | `translation.onlineModelId`，保留现有翻译模式和提示词 |
| 高质量翻译 | `hqTranslation.onlineModelId`，检查批大小与提示词 |
| AI 校对 | 打开 `proofreading.enabled`，设置 `proofreading.rounds[].onlineModelId`。缺轮次时可沿用 `hqTranslation` 的选项结构，给每轮独立的 UUID `id`、`name` 和校对用的 `prompt` |
| 生图翻译 | `imageTranslation.onlineModelId`。该节 `prompt` 留空沿用有效目标语言。调用参数是 `rpmLimit`、`timeoutSeconds`、`businessRetries` 和 `transportRetries` |
