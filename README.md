<p align="center">
    <img src="pic/logo.png" alt="Saber-Translator Logo" width="200">
</p>

<h1 align="center">Saber-Translator</h1>

<p align="center">
    ✨ 你的专属 AI 漫画翻译与管理神器，集翻译、编辑、书架管理、智能分析于一体！✨
</p>

<p align="center">
    <a href="https://github.com/MashiroSaber03/Saber-Translator/stargazers">
        <img src="https://img.shields.io/github/stars/MashiroSaber03/Saber-Translator?style=social" alt="GitHub stars">
    </a>
    <a href="LICENSE">
        <img src="https://img.shields.io/badge/License-GPL3.0-yellow.svg" alt="License">
    </a>
</p>

<div align="center">
    <a href="https://github.com/MashiroSaber03/Saber-Translator/issues">问题反馈 / 建议</a>
    |
    <a href="http://www.mashirosaber.top" target="_blank">使用教程</a>
    |
    <a href="https://saber.mashirosaber.work/" target="_blank">在线体验站</a>
</div>

---

## ✨ 主要功能

Saber-Translator 提供了一站式的漫画翻译与管理解决方案，集成了从内容导入、翻译编辑、书架管理到智能分析的完整工作流。

### 🔄 核心翻译流程

```
📥 导入漫画 → 🔍 文本检测 → 📝 OCR识别 → 🌐 AI翻译 → 🎨 图像修复 → ✏️ 文字渲染 → 📤 导出
```

<table>
<tr>
<th>模块</th>
<th>功能</th>
<th>支持选项</th>
</tr>
<tr>
<td><b>📥 文件导入</b></td>
<td>支持多种格式上传</td>
<td>图片及图片文件夹 / PDF / ZIP、CBZ / MOBI、AZW、AZW3</td>
</tr>
<tr>
<td><b>🔍 文本检测</b></td>
<td>自动识别漫画气泡/文本区域</td>
<td>Default (DBNet) / CTD / YSGYolo / SaberYOLO / 手动标注</td>
</tr>
<tr>
<td><b>📝 OCR 识别</b></td>
<td>多引擎多语言文字识别</td>
<td>MangaOCR (日语) / 48px OCR / PP-OCRv6 Medium / PaddleOCR-VL 1.6 / 百度OCR / AI视觉OCR；支持 MangaOCR 与 48px 混合识别</td>
</tr>
<tr>
<td><b>🌐 AI 翻译</b></td>
<td>多服务商翻译引擎</td>
<td>SiliconFlow / DeepSeek / Gemini / 火山引擎 / Ollama / Sakura 等</td>
</tr>
<tr>
<td><b>🎨 图像修复</b></td>
<td>消除原文文字</td>
<td>lama漫画(推荐，默认) / 纯色填充 / lama通用 / lama速度</td>
</tr>
<tr>
<td><b>✏️ 文字渲染</b></td>
<td>将译文嵌入图片</td>
<td>自定义字体/字号/颜色/描边/方向/位置</td>
</tr>
<tr>
<td><b>📤 导出下载</b></td>
<td>多格式导出</td>
<td>JPG / PNG / ZIP / PDF / CBZ</td>
</tr>
</table>

> 💡 **高质量翻译模式 (Beta)**: 使用多模态模型进行多图上下文感知翻译，通过结合多张图片信息提升翻译连贯性和准确性。

也可选择 **AI 校对** 或 **仅消字**，按当前图片或批量范围处理。书籍可独立设置术语表和禁翻表。

### 🌸 网页漫画翻译扩展

商店安装：[Edge 浏览器插件](https://microsoftedge.microsoft.com/addons/detail/saber-%E6%BC%AB%E7%94%BB%E7%BF%BB%E8%AF%91/obhjpabpgnenlgcakbiaoekdjfjfcmbm) · [Chrome 浏览器插件](https://chromewebstore.google.com/detail/saber-%E6%BC%AB%E7%94%BB%E7%BF%BB%E8%AF%91/eocjphcpiagifkhfigoekaemdbbfdcjl)

桌面版 Chrome/Edge 扩展支持站点识别、DOM Agent 和手选同类图片，确认后调用本机 Saber 翻译并在网页原位置显示译图。悬浮窗内可修改配置、操作任务，也可选择“仅导入书架”或“下载原图”。连接接口默认关闭，需在桌面控制中心启用并配对。

刷新、关闭标签页或离开漫画页面会清理临时翻译任务和数据；需要保留时请先导入书架。安装、配置范围与商店更新说明见 [浏览器扩展文档](browser-extension/README.md)。

### 🖥️ 桌面控制中心与任务中心

桌面控制中心提供后端启停、运行日志、基础设置和常驻模型管理。GUI、Web 与浏览器扩展共用任务中心，可查看进度、暂停、恢复、取消或重试任务。普通翻译和分析任务关闭 Web 页面后仍继续执行，后端需保持运行。

### 🧩 插件与插件助手

在“设置 → 插件管理”中安装、配置和启用插件，也可让插件助手根据自然语言需求创建或修改插件。助手会先判断需求是否受现有接口支持，执行过程可在任务中心查看。插件开发与包格式见 [插件文档](plugins/README.md)。

### 🛠️ 编辑与管理功能

| 功能 | 说明 |
|------|------|
| **编辑模式** | 翻译后精细调整：修改文本/字体/颜色/位置，内置标注功能可手动绘制/调整文本框 |
| **后端持久化** | 图片导入后立即进入后端书籍/章节，任务和编辑结果持续落库 |
| **文本导入导出** | Saber JSON 导入导出、LabelPlus 文本导出，便于协作校对 |

### 📚 书架系统

<table>
<tr>
<td width="33%" align="center"><b>📖 书籍管理</b><br/>创建/编辑/搜索/批量操作</td>
<td width="33%" align="center"><b>📑 章节管理</b><br/>创建/排序/自动统计</td>
<td width="33%" align="center"><b>🏷️ 标签系统</b><br/>分类/筛选/自定义颜色</td>
</tr>
</table>

### 📖 漫画阅读器

支持单页、双页、纵向连续和横向连续阅读，可调整左右阅读方向、双页偏移与图片适配方式；支持原图/译图切换、章节导航和键盘翻页。

### 🧠 Manga Insight 智能分析

> 🔮 基于 AI 的漫画内容深度理解引擎

| 功能 | 说明 |
|------|------|
| **内容分析** | 角色识别、剧情梳理、对话提取 |
| **任务管理** | 全书/增量/章节分析，支持暂停恢复 |
| **智能问答** | 基于分析结果对漫画具体情节进行智能问答 |
| **向量检索** | 语义搜索快速定位内容 |

还提供漫画续写与角色工坊，可根据漫画分析生成剧情角色卡或人格角色卡，直接对话，或导入 SillyTavern 使用。

## ✨ Demo (效果示例)

<div align='center'>
    <img src="pic/interface.png" width="80%" alt="Saber-Translator 翻译界面">
    <p>_✨ Saber-Translator 翻译界面概览 ✨_</p>
</div>
<div align='center'>
    <img src="pic/bookshelf-display.png" width="80%" alt="书架管理界面">
    <p>_📚 Saber-Translator 书架管理界面概览 📚_</p>
</div>

**翻译效果对比：**

<div align='center'>
    <table style="width: 80%; border-collapse: collapse;">
        <tr>
            <th style="width: 50%; border: 1px solid #ddd; padding: 8px; text-align: center;">翻译前</th>
            <th style="width: 50%; border: 1px solid #ddd; padding: 8px; text-align: center;">翻译后</th>
        </tr>
        <tr>
            <td style="border: 1px solid #ddd; padding: 8px; text-align: center;">
                <img src="pic/before1.png" width="90%" alt="翻译前图片 1">
            </td>
            <td style="border: 1px solid #ddd; padding: 8px; text-align: center;">
                <img src="pic/after1.png" width="90%" alt="翻译后图片 1">
            </td>
        </tr>
        <tr>
            <td style="border: 1px solid #ddd; padding: 8px; text-align: center;">
                <img src="pic/before2.png" width="90%" alt="翻译前图片 2">
            </td>
            <td style="border: 1px solid #ddd; padding: 8px; text-align: center;">
                <img src="pic/after2.png" width="90%" alt="翻译后图片 2">
            </td>
        </tr>
    </table>
</div>
<br/>

## ✨ 使用方式

### Docker 部署

Docker 预览版提供 `linux/amd64` CPU 和 NVIDIA CUDA 13.0 镜像，发布在 [3325273536/saber-translator](https://hub.docker.com/r/3325273536/saber-translator/tags)。下载仓库 `dev` 分支的 [compose.yaml](compose.yaml) 后，在文件所在目录运行 `docker compose up -d --wait`，再打开 `http://127.0.0.1:5000`。GPU 版还需要 [compose.gpu.yaml](compose.gpu.yaml)，运行以下命令。

```sh
docker compose -f compose.yaml -f compose.gpu.yaml up -d --wait
```

Windows GPU 部署使用 Docker Desktop 的 WSL 2 后端。Linux GPU 部署需要兼容驱动和 NVIDIA Container Toolkit。镜像已包含网页和编辑内核。进入「设置 → 更多 → 模型管理」按需安装模型，也可以用容器内的 CLI 下载。

Compose 默认监听宿主机回环地址，可用 `SABER_PORT` 指定本机端口。数据卷包含工程、配置和存储升级备份，模型卷单独保存权重。升级时更新 Compose 文件，用相同的 Compose 项目执行 `docker compose pull` 和 `docker compose up -d --wait`。`SABER_IMAGE_TAG` 可固定到 Docker Hub 上的指定标签。

用 `docker compose ps` 查看服务健康状态，用 `docker compose logs -f saber` 查看启动或任务日志。`docker compose down` 移除容器并保留命名卷。GPU 部署在这些命令中沿用启动时的两份 Compose 文件。

需要账号和远程访问的部署沿用公开模式。给 Launcher 设置 `--profile public --host 127.0.0.1 --data-dir /var/lib/saber/data-v2` 及 `SABER_V2_PUBLIC_HOST`，由同一网络命名空间内的 HTTPS 反向代理对外提供服务。

### 通过 CLI 和 Agent 使用

打包版在 `Saber-Translator.exe` 同级提供 `saber.exe`。源码版运行 `python -m saber_cli`，容器内运行 `docker compose exec -T saber saber`。同一实例的网页与 CLI 共用工程、任务和设置。

将 [官方 Saber Skill](skills/saber-translator/SKILL.md) 所在目录连同 `references` 交给 Agent，就可以说“用 Saber Skill 把这个目录里的漫画精翻成简体中文，给我 ZIP”。Agent 先看稿和核对配置，再用 Saber 批量初翻，逐页对照原稿和译图，集中精修、复审后交付。

要创作后续故事，可以说“用 Saber Skill 把这篇漫画续写一话，剧情自由发挥，最后给我 PDF”。[续写指南](skills/saber-translator/references/continuation.md)从原图分析、剧本和分镜带到绘制、审阅、独立排字和交付，无需先翻译。用 `continuation status <原书ID>` 看进度，`continuation source <工程ID> --output source` 读取工程绑定的原作资料，`continuation proof <原书ID> --with-references --output proof` 查看分镜、参考图和已采用的画面。取校样不会调用生图模型。

手动使用 CLI 时，先用 `saber --json status` 检查服务。后端已运行就直接连接，需要启动本机服务时用 `saber serve`。其他实例在子命令前传 `--server <origin>`，账号服务通过 HTTPS 执行 `saber auth login <username>`。公开模式的密钥在浏览器管理，CLI 只显示凭据状态与版本。

**从原稿到校样**。导入时记下返回的书、章节和任务 ID。已有章节用 `chapters import <chapter-id> <folder-or-archive>`。核对[翻译配置](skills/saber-translator/references/configuration.md)后再提交翻译。

```sh
saber --json books import "原稿" --title "书名" --chapter "篇名"
saber --json jobs wait <import-job-id> --brief
saber --json chapters info <book-id> <chapter-id>
saber --json jobs submit translate <chapter-id>
saber --json jobs wait <translation-job-id> --brief
saber --json chapters review <chapter-id> --with-bubbles --output review
```

[审稿](skills/saber-translator/references/proofreading.md)目录包含按读序排列的 `dialogue.jsonl` 和逐页清单 `review.md`。点页码看框号与样式，点图片看原译对照。长图自动分段。`--with-bubbles` 需要编辑权限，近照标出字号、方向和对齐。x、y 表示译文字层中心相对原文检测框中心的偏移，单位为原图像素。按需加 `--with-clean` 看底图、`--with-checkpoints` 备份、`--check-unchanged` 查原译相同的框。

**改稿与交付**。按[页码和框号](skills/saber-translator/references/revision.md)写 `changes.json`，如 `{"2":{"1":"好久不见！","4":{"fontSize":24}}}`。CLI 先核对校样版本，再逐页保存。中途冲突按 [恢复指南](skills/saber-translator/references/recovery.md) 确认已保存页。复审换新目录，之后有返工用 `--pages` 只取返工页的新校样。

```sh
saber --json chapters revise <chapter-id> --review review --input changes.json
saber --json chapters review <chapter-id> --with-bubbles --output final-review
saber --json export chapter <chapter-id> --output final.zip
saber --json export check final.zip
```

整本用 `export book <book-id> --output final.zip`。整章按原 PDF 页序交付时用 `export chapter <chapter-id> --output final.pdf --paper-from original.pdf` 沿用原稿纸张尺寸。`export check` 按页序检查 ZIP、CBZ 和 PDF，也可检查单图和 PSD。用 `export check final.pdf --output printed` 将 PDF 渲染到新目录逐页复看。交付格式见 [导出指南](skills/saber-translator/references/delivery.md)。

**网页审稿**。精翻交付时，Agent 会用 `saber --json review link <chapter-id>` 取得当前服务上的审稿链接。在原图和精翻图旁逐页填写意见，移开焦点会自动保存，也可点击「保存意见」。写完后告诉 Agent“按我的意见返修并重新打包”。Agent 用 `saber --json review feedback <chapter-id>` 读取意见和对应页面，在原工程改稿，重新导出后仍可从原链接查看最新译图。

**精细编辑**。按 [PhotoCraft 图层指南](skills/saber-translator/references/layers.md) 准备 `edits.json`。用 `pages layers <page-id> --brief` 找图层，`pages preview <page-id> --input edits.json --region X Y W H --compare --output proof.png` 对照原图试排。选定后用 `pages edit-layers <page-id> --input edits.json` 保存同一份修改。另见 [封面和艺术字](skills/saber-translator/references/lettering.md)、[局部修复](skills/saber-translator/references/retouching.md) 和 [PSD 交付](skills/saber-translator/references/layers.md)。

`saber ops list` 和 `saber ops describe <operationId> --request-only` 按当前服务查询接口和参数。任务中心用 `jobs wait`，即时操作用 `ops wait`。漫画问答和角色工坊助手需收到完成事件才算成功，检查退出码和最终 JSON。

只安装了 Docker 时，直接用 Compose 传输宿主机文件。以下命令在 Compose 文件所在目录执行。`export asset` 使用导出任务完成后返回的 `assetId`。

```sh
docker compose cp ./manga saber:/tmp/saber-input
docker compose exec -T saber saber --json chapters import <chapter-id> /tmp/saber-input
docker compose exec -T saber saber --json export asset <asset-id> --output /tmp/saber-export.zip
docker compose cp saber:/tmp/saber-export.zip ./chapter.zip
```

### 快速上手

1.  **下载最新版本**: 前往 [Releases](https://github.com/MashiroSaber03/Saber-Translator/releases) 页面，或加入 QQ 群下载 Windows CPU/GPU 包。没有可用 NVIDIA 显卡时选择 CPU 版；GPU 版使用 CUDA 13.0，需要兼容的 NVIDIA 显卡和驱动。其他系统暂未提供自动构建的安装包。
    - 1群: 1041505784
    - 2群: 1047553423
    - 3群: 536706173
    - 4群: 1074032394
2.  **解压**: 下载同版本、同类型的全部 `.7z.*` 分卷，放在同一目录，用 7-Zip 或 Bandizip 从 `.7z.001` 解压。保留完整程序目录，不要单独移动 EXE。CPU/GPU 包不附带模型权重。
3.  **运行程序**: 在 Windows 解压目录中找到 `Saber-Translator.exe`，双击运行。
4.  **启动后端**: 桌面控制中心会立即打开，桌宠同时出现；点击“启动后端”后，控制中心会启动相互隔离的 API 与 Worker，并按设置打开 Web 界面（默认 `http://127.0.0.1:5000/`）。
5.  **安装模型与配置**: 启动后进入“设置 → 更多 → 模型管理”，按需下载检测、OCR 和修复模型，或点击“一键安装全部”。源码版和打包版操作相同；下载可取消、重试和续传，已有模型会复用。
6.  **导入与配置**　从书架创建书籍和章节，或进入“快速翻译”导入漫画。在“设置 → 在线模型”添加模型卡，再到翻译服务和 OCR 设置选择对应模型。也可在选卡时快捷添加。
7.  **翻译**: 在左侧选择“翻译当前图片”“翻译所有图片”等操作模式，再点击启动按钮。可在任务中心查看、暂停、恢复、取消或重试。
8.  **查看与下载**: 在主界面查看翻译结果，使用右侧缩略图切换图片，调整显示大小，并通过下载按钮获取翻译后的文件。
9.  **详细教程**: 参考 [使用教程](http://www.mashirosaber.top) 获取更详细的步骤和技巧。

源码 main/dev 保留“从网页导入”入口，release 发行包已隐藏此入口；浏览器漫画翻译扩展仍可使用。

### 数据保存与更新

翻译页的编辑和设置修改会自动保存到后端。快速翻译内容也会保留，直到主动重置工作区，可通过“保存到书架”长期整理。角色工坊会自动保存编辑，也可点击“保存”立即写入。

- **数据位置**：打包版默认在 EXE 同级的 `data-v2`，源码版默认在项目内 `data-v2`；可用 `--data-dir` 指定其他目录。
- **更新程序**：保留整个数据目录和 `models` 模型目录；解压到新位置时，将原程序目录的 `data-v2` 和 `models` 一并迁入。备份或搬迁前先退出桌面和后端。
- **旧版兼容**：重构前无版本标记的数据目录不支持直接升级，请保留原目录并为新版选择新目录。已有版本的数据由程序检查是否支持升级。应用版本与存储版本独立，详细说明见 [存储与升级文档](docs/storage-migrations.md)。

### 编辑模式

<div align='center'>
    <img src="pic/Editor.png" width="80%" alt="Saber-Translator 编辑模式示例">
    <p>_✨ Saber-Translator 编辑模式示例 ✨_</p>
</div>

翻译完成后，点击图片上方的“**切换编辑模式**”按钮进入编辑模式，可进行以下操作：

**气泡编辑**：
*   选择气泡后可修改文本、字体、字号、颜色、填充色、排版方向、旋转角度、位置偏移
*   所有更改实时预览，支持一键应用样式到全部气泡
*   修改文字颜色和描边颜色会实时应用，无需额外点击确认；描边宽度支持小数调整

**精细编辑**

*   用文字工具选中一段文字，复制到同一精细编辑器的另一文字图层时，会保留各段的字体、字号和颜色。按 `Ctrl+Enter` 确认编辑。
*   选中单个字符时，如果字体提供了 OpenType 替代字形，可以直接在画布上点选预览。原字符保持不变，切回普通编辑后仍可继续改字。
*   字体列表会显示已安装的款式。精细编辑先加载当前页所用字体和必要的回退字体，预览或选择其他款式时再加载。

**标注功能**：

*   绘制/移动/调整/删除文本框，解决自动检测不准确的问题
*   支持自动检测辅助、批量检测所有图片
*   可使用手动标注框进行翻译

### 高质量翻译模式

在“设置 → 翻译服务 → 高质量翻译”中选择文本-视觉模型，再从左侧操作模式启动“高质量翻译”。模型会结合多张图片及其原文翻译连续对白。

*   **配置**　在模型卡中管理服务地址和 API Key，在高质量翻译子页调整批次大小、RPM 限制、重试次数、流式调用、强制 JSON 输出、附加请求字段和翻译偏好。
*   **流程**:
    1.  程序会先对图片执行文本检测、OCR 与颜色提取。
    2.  然后把每张图的原文文本组织成 JSON，同时保留原图上下文。
    3.  系统会根据“每批次图片数”把多张图片与对应文本分批发送给多模态模型。
    4.  AI返回批量翻译结果后，程序会将译文回填到对应图片与气泡。
    5.  最后再执行背景修复与重新渲染，生成最终译图。
*   **适用场景**: 当漫画对话连贯性要求较高，且单个气泡的独立翻译效果不佳时，可以尝试此模式。
*   **注意**: 此模式会消耗更多的处理时间和API配额，因为它需要对所有图片进行多次处理和AI调用。请确保你的API Key有足够的额度，并根据服务商的限制合理配置RPM。

### 生图翻译

在“设置 → 翻译服务 → 生图翻译”选择图生图模型。可在提示词中指定译文语言和排版要求，也可恢复默认提示词。按需调整 RPM、超时和重试次数。启动生图翻译后，模型直接根据原图生成译图。

### AI 校对与仅消字

*   **AI 校对**　在“设置 → 翻译服务 → AI 校对”中添加校对轮次并选卡，再从左侧操作模式启动，对已有译文进行校对。
*   **仅消字**: 选择“仅消除当前文字”或“消除所有图片文字”，生成不含译文的背景图，便于后续手工排版。
*   **术语与禁翻**: 在左侧书籍设置中管理当前漫画的术语表和禁翻表，用于统一专有名词或保留指定内容，不影响其他书籍。

### 书架系统

书架系统提供了完整的漫画管理功能，让你的翻译项目井井有条：

*   **访问书架**: 点击导航栏的"书架"按钮进入书架管理界面.
*   **创建书籍**: 点击"新建书籍"，输入书名，可选择上传封面图片和添加标签.
*   **管理章节**: 进入书籍后，可以创建、编辑、删除和排序章节.
*   **翻译章节**: 点击章节进入翻译工作区；导入、翻译、分析和编辑结果都由后端强制持久化，不依赖浏览器自动保存。
*   **阅读模式**: 完成翻译后，可以进入阅读器查看翻译成果.
*   **标签管理**: 在书架页面可以创建和管理标签，为书籍分类整理.

### 漫画阅读器

从书籍章节进入阅读器，在阅读设置中选择单页、双页、纵向连续或横向连续模式。

*   **翻页与方向**: 单页、双页模式可点击左右翻页标识或使用方向键；按漫画排版选择从左到右或从右到左阅读。
*   **双页配对**: 两页配对不合适时，可使用“双页错开一页”调整。
*   **显示与导航**: 可调整图片适配方式、切换原图/译图，按页码跳转或切换章节；图片按可见范围加载，减少长章节的内存占用。

### 浏览器扩展的配置与任务

完成前述配对后，悬浮窗内的“翻译”“配置”“任务”页签即可完成主要操作，无需反复跳转 Web 页面。

*   **选择图片**: 三种识别方式分别执行各自的流程；“点选同类图片”需要先手动点击一张漫画图。已有适配规则通过“使用上次规则”单独使用。
*   **修改配置**: OCR、检测和翻译服务复用翻译器配置；插件文本样式独立保存，可在悬浮窗或 Web“设置 → 浏览器插件”中修改。新配置在重新开始翻译时生效。
*   **保留或下载**: 选图后可直接“仅导入书架”或“下载原图（ZIP）”，两者只处理当前勾选图片，不启动翻译。收起悬浮窗不会取消任务，退出漫画页面则会清理临时数据。

### 使用插件助手

在插件管理中描述需求，确认方案和目标插件后开始执行；助手会校验生成结果，通过后安装插件。执行进度和失败重试使用同一个任务中心。

已完成的会话用于查看过程和结果，需要继续调整时使用“修改插件”创建新的修改会话。卸载后插件不再用于新任务，历史任务仍需要的版本会保留供恢复和重试使用。

### Manga Insight 智能分析

Manga Insight 是一个基于 AI 的漫画内容深度理解引擎，它能够分析漫画原图、提取剧情信息、构建知识库，并支持基于分析结果的智能问答。

#### 1. 分析任务管理

*   **多种分析模式**:
    *   **全书分析**: 从头到尾分析整本漫画，适合首次分析。
    *   **增量分析**: 仅分析新增的章节/页面，适合连载漫画的更新。
    *   **章节分析**: 分析指定章节，适合部分内容重新分析。
    *   **批量页面分析**: 分析指定的多个页面，适合精细化调整。
*   **任务控制**: 分析过程中支持**暂停**、**恢复**、**取消**操作，任务进度实时可见。
*   **任务历史**: 查看历史分析任务的状态和结果。

#### 2. 分析层级与全书上下文

漫画分析直接读取原图，无需先做 OCR、翻译或人工校对。默认每批分析 5 页，每 5 个批次生成一份段落总结，最后汇总全书。在“设置 → 批量分析”中可以更改分组大小、增删中间层，或调整上文参考批次数。选择章节只决定分析范围，连续的页面可以跨章分组。

程序按页码把可用的全书总览、剧情导读和逐页资料组装成一份全书上下文，不额外请求模型。某组总结缺失时只用下层资料补齐该范围，未分析的页码会明确标出。长篇优先保留细节，超出预算时按完整的页码范围逐层汇总。

全书上下文采用内置 [Qwen3 分词器](src/backend_v2/insight/qwen3/README.md) 离线计数，正文最多 90 万 tokens，为 100 万上下文窗口预留任务指令和输出空间。不同模型的计数会有差异。全书概览、全局问答、时间线、续写脚本和角色生成会向对应模型发送这份资料，长篇的请求费用与耗时可能明显增加。

#### 3. 智能问答 (RAG)

基于检索增强生成 (RAG) 技术，支持对漫画内容进行智能问答：

*   **两种问答模式**:
    *   **精确模式**: 使用向量检索定位相关页面，适合具体问题（如"第15页发生了什么"）
    *   **全局模式**: 读取全书上下文，适合总结性问题（如"故事的主题是什么"）
*   **混合检索**：综合页面语义、事件所在范围和全书关键词匹配，按页合并结果。同一页不会因为有多条事件重复占位。问题中明确写出“第 12 页”时，精确模式直接查对应的分析记录。
*   **Reranker 重排序**: 支持 Jina、Cohere、SiliconFlow、BGE 等重排序模型，提升检索精度。
*   **推理检索**: 启用后把复合问题拆成多个查询变体，统一检索并合并去重后回答。
*   **父子块检索**: 为命中页附上同一版分析的剧情导读和相邻页摘要，便于核对跨页对话。相同的资料只发送一次。
*   **引用定位**: 回答时自动标注引用的页码，支持点击跳转到对应页面。

#### 4. 多模板概述生成

支持多种风格的概述生成，满足不同场景需求：

| 模板 | 说明 |
|------|------|
| 📖 故事概要 | 完整的剧情回顾，包含所有剧透 |
| 🎁 无剧透简介 | 不含关键剧透的故事简介，适合推荐给朋友 |
| ⏪ 前情回顾 | 精炼版剧情回顾，适合接续阅读前快速回忆 |
| 👥 角色图鉴 | 详细的人物介绍和关系梳理 |
| 🌍 世界观设定 | 故事的世界观、势力、规则等背景设定 |
| ✨ 名场面盘点 | 精彩场景和高光时刻回顾，附页码定位 |
| 📝 阅读笔记 | 结构化的阅读笔记，包含要点和思考 |

#### 5. 剧情时间线

*   **增强模式**: 使用 LLM 智能整合事件，生成结构化的剧情弧和角色行动线。
*   **简单模式**: 直接提取关键事件列表，按页面顺序排列。
*   **可视化展示**: 时间线数据可在界面中直观查看。

#### 6. 向量检索系统

*   **双层索引**: 页面级向量（page_summary）+ 事件级向量（key_events）
*   **语义搜索**: 输入关键词或描述，快速定位相关内容。
*   **重建向量**: 支持在更换 Embedding 模型后重新构建向量索引。

#### 7. 续写与角色工坊

在漫画分析中选好书籍后，可通过“实验性功能”打开“漫画续写”或“角色工坊”的独立页面。返回分析时会回到同一本书的“实验性功能”。

*   **漫画续写**: 基于已有剧情和角色设定编写续写故事、逐页调整分镜、生成和下载画面。续写草稿沿用保存时的分析版本。指定原作承接页时只组装截至该页的原作资料，跨越截止页的总结不参与。相关生成任务可在任务中心查看。模型直接在画面中绘字时偶尔会混用简繁。需要按原文逐字呈现时，可启用「对白独立排字」。
*   **角色工坊**支持从增强时间线中的人物生成角色卡，也可以空白新建或导入已有卡片。

在“角色资源”选择人物和卡片类型即可生成。“自定义设定”可以留空。开启“参考原作画面”并配置视觉模型后，制卡时会向该模型发送最多 4 张相关原页。关闭后只用已有分析。

| 卡片类型 | 生成内容 | 可以调整的内容 |
| --- | --- | --- |
| 剧情角色卡 | 故事起点、你的身份、开场和世界书。事件与伏笔随互动触发，你可以拒绝或改变方向。 | 起点、身份、剧情方向和世界书的触发条件 |
| 人格角色卡 | 按选择提取角色特征，不预设剧情路线。 | 提取范围、角色命名和新角色设定可分别调整。 |

人格卡默认选择“纯粹人格”和“不绑定名字”。可以直接生成，也可以点“自选内容”调整每一项。原作中的物品和经历能帮助判断人物动机，没有勾选的内容不应成为新角色的设定。

*   **纯粹人格**保留性格、思维与决策、价值观、情感表达、语气、交往方式和内心矛盾。
*   **人格与习惯**还会提取有依据的口癖、日常习惯、兴趣和具体喜恶。
*   **完整还原**再加入知识与特长、外貌、身份、人生经历和原作人物关系。资料不够的项可以留空。

在“新角色设定”填写希望赋予的新身份和背景，留空则不添加。新设定优先于原作。更改“角色设定”里的提取范围后，点“重新生成整卡”会按新选择重写未钉住的区段。只重写开场或世界书时以当前档案为依据。已有对话保留原来的记忆，想换背景可开启新对话。导出会保留提取范围与公开设定，不附带原作页面和私有创作要求。

有原作配角资料时，生成整张剧情卡会额外调用一次文本模型，核对人物关系和前后事实。新剧情卡的伏笔与揭晓条件默认常驻，事件按关键词触发。已有卡沿用自己的世界书设置。

在“开场与对话”修改示例和回复要求。在“概览 → 生成保护与检查”钉住要保留的部分，再重新生成整卡。已有会话会保留，想体验新开场可点“新对话”。两类新卡的长对话会定期调用模型整理、合并早期记忆，可在“会话记忆”查看。追问细节时，系统还可能从本会话已整理的历史中附上一段相关原话，不额外调用模型。

“导出区”提供 PNG、V2 / V3 JSON 和独立世界书。无名人格卡以“未命名角色”占位。导入 SillyTavern 时如提示是否导入内嵌世界书，请选择确认。会话和记忆保存在 Saber，聊天记录可从会话的“更多操作”单独导出。

## 🏗️ 当前运行架构

Saber-Translator 采用后端优先架构。原生控制中心只负责进程、任务和日志控制，完整工作区仍由 Web 前端承载：

```text
桌面控制中心 / 桌宠（启停、任务中心、日志、基础设置）
  ├─ 进程控制 → Launcher（单实例、进程监护、崩溃恢复裁决）
  │                ├─ API 进程
  │                └─ Worker 进程
  └─ 任务状态 → REST / SSE
浏览器（交互、显示、缩略图懒加载）
  ↕ REST / SSE / 媒体流
API 进程（校验、查询、短操作、静态站点）
  ↕ SQLite + 不可变资产
Worker 进程（翻译、分析、导入、导出、插件、模型）
```

- 桌宠只根据顶层任务类型切换状态；翻译和分析内部的原子步骤不会触发动作切换。
- 浏览器只负责交互与展示，不执行跨页翻译、分析、PDF 解析或批量导出。
- Worker 从持久队列领取任务，浏览器关闭后任务继续；检查点支持暂停、恢复和失败重试。
- SQLite 保存业务元数据、版本、任务、事件和发布指针；原图、缩略图、译图与导出文件作为不可变资产保存。
- 列表只加载缩略图并懒加载；当前编辑图和阅读器可见窗口才请求原图。
- 快速翻译是后端中的固定工作区；“新建快速翻译”会明确重置该工作区。
- 插件使用不可变 v3 revision 快照，由 Worker 执行；插件运行时不是 Python 安全沙箱，请仅安装可信插件。

### 源码部署与开发

以下以 Windows、Python 3.12 为例，在项目根目录执行。CPU 与 GPU 依赖二选一。两者都会自动安装 `requirements-common.txt` 中的通用依赖，包括 FLUX.3 的运行依赖。使用模型时只需在模型管理中下载模型。

```powershell
# 创建环境
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip

# CPU 版
.\venv\Scripts\python.exe -m pip install "torch==2.11.0+cpu" "torchvision==0.26.0+cpu" --index-url https://download.pytorch.org/whl/cpu
.\venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
```

GPU 版将上面的 CPU 安装命令替换为：

```powershell
.\venv\Scripts\python.exe -m pip install "torch==2.11.0+cu130" "torchvision==0.26.0+cu130" --index-url https://download.pytorch.org/whl/cu130
.\venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
.\venv\Scripts\python.exe -m pip install --force-reinstall --no-deps "onnxruntime-gpu>=1.27,<2"
```

Windows x64 源码部署使用已发布的配套内核时，**无需安装 Rust 或 C++ 编译工具**。首次启动或更新到不同内核版本后，启动入口会下载并校验匹配的内核包，再启动后端。准备过程显示在控制中心或终端里。CPU/GPU 共用同一个内核包，本地已有匹配内核时可离线启动。发行包已经包含内核。

日常更新时，先退出当前源码实例，执行 `git pull` 后按原命令启动。下载失败会明确提示原因和指定版本的下载地址。也可从 [编辑内核仓库的 Releases](https://github.com/MashiroSaber03/Saber-Translator-Runtimes/releases) 下载对应指纹的 ZIP 和 `.sha256`，校验后将 ZIP 解压到项目根目录。历史内核包仍可从主仓库的原地址下载。内核文件保存在 `native/` 和 `src/backend_v2/static/photocraft/`。需要提前准备或检查时可运行 `.\venv\Scripts\python.exe -m src.backend_v2.editor_runtime`。

侧栏文字设置、普通编辑与精细编辑共用 PhotoCraft 的 Rust 文字模型和渲染引擎；浏览器使用 WebAssembly，Python Worker 调用同一源码构建的本地程序。字符样式、图层与背景以当前页的编辑文档为准；数据库保存 OCR 等业务字段及文字投影，文档保存时在同一事务中更新投影，读取和渲染不再反向同步文字。旧数据仍可读取，读取不会改写已有图片。精细编辑中的选区修复仍使用原有修复任务和模型。

直接启动即可，无需预先下载模型。首次使用时进入“设置 → 更多 → 模型管理”，选择需要的模型或一键安装全部；该界面同时适用于打包版。模型缺失不影响程序启动、已有译文编辑或导出，也不会在启动时自动下载。模型权重保存在源码根目录（打包版 EXE 同级）的 `models/`，与 `data-v2` 数据独立。旧版已有完整模型继续复用，无需重新下载。离线用户仍可复制完整的模型目录；设置中可以校验和修复文件。

本地模型共用 Saber 的运行环境。CPU 版使用 CPU PyTorch，GPU 版使用 CUDA 13.0 PyTorch。源码版安装或更新对应的依赖清单，打包版已包含这些依赖。FLUX.3 和两款 Valen 均可在对应选择器内下载安装，也可以把完整 ZIP 解压到 `models/` 后直接选择。

```powershell
# 桌面控制中心（项目根目录，默认入口）
.\venv\Scripts\python.exe saber_v2.py

# 需要纯终端启动时
.\venv\Scripts\python.exe saber_v2.py --role launcher
```

需要更改模型保存位置时，可在启动前设置 `SABER_MODELS_DIR` 为完整模型目录（源码版与打包版通用）。公开服务的模型由管理员安装，普通用户不能下载安装或取消服务器任务。

模型文件独立托管于 [魔搭社区](https://modelscope.cn/models/MashiroSaber/Saber-Translator-Models) 和 [GitHub 模型 Release](https://github.com/MashiroSaber03/Saber-Translator-Models/releases/tag/model-files-v2)，无需登录即可下载。“自动”优先魔搭、失败回退 GitHub，也可以手动选择下载源。每个模型独立一个 ZIP，包内保留原模型目录、权重、词典和配置；应用下载后自动校验并解压安装。离线用户也可将所需 ZIP 解压到 `models/`，已有完整模型无需重新下载。两个下载源使用相同 ZIP；`src/shared/model_manifest.json` 固定模型版本、魔搭提交号及 ZIP 和包内文件的 SHA-256，源码版与打包版共用。维护者如需临时切换魔搭镜像，可在后端启动前设置 `SABER_MODELS_MODELSCOPE_REPO=owner/repo` 和 `SABER_MODELS_MODELSCOPE_REVISION=固定提交号`。

维护者添加模型或更新权重时，先更新 `src/shared/model_manifest.json` 的包内文件记录，再运行 `.github/scripts/publish_models.py --prepare-dir <项目内临时目录>`，生成可重复的 ZIP 及其校验值。ZIP 按 `<模型ID>/<模型ID>.zip` 分目录保存，可直接上传魔搭；GitHub Release 附件使用同一 ZIP 的文件名。使用 `--dry-run` 核对本地权重，准备好 `GH_TOKEN`（模型仓库 contents:write 权限）后，运行 `--archives-dir <上述临时目录>` 上传已准备的 ZIP；不指定该参数时会逐个生成并上传 ZIP。发布不会替换已有资产。发布新模型版本时更新清单的 Release 标签和魔搭固定提交号；旧发布保留供旧客户端使用。应用构建不再下载或捆绑模型，发行工作流先检查模型 Release 完整。

直接推送 `dev` 前在本地验证。面向 `dev` 的 PR 和手动运行 Build and Release 可验证 CPU/GPU 打包、无模型启动及模型下载安装。正式发布使用 `v*` 标签。手动发布时需勾选 `publish`，版本号必须与 `version.json` 一致。

推送 `dev` 后，Docker 工作流验证 CPU 和 CUDA 13.0 镜像，两种镜像都验证通过后更新 Docker Hub 的 `dev-cpu` 和 `dev-gpu`。PR 和手动运行用于验证镜像。发布使用仓库 Actions Secret `DOCKERHUB_TOKEN` 中保存的 Docker Hub 读写令牌。

需要修改前端时，另开终端，使用 Node.js 22.12+：

```powershell
cd vue-frontend
npm ci
npm run dev
```

生产前端由 `npm run build:check` 输出到 `src/backend_v2/static/vue`。仅在自行构建 Windows 发行包时，需要在已安装 CPU 或 GPU 依赖、准备好编辑内核和生产前端后，回到项目根目录执行以下命令。发布工作流会自动完成这一步。

```powershell
.\venv\Scripts\python.exe -m pip install "pyinstaller==6.19.0"
.\venv\Scripts\python.exe -m PyInstaller app.spec --noconfirm
```

打包后，API 与 Worker 仍由同一可执行文件以独立角色启动。

普通编辑和精细编辑共用 [PhotoCraft 内核](third_party/photocraft/UPSTREAM.json)。同步上游时按这里记录的提交核对补入的改动，并按 `craft-i18n.rev` 同步 `assets/craft-i18n` 的翻译。页面和气泡的转换集中在 `crates/saber`，原生入口在 `apps/saber-editor`，浏览器与页面的通信在 `apps/photocraft-web/src/saber_bridge.rs`。

仅本地构建内核需要 Rust 1.100.0。Windows 使用 MSVC 工具链及 C++ Build Tools。

```powershell
rustup toolchain install 1.100.0 --target wasm32-unknown-unknown
cargo +1.100.0 install wasm-bindgen-cli --version 0.2.129 --locked
# 修改内核源码或 scripts/editor 后，更新配套版本并完整构建
.\venv\Scripts\python.exe scripts/build_editor.py --pin
.\venv\Scripts\python.exe scripts/build_editor.py
```

`editor-runtime.json` 固定内核源码指纹，与应用版本独立。修改内核时将它与源码一起提交。PR、手动验证和正式发行会在工作流内验证并传递同一份本地程序和浏览器 WASM 包。其他平台目前保留自行构建入口。

从源码构建 Docker 镜像时，Linux 程序在容器中编译。浏览器部分优先复用同一指纹的内核 ZIP，校验 SHA-256、文件清单和内容后只复制网页文件。内核尚未发布时，容器会从源码编译网页部分。内存较紧的开发机可以先在 Windows 上执行 `python scripts/build_editor.py --package .tmp-editor-dist`，再给 `docker buildx build` 加上 `--build-context editor-bundle=.tmp-editor-dist`。直接使用 Docker Hub 镜像无需这些步骤。

维护者在干净的 Windows x64 `dev` 工作区提交变更后，通过以下命令推送。它会下载并校验当前指纹的公开包。缺包时，用 GitHub CLI 已登录的维护者账户在源码仓创建候选标签，启动内核仓库的 Windows 构建。ZIP 和 `.sha256` 发布并通过公网校验后才推送 `dev`。推送继续自动更新 Docker 镜像，正式版仍按原版本标签发布。

```powershell
.\venv\Scripts\python.exe scripts/publish_dev.py --push
```

省略 `--push` 可以只准备并验证内核。缺包时需要 GitHub CLI 和触发内核仓库 Actions 的权限，Rust 由构建任务提供。

开发参考：[前端说明](vue-frontend/README.md) · [HTTP 契约](openapi/v2.yaml) · [插件开发](plugins/README.md) · [存储升级](docs/storage-migrations.md)。

## 🚀 路线图 (未来计划)

我们计划在未来的版本中加入更多令人兴奋的功能：

*   **更多 AI 服务支持**: 集成更多云端翻译和OCR服务。
*   **更多目标语言**: 增加对更多目标语言的翻译支持。
*   **术语库增强**: 持续改善现有术语表、不翻译表与批量导入体验。
*   **性能优化**: 持续优化图像处理、模型推理速度和前端交互的流畅性。
*   **UI/UX 改进**: 进一步提升用户界面的易用性和美观度，例如提供更直观的字体预览、颜色选择器等。
*   **国际化 (i18n)**: 支持界面语言切换。
*   **Docker 支持**: 提供 Docker 镜像，简化部署和环境配置。
*   **Manga Insight 增强**: 进一步完善智能分析功能，增加更多角色识别和剧情分析能力。

## 💖 赞助 (Sponsorship)

感谢你对 Saber-Translator 项目的关注和支持！ 如果你觉得本项目对你有所帮助，并且愿意支持我继续开发和维护，可以通过以下方式进行赞助。 你的支持是我前进的最大动力！

**赞助方式：**

你可以通过微信或支付宝扫描下方二维码进行赞赏。 你的每一份支持都将用于功能开发和持续优化。

<div align="center">
    <table>
        <tr>
            <td style="text-align: center; padding: 0 20px;">
                <img src="pic/wechat_qrcode.png" width="200" alt="微信赞赏码">
                <p>微信赞赏码</p>
            </td>
            <td style="text-align: center; padding: 0 20px;">
                <img src="pic/alipay_qrcode.png" width="200" alt="支付宝赞赏码">
                <p>支付宝赞赏码</p>
            </td>
        </tr>
    </table>
</div>

<p align="center">
    再次感谢你的慷慨支持！
</p>

## ❤️ 贡献

欢迎任何形式的贡献，包括但不限于：

*   **代码贡献 (Pull Requests)**: 修复 Bug, 增加新功能, 优化代码性能, 开发新插件等。
*   **问题反馈 (Issues)**: 报告 Bug, 提出功能建议, 分享使用遇到的问题等。
*   **文档完善**: 改进 README 文档, 编写更详细的使用教程或开发文档。
*   **翻译贡献**: 将 README 文档或界面翻译成其他语言。
*   **推广宣传**: 向更多人介绍和推荐 Saber-Translator。

## 🌟 支持

*   **Star 项目**: 如果你觉得 Saber-Translator 对你有帮助，请给项目点个 Star ⭐，这将是对我最大的鼓励和支持！
*   **分享推荐**: 将 Saber-Translator 分享给你的朋友或有需要的人。

## 🛠️ 技术栈 (Tech Stack)

*   **后端:** Python 3.12, Flask, Waitress, SQLAlchemy, SQLite, PyTorch, MangaOCR/RapidOCR, Pillow, OpenCV, `openai`, LiteLAMA/LAMA-MPE, PyMuPDF.
*   **前端:** **Vue 3**, **Vite**, **TypeScript**, **Pinia**, Axios；只承担交互、展示和媒体窗口加载。
*   **文本检测:** Default (DBNet ResNet34), CTD (Comic Text Detector), YSGYolo.
*   **图像修复:** LAMA-MPE、LiteLAMA、LaMA Manga。「设置 → 更多 → LAMA 修复设置」提供「分区域高质量修复」开关，默认关闭、修改后自动保存。开启后保留局部上下文并逐区修复，适用于翻译消字和手动背景修复，通常更耗时；不同图片的改善程度不同。
*   **向量检索:** Embedding, Reranker (用于 Manga Insight).
*   **打包:** PyInstaller.

## ⚠️ 免责声明 (Disclaimer)

1.  Saber-Translator 主要用于学习和技术交流，请在遵守当地法律法规和版权政策的前提下使用。**严禁用于非法目的或商业用途。**
2.  本项目依赖第三方 AI 服务 (如 OCR, 翻译 API, 背景修复模型)，其服务质量、可用性和成本由相应服务商决定。请用户自行了解并遵守相关服务商的使用协议和条款。
3.  翻译结果由 AI 模型生成，可能存在错误或不准确之处。本项目不对翻译结果的准确性、完整性或及时性做任何保证。
4.  用户应对使用本工具处理的任何内容负责，包括确保拥有处理这些内容的合法权利。
5.  对于因使用或无法使用本项目而造成的任何直接或间接损失，项目作者不承担任何责任。

---

<p align="center">
    感谢使用 Saber-Translator！希望它能帮助你更轻松地跨越语言障碍，享受漫画的乐趣！
</p>
