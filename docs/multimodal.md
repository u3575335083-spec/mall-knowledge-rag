# 用一页停车指南验证图文入库

示例 PDF 有两种证据。中文文本层写了离场时需出示购物小票。蓝色停车牌图片标明 B 区免费两小时。先检查文本，再检查图像，可以区分提取文字和识别图片的效果。示例完全合成，不含顾客信息。

## 1. 先离线检查

在仓库根目录使用 Python 3.11 或 3.12 的虚拟环境。已安装主项目依赖时可跳过第一行。这里不需要数据库、模型或网络服务。

```sh
python -m pip install "httpx>=0.28,<1" "pypdf>=5,<7" "Pillow>=11,<14" "python-dotenv>=1,<2"
python -m mall.pdf_demo --output-dir data/pdf-example
python -m unittest mall.test_pdf -v
```

脚本会创建 `parking.pdf` 和 `sign.png`。输出目录必须尚不存在。再次运行可用 `python -m mall.pdf_demo`，只在内存中生成。默认模式忽略外部服务配置，结果应有 `parser=pypdf`、`chunks=1` 和“出示购物小票”，不会读取图片里的免费时长。合约测试用本地构造的 HTTP 响应检查两类 MinerU 接口和视觉服务，无需发送文件。

服务版启动后，可在网页的「文档库」导入 `parking.pdf`，输入“停车规则是什么？”并展开候选，核对来源与实际文本。也可以通过下面的命令检查接口。PowerShell 用户使用 `curl.exe`，将最后一行的编号替换为第一行返回的 `task_id`。

```sh
curl -F "file=@data/pdf-example/parking.pdf" http://127.0.0.1:8112/api/jobs
curl http://127.0.0.1:8112/api/jobs/实际任务编号
```

## 2. 本地识别 PDF 内嵌图片

安装仓库 `requirements.txt` 中的依赖，准备本地 [SmolVLM-500M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct) 模型目录。目录需包含预处理器、分词器、配置和 safetensors 权重。也可在已联网的环境中用以下命令下载，然后将模型目录复制到目标机器。

```sh
python -m pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('HuggingFaceTB/SmolVLM-500M-Instruct', local_dir='models/smolvlm', allow_patterns=['*.json', 'model.safetensors'])"
```

把下列两项写入商城 .env。路径相对仓库根目录，默认使用 CPU。若环境变量中已有同名设置，请同步修改，因为进程变量优先。启用本地权重后，图片描述不使用外部视觉端点。

```dotenv
MINERU_URL=
VLM_LOCAL_PATH=models/smolvlm
```

```sh
python -m mall.pdf_demo --vision --require-image
```

检查输出中的 `parser=pypdf`、`vision=local` 和 `images_detected` 中的 `image/png`，对照停车牌原图逐项复核 `vlm_captions`。严格检查要求从 PDF 内部实际提取到图片。模型文字识别可能漏字或读错数字，该检查不判断转录是否准确。

在商城服务中，清空 `MINERU_URL` 并设置 `VLM_LOCAL_PATH` 后重启，再重新导入 `parking.pdf`。解析器逐页读取文本层，并按资源名读取 PDF 的图像 XObject，支持嵌套表单。它将图片说明和摘要放在对应页文本之后，再分段入库。已配置 MinIO 时会存储经校验并重新编码的图片。独立脚本仅检查内存中的结果，不会写入数据库或 MinIO。

该路径不会渲染整页，可能包含资源目录里未实际显示的图片，无法恢复复杂图文排版或识别绘图指令、内联图像。需要整页 OCR 或版面分析时使用下一节的 MinerU 服务。

在本机用 SmolVLM-500M-Instruct 和 CPU 运行合成示例，返回 `Parking/Zone B 2 Hours Free.`。这条结果识别了区域和免费时长，遗漏了标牌底部出示小票的英文提示。出示小票的要求来自 PDF 的中文文本层。不同图片和权重版本需要重新核对。

准备好 Milvus、Neo4j、MinIO 和 MongoDB 后，在主应用环境执行下列命令，可检查从 PDF 到检索的完整过程。

```sh
python -m mall.check --trace-local --pdf-vision
```

检查在临时目录创建 8 条示例数据，导入这一页并查询停车规则。结果中 `pdf_passages` 可查看真实合成条款，`timing_ms` 展示四个处理阶段的本机耗时。结束时清理测试快照，MinIO 及 MongoDB 中可能保留合成对象和会话。

## 3. 接入自建 MinerU

按 [MinerU 安装说明](https://opendatalab.github.io/MinerU/quick_start/) 建立单独环境，避免与问答服务的深度学习依赖冲突。首次运行可能下载模型。以下命令使用 4.1 系列的主服务和[单文件包装器](https://opendatalab.github.io/MinerU/usage/file_parse/)。在同一 MinerU 环境中打开两个终端。

终端一运行解析服务。

```sh
python -m pip install "mineru>=4.1,<4.2"
mineru-kit api-server --host 127.0.0.1 --port 8000 --tier standard
```

终端二运行同步包装器。可通过 [包装器接口文档](http://127.0.0.1:8003/docs) 检查服务。

```sh
mineru-kit file-parse-server --host 127.0.0.1 --port 8003 --api-url http://127.0.0.1:8000
```

在商城项目的 .env 中填写下列设置，然后回到商城虚拟环境执行 `python -m mall.pdf_demo --mineru`。此命令只向指定的 MinerU 服务传输合成 PDF。已运行的商城 API 需要重启，并重新导入文档以更新索引。

```dotenv
MINERU_API=v1
MINERU_URL=http://127.0.0.1:8003
```

- v1 使用 `POST /v1/file_parse`、表单字段 `file` 和 `output_formats=default`。HTTP 200 的 ZIP 内含 Markdown 和 [images 目录](https://opendatalab.github.io/MinerU/reference/output_files/)。HTTP 202 时使用本地生成的请求编号轮询同一服务，成功后读取结果。请勿直接将地址填成主服务的 8000 端口。
- 已有旧版自建接口时可设置 `MINERU_API=legacy`，将 `MINERU_URL` 改为该服务根地址。要求它提供 `POST /file_parse`、表单字段 `files`，并在 `results` 的单个文件对象中返回 `md_content` 和可选的 `images` Base64 字典。不会自动切换接口或重复上传。
- 两种服务均只填根地址。同时清空 `MINERU_URL` 和 `VLM_LOCAL_PATH` 时，pypdf 仅读取文本层。纯扫描件没有可读文本时会报错。若两个变量都设置，PDF 会先发往 MinerU，返回的独立图片再由本地视觉模型处理。

## 4. 接入外部视觉模型

在可运行视觉模型的独立环境中启动兼容 OpenAI Chat Completions 的服务。若已部署 vLLM，可参考 [Qwen2.5-VL 模型页](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) 在独立端口启动。运行此命令会加载模型，需提前评估本机资源。

```sh
vllm serve Qwen/Qwen2.5-VL-3B-Instruct --host 127.0.0.1 --port 8890
```

清空 `VLM_LOCAL_PATH` 并在商城 .env 中添加以下设置。外部服务可能产生费用，须确认有权发送图片。需要鉴权时在本地填写独立的 `VLM_API_KEY`。如不设置 `VLM_BASE_URL`，视觉请求将使用 `OPENAI_BASE_URL` 和已有的 API 凭据。指定独立视觉地址后不会将文本模型的密钥复制过去。

```dotenv
VLM_BASE_URL=http://127.0.0.1:8890/v1
VLM_MODEL=Qwen/Qwen2.5-VL-3B-Instruct
VLM_API_KEY=
```

```sh
python -m mall.pdf_demo --vision
python -m mall.pdf_demo --mineru --vision --require-image
```

第一条仅把合成停车牌发送到视觉接口。第二条会把 PDF 发给 MinerU，再把它提取的图像发给视觉模型。检查 `images_detected`、`vlm_captions` 与 `text`，核对免费时长、区域和出示小票的要求。某些解析器会直接将停车牌变成正文，未返回独立图片时脚本会单独验证视觉接口，且严格选项 `--require-image` 仍会报错。脚本不连接 MinIO 或数据库，正式入库须通过网页或上传接口。

## 服务边界

- 只处理获授权的可信材料。提交前用 pypdf 检查 PDF 文件头、8 MiB 上限、加密标志及 1 至 40 页限制。解析结果最多两万字符。
- 本地图片提取在解码前检查资源目录和尺寸。最多处理 20 个图像 XObject、256 个资源节点和 8 层嵌套。每张最多 1200 万像素，图像及透明蒙版的累计像素不超过 3200 万。
- HTTP 不跟随重定向，禁止压缩传输。MinerU 的响应上限是 24 MiB，ZIP 仅在内存处理，不写出归档路径。最多 128 个条目、48 MiB 解压总量、20 张图片。代理需允许 `Accept-Encoding: identity`。
- 图像仅接受单帧 JPEG、PNG、WebP，单张最多 8 MiB 和 1200 万像素，重新编码后总量最多 16 MiB。图像转录作为资料写入正文，需人工核对图中的数字。配置 MinIO 后归档重新编码的图片和上传的原文件，原始 PDF 仍可能含元数据。
- 接口错误、超时、无效 ZIP、无法解码的图片、视觉输出截断均中止本次导入。请先执行相应的独立检查，再核对服务日志。应用的大小限制不能替代进程级资源隔离，勿将演示服务暴露给不受信任的上传者。
