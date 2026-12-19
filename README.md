# 知页 · 商城智能知识库问答

「退货返还的积分有效期会重新计算吗？」用这个问题检查系统有没有同时找齐售后手册 A1 和积分细则 P2。打开网页，把 Top K 从 2 改成 1，可以看到哪段证据丢失以及为什么拒答。

| 入口 | 数据与模型 | 用途 |
| --- | --- | --- |
| [服务版](#服务版启动) | BGE、Milvus、Neo4j、重排模型、FastAPI、LangGraph。可启用 Qwen、多轮会话、图文入库、网页检索和评估 | 调试各条检索路径与生成结果 |
| [轻量版](#轻量版启动) | Python 标准库、SQLite、词项检索、规则 | 无需下载模型或启动容器，快速了解交互 |

![实际检索、重排和 Qwen 回答的两条来源](docs/service.png)

## 本地联调记录

用 Python 3.12、PyMilvus 3.0.5、独立版 Milvus 2.6.4、Neo4j 5.26、MongoDB 7.0 和 MinIO 运行示例。BGE-small-zh-v1.5 生成查询和文档向量，Qwen3-Reranker-0.6B 重排，Qwen3-0.6B 在 CPU 上生成答案，测试时关闭 HyDE。

- 在网页询问退货积分的有效期，Qwen 引用 A1 的两个工作日退回规则和 P2 的原到期日规则。把 Top K 设为 1 后缺少 P2，页面停止作答。
- 另用 Milvus Lite 3.2.2 验证了本地双索引、Neo4j 检索和 Markdown 导入。
- 本地 SmolVLM-500M 从合成 PDF 的嵌入图片中读到 B 区免费停车两小时。模型漏掉了标牌下方出示小票的英文小字，PDF 中文文本层保留了这条要求。详见[图文复现步骤](docs/multimodal.md)。
- 数据均为合成示例。外部 MinerU、视觉端点、网页搜索、RAGAS 大模型评判端和 LangSmith 云端未参与这组测试。

## 服务版启动

使用 Python 3.11 或 3.12、Docker Compose v2 和可用的模型文件。在项目目录创建虚拟环境。Linux 或 macOS 用 `source .venv/bin/activate` 激活，Windows PowerShell 用 `.\.venv\Scripts\Activate.ps1`。

```sh
python -m venv .venv
# 激活虚拟环境后继续
python -m pip install -r requirements.txt "pymilvus==3.0.5"
python -m mall.configure
docker compose config -q
docker compose up -d --wait
python -m mall.check
python -m uvicorn mall.api:app --host 127.0.0.1 --port 8112 --workers 1
```

打开 [问答页](http://127.0.0.1:8112/)、[接口文档](http://127.0.0.1:8112/docs) 或 [当前检索与生成配置](http://127.0.0.1:8112/api/health)。按 Ctrl+C 退出应用，再用 `docker compose stop` 停止基础服务并保留数据。已有 .env 时跳过生成命令。首次启动需要下载镜像、[BGE 编码器](https://huggingface.co/BAAI/bge-small-zh-v1.5) 和 [Qwen3 重排模型](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)。

- `mall.configure` 按 [.env.example](.env.example) 创建本地配置，为 Neo4j 与 MinIO 分别生成随机密码。不要上传 .env 或把它转发给他人。首次启动后，Neo4j 的密码由数据卷保存。
- [Compose](compose.yaml) 按 [Milvus 单机部署示例](https://github.com/milvus-io/milvus/blob/v2.6.4/deployments/docker/standalone/docker-compose.yml) 配置独立 Milvus、etcd、MinIO，并运行 Neo4j 与 MongoDB。数据库端口仅绑定本机，API 从当前 Python 环境启动。若机器还跑了别的项目，请先核对端口。
- 首次检查时，先留空 `OPENAI_BASE_URL`、`QWEN_LOCAL_PATH` 和 `SEARXNG_URL`。此时实际执行向量编码、稀疏检索、图谱检索和神经网络重排，直接引用证据原文。缺失数据库、模型或指定端点报错时不会切换至轻量版。
- 使用已有服务时不要运行 Compose，直接配置 `MALL_MILVUS_URI`、`NEO4J_URI`、`NEO4J_USER`、`NEO4J_PASSWORD`。清空 `MONGODB_URI` 后对话保存在 SQLite，清空 `MINIO_ENDPOINT` 后不归档对象。未复制示例配置时，重排默认使用 `BAAI/bge-reranker-base`。
- 可用 [Milvus Lite](https://milvus.io/docs/milvus_lite.md) 做小规模测试。在单独环境安装 `python -m pip install -r requirements.txt "pymilvus>=3,<3.1" "milvus-lite>=3.2,<4"` 并设置 `MALL_MILVUS_URI=./mall.db`，仍需提供 Neo4j。请确保系统未用 `MILVUS_URI` 保存本地文件路径，该变量会被 PyMilvus 在导入时按网络地址解析。请使用支持稠密与稀疏双索引的版本。若遇到稀疏索引或平台兼容问题，改用上面的独立服务。
- 内存有限时用 `RERANK_MODEL=BAAI/bge-reranker-base` 和 `MODEL_DEVICE=cpu`。若使用下载好的模型，可把 `EMBEDDING_MODEL` 与 `RERANK_MODEL` 指向本地目录并设置 `HF_HUB_OFFLINE=1`。路径不含 Qwen3-Reranker 时需额外指定 `RERANK_KIND=qwen3`。

## 让 Qwen 生成回答

选择下面一种方式并重启服务。仅当模型返回了正文、引用正好覆盖证据且未添加新阿拉伯数字时，页面才展示模型回复。引用检查无法检出所有语义错误，需对照原文。

1. **本地生成**。设置 `QWEN_LOCAL_PATH` 为完整的 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) 或其他 Qwen3 指令模型目录，使用 safetensors。小模型和 CPU 可先设 `HYDE=0` 以减少耗时。该路径优先于远程文本生成接口。
2. **兼容 OpenAI 的模型服务**。填写 `OPENAI_BASE_URL`，例如本机模型服务的 `http://127.0.0.1:8000/v1`，设置 `QWEN_MODEL` 为服务公布的模型名，如 `Qwen/Qwen3-8B`，按需填写 `OPENAI_API_KEY`。仅使用可信地址，问题和证据将发送到该端点。

执行 `python -m mall.check --require-generation` 强制检查示例回答走完生成并通过引用核对。普通检查会显示实际模式。返回值 `mode` 中的 `qwen` 代表接受模型答案，`extractive` 代表未配置生成，`extractive_invalid_generation` 代表模型输出未通过引用或数字核对、改用原文，`refused` 代表拒答。

## 数据与检索过程

1. [文档处理](mall/pdf_ingest.py) 支持 PDF 文本层和内嵌图像，另支持 Markdown 和 TXT。设置 `VLM_LOCAL_PATH` 可用本地 SmolVLM 描述图片。设置 `MINERU_URL` 可对接自建解析服务，默认调用单文件包装器的 `/v1/file_parse`，旧版使用 `MINERU_API=legacy`。配置外部解析、视觉端点时，PDF、图片将发往相应服务。MinIO 按内容摘要保存源文件和图片，失败时可能保留部分对象。参见[图文入库指南](docs/multimodal.md)。
2. [索引发布](mall/index.py) 按标题、段落和句子切分。用 BGE 归一化向量做 COSINE 检索，用[应用侧 BM25 权重](mall/core.py)和查询词指示向量在 Milvus 做稀疏内积。在 Neo4j 写入条款、词典命中的商品与规则等主题，以及内置条款之间的依赖。仅有话题关系并不证明两份文件相互依赖。
3. [LangGraph](mall/workflow.py) 使用会话上文改写问题，分别查 Milvus 稠密向量、BM25、Neo4j。启用生成且 `HYDE=1` 时，Qwen 生成假设段落用于额外向量查询，假设段落不会进入引用。配置 `SEARXNG_URL` 后会把检索问题发送到支持 JSON 的 SearXNG，取前五条结果的摘要，不抓取返回的网址。
4. 对每路名次累加 `1 / (60 + rank)`，保留最多 24 条候选。[重排器](mall/models.py) 支持 Qwen3-Reranker 的 yes/no 对数值归一化或 BGE 交叉编码器。对已知规则，先保留召回到的必要条款再截断，缺一即拒答。对新文档或网页摘要，在前 K 条中选择首个词项覆盖率至少 50% 且重排分不低于 `RERANK_THRESHOLD` 的候选。默认阈值 0.4 未经业务标定。
5. 文档正文和当前快照名保存在 `MALL_DB` 指定的 SQLite 文件。上传同名文档会全量重建新快照，成功后切换，再尝试回收旧快照。重启同样会重建索引。每份目录只运行一个进程，问答和上传共用锁，导入期间查询可能等待。单篇最多 8 MiB、解析后最多 2 万字符和 120 段，整库最多 600 段，适合小型演示。

## 服务版接口

```sh
curl http://127.0.0.1:8112/api/ask -H "Content-Type: application/json" -d '{"question":"退货积分何时到账？","top_k":2,"session_id":"demo-01"}'
curl http://127.0.0.1:8112/api/stream -N -H "Content-Type: application/json" -d '{"question":"那过期了呢？","session_id":"demo-01"}'
curl http://127.0.0.1:8112/api/jobs -F "file=@rules.pdf"
curl http://127.0.0.1:8112/api/jobs/替换成实际任务编号
```

网页为每轮会话生成独立 ID，手动调用时传相同 `session_id` 可读取上一轮问题，显式传 `previous` 会覆盖历史。不传 ID 不保存会话。SSE 依次发送状态、核验后的分段文本和最终结果。上传接口返回 202 和 `task_id`，可查询 pending、done 或 failed，任务状态只在进程内保存，重启会丢失。服务不包含账号鉴权、租户隔离或敏感数据治理，请仅在可信本机处理已授权的非敏感内容。

## 本地评估与追踪

使用与上方相同的独立 Milvus、BGE 编码器和 Qwen3 重排器，关闭生成、HyDE、网页搜索和远程追踪。每轮向服务发送 8 道可回答问题和 3 道无答案问题。表中“找全”要求前 K 条覆盖全部参考证据。以下数据来自[两轮实际 HTTP 请求的逐题结果](docs/benchmark.json)。

| K | BM25 找全 | 稠密向量找全 | 图谱找全 | 模型重排找全 | 应用依赖规则后找全 | 引用完全匹配 | 正确拒答 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 6/8 | 6/8 | 5/8 | 6/8 | 6/8 | 6/8 | 3/3 |
| 2 | 6/8 | 8/8 | 7/8 | 8/8 | 8/8 | 8/8 | 3/3 |

例如退货积分问题涉及 A1 和 P2 两份条款，只有一条时系统拒答。K 从 1 增至 2，最终检索的 RAGAS 上下文召回率从 0.875 升至 1.000。两次上下文平均精度均为 1.000，因为相关条款一直排在前面。样本很少，内置条款带有手写依赖，不能外推到真实商城。

1. 启动独立示例服务。设置 `MALL_DB=data/eval.sqlite3`，保持 `OPENAI_BASE_URL`、`QWEN_LOCAL_PATH` 和 `SEARXNG_URL` 为空，关闭 `LANGSMITH_TRACING`。不要导入文档。
2. 在第二个终端使用独立的 Python 3.11 或 3.12 评测环境。安装 `requirements-eval.txt` 后执行以下命令。评测器只访问回环地址，检查示例库、生成模式和追踪设置。无需评判模型密钥。

```sh
python -m mall.benchmark --k 1 2 --output data/benchmark.json
python -m unittest mall.test_benchmark -v
```

[评测器](mall/benchmark.py) 使用 RAGAS 0.2.15 的 NonLLMContextPrecisionWithReference 和 NonLLMContextRecall，以 ExactMatch 对比条款原文。只对有参考证据的 8 题做宏平均，空召回计零。无答案题单独核对拒答及引用。这些指标不评价模型生成内容的忠实度。

在主服务环境运行 `python -m mall.check --trace-local`，或设置 `MALL_TRACE_LOCAL=1` 后启动服务。LangSmith SDK 在内存中记录改写、召回、重排、回答四个阶段，响应中的 `timing_ms` 只包含各阶段用时，单位为毫秒。上传文档关闭追踪。配置好本地视觉模型且清空 `MINERU_URL` 后，运行 `python -m mall.check --trace-local --pdf-vision` 可同时检查合成 PDF 入库与图谱召回。

## 可选的外部评估与追踪

- `python -m unittest discover -v` 测试检索数学、跨条款依赖、生成引用检查和原演示。另用 `python -m mall.check` 创建独立目录并实际读写数据库，核验各路召回、会话保存、截断拒答和新文档可检索性。检查结束尝试回收临时图谱和向量集合，已配置的 MinIO 和 MongoDB 仍可能保留合成样本。
- [LangSmith 追踪](https://docs.langchain.com/langsmith/trace-with-langgraph) 通过 `LANGSMITH_TRACING=true`、`LANGSMITH_PROJECT` 与 `LANGSMITH_API_KEY` 启用。在项目中查看 `mall-retrieval-qa` 下的 rewrite、retrieve、rerank、answer 节点和耗时。示例隐藏输入、输出，上传流程单独关闭追踪。开启后服务会发送追踪元数据。
- [RAGAS 评估](mall/score.py) 仅针对八道有参考答案的示例题。使用独立的评估环境和空白示例库，关闭网页搜索并保持服务版运行。若已有导入文档，改设 `MALL_DB=data/eval.sqlite3` 再启动单独的评测服务。配置 `JUDGE_URL`、`JUDGE_MODEL` 和可选 `JUDGE_API_KEY`，评判端须支持兼容 OpenAI 的结构化输出。执行下列命令会向评判模型发送题目、实际回复、前 K 条上下文和参考答案，可能产生费用。

```sh
python -m venv .eval
# 在第二个终端激活 .eval 后执行
python -m pip install -r requirements-eval.txt
python -m mall.score --k 3 --limit 1 --send-to-judge
python -m mall.score --k 3 --send-to-judge
```

[RAGAS](https://docs.ragas.io/en/v0.2.15/references/evaluate/) 分别评估答案是否有证据支撑、排序靠前的上下文是否有用、参考事实被检索结果覆盖的程度。三项对应 Faithfulness、LLMContextPrecisionWithReference、LLMContextRecall。结果取决于检索服务和评判模型，不能用下方轻量版规则测试数字替代。

## 轻量版启动

在本项目目录执行下列命令。Windows 也可以双击 `start_windows.cmd`。

```bash
python app.py
```

打开 [本地网页](http://127.0.0.1:8012/)。按 Ctrl+C 停止。若端口被占用，可用 `python app.py --port 8112` 并打开对应端口。服务只监听本机，默认数据库为 `data/library.sqlite3`，可通过 `--db` 指定另一个路径。

## 试一试

| 操作 | 应看到的结果 |
| --- | --- |
| 打开首页，查看默认退货问题 | A1 和 P2 两个出处。展开右侧候选，检查渠道分数、排名和原文 |
| 接着问“那过期了呢？” | 结合上一轮补全退货背景，沿用原到期日，过期部分不可用 |
| 将 Top K 改为 1 | P2 缺失，拒绝作答。调回 2，再次核对两份依据 |
| 问“兑换保温杯包邮吗？” | 即便检索到保温杯兑换说明，因缺乏运费政策仍拒答 |
| 在文档库中点击“填入示例文档”并导入 | 关闭窗口后问“停车规则是什么？”，可核对导入原文。重启后文档仍在 |

支持选择 UTF-8 编码的 Markdown、TXT 文件或粘贴文本。Markdown 按井号标题和空行切分，TXT 按空行分段，长段按句末标点拆分，超长句按 300 字符分块。单篇最多两万字符、120 个片段，含示例全库最多 600 个片段。导入同名文档会覆盖旧内容，历史引用对应当时版本。仅导入获授权且无敏感信息的文本。

## 检索与证据核对

1. `catalog.py` 用 SQLite 保存用户文档。导入时构建新的内存索引，数据库写入完成后再切换索引。网页只保留本轮对话，刷新即清空。
2. `retrieval.py` 通过提示词判断短追问是否承接上文。BM25 用单字与双字统计词频和文档长度。另一条路线对二元、三元字符片段计算 TF-IDF 余弦相似度，两者都是词法方法。
3. 内置问题另走一条手写主题和依赖规则。各路列表按 RRF 融合，一条记录在每路贡献 `1 / (60 + 名次)`。最多取 40 个融合候选再重排。
4. 综合分为 `20 × RRF + 0.55 × 词项覆盖率 + 0.25 × 余弦相似度 + 规则加分`。主规则加 2 分，必要关联条款加 1 分。Top K 截断后再检查依赖，缺少任何必要条款即拒答。显示的分数用于解释排序，不能当作概率。
5. 无内置匹配时，仅从前 K 条导入片段中选取词项覆盖率至少 50% 且余弦相似度至少 0.12 的第一条，返回原文。阈值为演示设定。导入文本不会覆盖内置主题，也无法自动建立跨文档依赖。复杂问法、同义改写、规则冲突和多主题问题可能导致误匹配或误拒答。

## 轻量版接口

所有写请求使用 `application/json`。下面的请求体可直接用于接口测试。

| 方法和路径 | 输入和结果 |
| --- | --- |
| GET /api/health | 返回服务状态和片段数 |
| GET /api/catalog | 返回本机全部片段原文和示例问题 |
| POST /api/ask | `{"question":"退货返还的积分有效期会重新计算吗？","top_k":2}` |
| POST /api/import | `{"name":"停车指南.md","text":"# 停车规则\n星光广场凭购物小票可免费停车三小时。"}` |

问题最长 300 字符。可选 `top_k` 取 1 到 8，默认 3。把上轮返回的 `context` 放到下轮请求的 `previous` 即可追问。响应中的 `answered` 表示能否作答，`citations` 是引用编号，`rewritten` 是实际检索问题，`recall` 和 `candidates` 展示各路召回及重排，`required` 和 `missing` 说明证据要求与缺口。候选列表包含截断线外的对照片段，以 `selected` 和 `cited` 判断是否保留和引用。

## 轻量版复现实验

```bash
python evaluate.py --k 2
python evaluate.py --k 1
python -m unittest discover -v
python verify_demo.py
```

| 前 K 条 | BM25 找全证据 | 融合与规则重排找全证据 | 引用集合完全匹配 | 正确拒答 |
| --- | --- | --- | --- | --- |
| 2 | 6/8 | 8/8 | 8/8 | 3/3 |
| 1 | 6/8 | 6/8 | 6/8 | 3/3 |

`evaluate.py` 只使用内置八道有答案问题和三道无答案问题。找全证据要求每一道题的全部参考编号都进入前 K 条，引用集合还要求最终回复没有多引和漏引。提升包含手写规则的贡献，不能据此单独评价 RRF 或推断线上效果。`verify_demo.py` 用临时数据库测试本地 HTTP 请求。
